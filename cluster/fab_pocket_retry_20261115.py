"""CPU-only Qwen inference for the independently audited Fab pocket extension."""
import hashlib,json,os,platform,shlex,subprocess,sys,time
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
MODEL=Path.home()/'proteinvlm_smoke/models/qwen35_9b'
NAME='pb_fab_retry_20261115'
CHUNK=512
CHUNK_CANDIDATES=(512,256)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def load(p):return json.loads(p.read_text())


def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=True,allow_nan=False)+'\n');tmp.replace(p)


def export(shard):
    dest=ROOT/('shard_'+str(shard)+'_results.zip');tmp=dest.with_suffix('.tmp')
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for p in sorted((ROOT/'results'/str(shard)).rglob('*.json')):z.write(p,p.relative_to(ROOT).as_posix())
        for name in ('submission.json','packet.lock.json','input_audit.json','amendment.json'):
            if (ROOT/name).exists():z.write(ROOT/name,name)
    tmp.replace(dest)


def validate_prefill(model,processor,row,out,torch):
    tokens=processor.apply_chat_template([{'role':'user','content':[{'type':'text','text':row['prompt']}]}],
        add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False)
    assert set(tokens).issubset({'input_ids','attention_mask','mm_token_type_ids'})
    if 'mm_token_type_ids' in tokens:assert not tokens['mm_token_type_ids'].any()
    assert tokens['input_ids'].shape[0]==1 and tokens['attention_mask'].all()
    checks=[]
    for length in (2051,3073):
        fixture={k:v[:,:length] for k,v in tokens.items()};assert fixture['input_ids'].shape[1]==length
        common=dict(do_sample=False,max_new_tokens=4,use_cache=True,return_dict_in_generate=True,output_scores=True)
        started=time.monotonic()
        with torch.inference_mode():
            full=model.generate(**fixture,**common)
            chunked=model.generate(**fixture,**common,prefill_chunk_size=CHUNK)
        a=torch.stack(full.scores);b=torch.stack(chunked.scores)
        check=dict(input_tokens=length,chunk_size=CHUNK,output_tokens=full.sequences[0,length:].tolist(),
            input_ids_sha256=hashlib.sha256(json.dumps(fixture['input_ids'][0].tolist()).encode()).hexdigest(),
            greedy_equal=bool(torch.equal(full.sequences,chunked.sequences)),max_abs_logit_difference=float((a-b).abs().max()),
            elapsed_seconds=time.monotonic()-started)
        checks.append(check)
        save(out/'prefill_validation.json',dict(passed=False,checks=checks,rtol=1e-4,atol=.002))
        assert check['greedy_equal'] and torch.isfinite(a).all() and torch.isfinite(b).all()
        torch.testing.assert_close(a,b,rtol=1e-4,atol=.002)
        del full,chunked,a,b
    save(out/'prefill_validation.json',dict(passed=True,checks=checks,rtol=1e-4,atol=.002,
        scope='Unscored execution tests on prefixes only. Formal answers use complete unchanged prompts, no truncation.'))
    print('PREFILL_VALIDATION_PASSED',out.name,flush=True)


def run(shard):
    global CHUNK
    assert shard==0
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ' and os.environ['SLURM_JOB_NAME']==NAME
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS=os.environ['SLURM_CPUS_PER_TASK'])
    out=ROOT/'results'/str(shard);out.mkdir(parents=True,exist_ok=True)
    lock=load(ROOT/'packet.lock.json');protocol=load(ROOT/'protocol.json');audit=load(ROOT/'input_audit.json')
    amendment=load(ROOT/'amendment.json')
    assert sha(__file__)==amendment['runner_sha256']
    assert lock['runner_sha256']==amendment['original_runner_sha256']
    assert lock['requests_sha256']==amendment['requests_sha256'] and lock['protocol_sha256']==amendment['protocol_sha256']
    assert sha(ROOT/'requests.jsonl')==lock['requests_sha256'] and sha(ROOT/'protocol.json')==lock['protocol_sha256']
    assert sha(ROOT/'input_audit.json')==lock['input_audit_sha256'] and audit['passed']
    assert audit['requests_sha256']==lock['requests_sha256'] and audit['protocol_sha256']==lock['protocol_sha256']
    job=os.environ['SLURM_JOB_ID'];started=time.monotonic()
    save(out/'status.json',dict(status='verifying_model',job=job,shard=shard,gpu_seconds=0,started_epoch=time.time()))
    for n,s in load(ROOT/'base.lock.json')['files'].items():assert (MODEL/n).stat().st_size==s['bytes'] and sha(MODEL/n)==s['sha256']
    config=load(MODEL/'config.json');context_limit=config['text_config']['max_position_embeddings']
    assert context_limit>=protocol['max_input_tokens']+protocol['max_new_tokens']
    import torch,transformers
    assert transformers.__version__=='5.19.0' and hasattr(transformers.GenerationConfig(),'prefill_chunk_size')
    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']));torch.set_num_interop_threads(1)
    old=torch.accelerator.current_accelerator
    def detect(*args,**kwargs):
        try:return old(*args,**kwargs)
        except RuntimeError as exc:
            if str(exc)!='Cannot access accelerator device when none is available.':raise
            return None
    torch.accelerator.current_accelerator=detect
    save(out/'status.json',dict(status='loading_model',job=job,shard=shard,gpu_seconds=0,started_epoch=time.time()))
    processor=transformers.AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model=transformers.Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,dtype=torch.float32,device_map={'':'cpu'},
        trust_remote_code=False,local_files_only=True,attn_implementation='sdpa').eval()
    assert {p.device.type for p in model.parameters()}=={'cpu'}
    runtime=dict(job=job,shard=shard,device='cpu',dtype='float32',host=platform.node(),threads=torch.get_num_threads(),
        torch=str(torch.__version__),transformers=transformers.__version__,base_revision=lock['base_revision'],runner_sha256=sha(__file__),
        requests_sha256=lock['requests_sha256'],max_input_tokens=protocol['max_input_tokens'],model_context_limit=context_limit,
        max_new_tokens=256,batch=1,loaded_seconds=time.monotonic()-started,attention='sdpa',prefill_chunk_size=CHUNK,gpu_seconds=0,
        execution_order='Shortest prompt first within each prespecified shard; each request is an independent conversation.')
    save(out/'runtime.json',runtime)
    rows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines() if json.loads(s)['shard']==shard]
    assert len(rows)==3
    validation_row=next(r for r in rows if r['condition'] in ('full_atoms','se3_full_atoms'))
    attempts=[]
    for CHUNK in CHUNK_CANDIDATES:
        check_dir=out/('prefill_candidate_'+str(CHUNK));check_dir.mkdir(exist_ok=True)
        try:
            validate_prefill(model,processor,validation_row,check_dir,torch)
        except AssertionError as exc:
            attempts.append(dict(chunk=CHUNK,passed=False,error=str(exc)))
            save(check_dir/'failure.json',attempts[-1]);continue
        attempts.append(dict(chunk=CHUNK,passed=True))
        save(out/'prefill_validation.json',load(check_dir/'prefill_validation.json'));break
    else:raise RuntimeError('All prespecified prefill candidates failed the unchanged tolerances')
    save(out/'prefill_selection.json',dict(candidates=list(CHUNK_CANDIDATES),attempts=attempts,selected=CHUNK))
    runtime.update(prefill_chunk_size=CHUNK,amendment_sha256=sha(ROOT/'amendment.json'))
    save(out/'runtime.json',runtime)
    for r in sorted(rows,key=lambda r:(len(r['prompt']),r['request_id'])):
        f=out/'responses'/(r['request_id']+'.json')
        if f.exists():assert load(f)['prompt_sha256']==r['prompt_sha256'];continue
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        t=processor.apply_chat_template([{'role':'user','content':[{'type':'text','text':r['prompt']}]}],
            add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=False)
        width=t['input_ids'].shape[1];assert width<=protocol['max_input_tokens']
        save(out/'status.json',dict(status='generating',job=job,shard=shard,request_id=r['request_id'],condition=r['condition'],input_tokens=width,gpu_seconds=0,started_epoch=time.time()))
        export(shard);ts=time.monotonic()
        with torch.inference_mode():pred=model.generate(**t,do_sample=False,max_new_tokens=256,use_cache=True,prefill_chunk_size=CHUNK)
        ids=pred[0,width:].tolist();eos=model.generation_config.eos_token_id;ends=set(eos if isinstance(eos,list) else [eos])
        end=next((i+1 for i,n in enumerate(ids) if n in ends),len(ids));ids=ids[:end]
        save(f,{k:v for k,v in r.items() if k!='prompt'}|dict(raw_response=processor.tokenizer.decode(ids,skip_special_tokens=True),
            output_ids=ids,output_tokens=len(ids),input_tokens=width,input_ids_sha256=hashlib.sha256(json.dumps(t['input_ids'][0].tolist()).encode()).hexdigest(),
            runner_sha256=sha(__file__),job=job,inference_seconds=time.monotonic()-ts,prefill_chunk_size=CHUNK))
        print('COMPLETED',shard,r['condition'],width,round(time.monotonic()-ts),flush=True);export(shard)
    save(out/'completion.json',dict(job=job,shard=shard,requests=len(rows),actual_files=len(list((out/'responses').glob('*.json')))))
    save(out/'status.json',dict(status='completed',job=job,shard=shard,gpu_seconds=0,elapsed_seconds=time.monotonic()-started))


if __name__=='__main__':
    if sys.argv[1]=='submit':
        assert not (ROOT/'submission.json').exists(),'Already submitted'
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=32',
            '--mem=96G','--time=06:00:00','--array=0','--job-name='+NAME,'--chdir='+str(ROOT),'--output='+str(ROOT/'slurm.%A_%a.log'),
            '--wrap='+shlex.join([str(Path.home()/'proteinvlm_smoke/.venv/bin/python'),'-B',str(Path(__file__)),'run'])]
        reply=subprocess.check_output(args,text=True).strip();save(ROOT/'submission.json',dict(job=reply,command=args,expected_gpu_seconds=0));print('SUBMITTED',reply)
    else:
        shard=int(os.environ['SLURM_ARRAY_TASK_ID']);assert 0<=shard<2
        try:run(shard)
        except BaseException as e:
            save(ROOT/'results'/str(shard)/'failure.json',dict(type=type(e).__name__,message=str(e),job=os.environ.get('SLURM_JOB_ID')));raise
        finally:export(shard)
