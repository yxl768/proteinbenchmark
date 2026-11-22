"""Fixed-weight inference-position ablation; the official baseline is retained."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
    return h.hexdigest()
def load(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def generate_policy(llm,generate,embeddings,mask,prepared_positions,policy,**kwargs):
    """Override only rotary position IDs; physical KV cache positions stay unchanged."""
    import torch
    original=llm.prepare_inputs_for_generation
    width=embeddings.shape[1];trace=[]
    assert mask.shape==(1,width) and mask.all()
    if policy=='prepared_positions':
        assert prepared_positions.shape==mask.shape
        assert (prepared_positions[:,1:]>=prepared_positions[:,:-1]).all()
    else:assert policy=='official_default'

    def wrapped(input_ids,past_key_values=None,attention_mask=None,inputs_embeds=None,
                cache_position=None,position_ids=None,use_cache=True,**other):
        data=original(input_ids,past_key_values=past_key_values,attention_mask=attention_mask,
                      inputs_embeds=inputs_embeds,cache_position=cache_position,
                      position_ids=position_ids,use_cache=use_cache,**other)
        default=data['position_ids'];assert default is not None
        offset=attention_mask.shape[1]-width
        first=len(trace)==0
        assert offset==len(trace)
        assert default.shape==(1,width if first else 1)
        expected_default=torch.arange(width,device=mask.device).unsqueeze(0) if first else torch.tensor([[width-1+offset]],device=mask.device)
        assert torch.equal(default,expected_default)
        if policy=='prepared_positions':
            chosen=prepared_positions if first else prepared_positions[:,-1:]+offset
            data['position_ids']=chosen
        else:chosen=default
        cache=data.get('cache_position')
        if cache is not None:
            expected_cache=torch.arange(width,device=mask.device) if first else torch.tensor([width-1+offset],device=mask.device)
            assert torch.equal(cache,expected_cache)
        trace.append(dict(step=offset,width=chosen.shape[1],first=int(chosen[0,0]),last=int(chosen[0,-1]),
            positions_sha256=hashlib.sha256(chosen.contiguous().cpu().numpy().tobytes()).hexdigest(),
            physical_cache_last=int(cache[-1]) if cache is not None else None))
        return data

    llm.prepare_inputs_for_generation=wrapped
    try:
        output=generate(inputs_embeds=embeddings,attention_mask=mask,**kwargs)
    finally:llm.prepare_inputs_for_generation=original
    assert len(trace)==output.sequences.shape[1]
    return output,trace


def tiny_verification():
    import torch
    from transformers import LlamaConfig,LlamaForCausalLM
    torch.manual_seed(1851)
    cfg=LlamaConfig(vocab_size=48,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
        bos_token_id=1,eos_token_id=None,pad_token_id=0)
    model=LlamaForCausalLM(cfg).eval()
    ids=torch.tensor([[3,5,7,11,13,17]]);emb=model.get_input_embeddings()(ids);mask=torch.ones_like(ids)
    positions=torch.tensor([[0,1,1,1,2,3]])
    kw=dict(max_new_tokens=4,do_sample=False,use_cache=True,return_dict_in_generate=True,pad_token_id=0,eos_token_id=None)
    with torch.inference_mode():
        untouched=model.generate(inputs_embeds=emb,attention_mask=mask,**kw)
        baseline,bt=generate_policy(model,model.generate,emb,mask,positions,'official_default',**kw)
        assert torch.equal(untouched.sequences,baseline.sequences)
        changed,ct=generate_policy(model,model.generate,emb,mask,positions,'prepared_positions',**kw)
        dense=emb;pp=positions;expected=[]
        for i in range(4):
            value=model(inputs_embeds=dense,attention_mask=torch.ones(dense.shape[:2],dtype=torch.long),
                        position_ids=pp,use_cache=False).logits[:,-1,:].argmax(-1,keepdim=True)
            expected.append(int(value.item()))
            dense=torch.cat([dense,model.get_input_embeddings()(value)],dim=1)
            pp=torch.cat([pp,pp[:,-1:]+1],dim=1)
        assert changed.sequences[0].tolist()==expected
    return dict(passed=True,default_identity_tokens=baseline.sequences[0].tolist(),
        compressed_cache_tokens=changed.sequences[0].tolist(),independent_dense_tokens=expected,
        default_positions=bt,prepared_positions=ct)


def run():
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import shared_loader as shared
    shared.ROOT=Path.home()/'native_evolllama_20261115'
    job=os.environ['SLURM_JOB_ID'];out=ROOT/'results/0';out.mkdir(parents=True,exist_ok=True)
    before=time.monotonic()
    for p,h in load(ROOT/'packet.lock.json')['files'].items():assert sha(ROOT/p)==h,p
    save(out/'status.json',dict(status='position_implementation_check',job=job))
    check=subprocess.check_output([sys.executable,str(Path(__file__)),'test'],universal_newlines=True)
    save(out/'position_implementation_check.json',json.loads(check))
    save(out/'status.json',dict(status='verifying_weights',job=job))
    for f in load(ROOT/'model_manifest.json')['files']:
        p=shared.ROOT/'models'/f['path'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
    import torch,transformers
    save(out/'status.json',dict(status='loading_model',job=job))
    model=shared.init_model(torch,int(os.environ['SLURM_CPUS_PER_TASK']))
    rows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines()]
    assert len(rows)==42
    save(out/'runtime.json',dict(job=job,host=platform.node(),device='cpu',dtype='float32',
        torch=str(torch.__version__),transformers=transformers.__version__,threads=int(os.environ['SLURM_CPUS_PER_TASK']),
        seed=20261115,max_input_tokens=4096,max_new_tokens=256,do_sample=False,
        runner_sha256=sha(__file__),requests_sha256=sha(ROOT/'requests.jsonl'),protocol_sha256=sha(ROOT/'protocol.json'),
        model_manifest_sha256=sha(ROOT/'model_manifest.json'),gpu_seconds=0))
    for r in rows:
        path=out/'responses'/(r['request_id']+'.json');assert not path.exists()
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        files=[str(ROOT/f['path']) for f in r['pdb_files']]
        for f in r['pdb_files']:assert sha(ROOT/f['path'])==f['sha256']
        model.config.projection_fusion=r['projection_fusion'];model.projection.fusion=r['projection_fusion']
        start=time.monotonic()
        with torch.inference_mode():
            if r['condition']=='text_only':
                conv=model.llm.construct_conversations([r['prompt']])
                tokens=model.llm.tokenizer(conv,return_tensors='pt',padding=True,truncation=False)
                inp=dict(inputs_embeds=model.get_input_embeddings()(tokens['input_ids']),attention_mask=tokens['attention_mask'],
                    position_ids=torch.arange(tokens['input_ids'].shape[1]).unsqueeze(0))
            else:inp=model.prepare_inputs([files] if files else None,[r['sequences']],[r['prompt']])
            width=inp['inputs_embeds'].shape[1]
            assert width<=4096 and inp['attention_mask'].all() and torch.isfinite(inp['inputs_embeds']).all()
            ih=hashlib.sha256(inp['inputs_embeds'].contiguous().numpy().tobytes()).hexdigest()
            save(out/'status.json',dict(status='generating',job=job,request_id=r['request_id'],condition=r['condition'],policy=r['position_policy']))
            generated,trace=generate_policy(model.llm.model,model.generate,inp['inputs_embeds'],inp['attention_mask'],inp['position_ids'],r['position_policy'],
                pad_token_id=model.llm.tokenizer.pad_token_id,max_new_tokens=256,do_sample=False,use_cache=True,return_dict_in_generate=True)
        ids=generated.sequences[0].tolist();assert len(ids)<=256
        raw=model.llm.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=True)
        save(path,{k:v for k,v in r.items() if k not in ('prompt','sequences')}|dict(raw_response=raw,output_ids=ids,
            output_tokens=len(ids),input_tokens=width,input_embeddings_sha256=ih,
            prepared_position_ids=inp['position_ids'][0].tolist(),actual_position_trace=trace,
            native_structure_blocks=len(files),job=job,runner_sha256=sha(__file__),inference_seconds=time.monotonic()-start))
        print('ANSWER',r['question_id'],r['condition'],r['position_policy'],len(ids),flush=True)
    save(out/'completion.json',dict(job=job,requests=42,actual_files=len(list((out/'responses').glob('*.json'))),gpu_seconds=0))
    save(out/'status.json',dict(status='completed',job=job,elapsed_seconds=time.monotonic()-before,gpu_seconds=0))


if __name__=='__main__':
    if sys.argv[1]=='test':print(json.dumps(tiny_verification()))
    elif sys.argv[1]=='submit':
        path=ROOT/'submission.json'
        if path.exists():print('ALREADY_SUBMITTED',load(path)['job']);sys.exit(0)
        base=Path.home()/'native_evolllama_20261115'
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1',
              '--cpus-per-task=24','--mem=48G','--time=01:30:00','--job-name=pb_position19','--chdir='+str(ROOT),
              '--output='+str(ROOT/'position.%j.log'),'--wrap='+shlex.join([str(base/'env/bin/python'),'-B',str(Path(__file__)),'run'])]
        job=subprocess.check_output(args,universal_newlines=True).strip();save(path,dict(job=job,command=args,gpu_seconds=0));print('SUBMITTED',job)
    else:
        try:run()
        except BaseException as e:
            save(ROOT/'results/0/failure.json',dict(error=repr(e),job=os.environ.get('SLURM_JOB_ID')));raise
