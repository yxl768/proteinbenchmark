"""CPU-only, fixed-weight official EvoLlama positive-control calibration."""
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import shared_loader as shared

ROOT=Path(__file__).resolve().parent
shared.ROOT=Path.home()/'native_evolllama_20261115'
sha,load,save=shared.sha,shared.load,shared.save


def run():
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    job=os.environ['SLURM_JOB_ID'];out=ROOT/'results/0';out.mkdir(parents=True,exist_ok=True)
    before=time.monotonic()
    for n,h in load(ROOT/'packet.lock.json')['files'].items():assert sha(ROOT/n)==h,n
    save(out/'status.json',dict(status='verifying_weights',job=job))
    for f in load(ROOT/'model_manifest.json')['files']:
        p=shared.ROOT/'models'/f['path'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
    import torch,transformers
    save(out/'status.json',dict(status='loading_model',job=job))
    model=shared.init_model(torch,int(os.environ['SLURM_CPUS_PER_TASK']))
    rows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines()]
    assert len(rows)==24
    from src.model.protein_mpnn_utils import parse_PDB,tied_featurize
    checks=[]
    paired=next(r for r in rows if r['condition']=='native_AB')
    with torch.inference_mode():
        for f,s in zip(paired['pdb_files'],paired['sequences']):
            path=ROOT/f['path'];assert sha(path)==f['sha256']
            protein,=parse_PDB(str(path),ca_only=False)
            chains=sorted(k[10:] for k in protein if k.startswith('seq_chain_'))
            tensors=tied_featurize([copy.deepcopy(protein)],torch.device('cpu'),{protein['name']:(chains,[])},None,None,None,None,None,ca_only=False)
            assert protein['seq']==s and len(s)==558 and len(chains)==2 and tensors[2].all()
            assert tensors[0].shape==(1,558,4,3)
            checks.append(dict(path=f['path'],sha256=sha(path),residues=558,chains=chains,all_backbone_present=True))
    save(out/'input_audit.json',dict(passed=True,files=checks,reconstructed_rows=0,truncated_rows=0))
    save(out/'runtime.json',dict(job=job,host=platform.node(),device='cpu',dtype='float32',threads=int(os.environ['SLURM_CPUS_PER_TASK']),
        torch=str(torch.__version__),transformers=transformers.__version__,seed=20261115,max_input_tokens=4096,max_new_tokens=256,do_sample=False,
        runner_sha256=sha(__file__),requests_sha256=sha(ROOT/'requests.jsonl'),protocol_sha256=sha(ROOT/'protocol.json'),
        model_manifest_sha256=sha(ROOT/'model_manifest.json'),input_audit_sha256=sha(out/'input_audit.json'),gpu_seconds=0))
    for r in rows:
        dest=out/'responses'/(r['request_id']+'.json')
        assert not dest.exists(),'No silent output overwrite or success-selected resume'
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        start=time.monotonic();files=[str(ROOT/f['path']) for f in r['pdb_files']]
        model.config.projection_fusion=r['projection_fusion'];model.projection.fusion=r['projection_fusion']
        with torch.inference_mode():
            if r['condition']=='text_only':
                conv=model.llm.construct_conversations([r['prompt']])
                tokenized=model.llm.tokenizer(conv,return_tensors='pt',padding=True,truncation=False)
                inp=dict(inputs_embeds=model.get_input_embeddings()(tokenized['input_ids']),attention_mask=tokenized['attention_mask'])
                input_ids=tokenized['input_ids'][0].tolist()
            else:
                inp=model.prepare_inputs([files] if files else None,[r['sequences']],[r['prompt']]);input_ids=None
            width=inp['inputs_embeds'].shape[1]
            assert width<=4096 and inp['attention_mask'].all() and torch.isfinite(inp['inputs_embeds']).all()
            ih=hashlib.sha256(inp['inputs_embeds'].contiguous().numpy().tobytes()).hexdigest()
            save(out/'status.json',dict(status='generating',job=job,request_id=r['request_id'],condition=r['condition'],input_tokens=width))
            generated=model.generate(inputs_embeds=inp['inputs_embeds'],attention_mask=inp['attention_mask'],pad_token_id=model.llm.tokenizer.pad_token_id,
                max_new_tokens=256,do_sample=False,use_cache=True,return_dict_in_generate=True)
        ids=generated.sequences[0].tolist();assert len(ids)<=256
        raw=model.llm.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=True)
        save(dest,{k:v for k,v in r.items() if k not in ('prompt','sequences')}|dict(raw_response=raw,output_ids=ids,output_tokens=len(ids),input_tokens=width,
            input_ids=input_ids,input_embeddings_sha256=ih,native_structure_blocks=len(files),job=job,runner_sha256=sha(__file__),
            projection_fusion_flags=[model.config.projection_fusion,model.projection.fusion],inference_seconds=time.monotonic()-start))
        print('ANSWER',r['question_id'],r['condition'],len(ids),flush=True)
    save(out/'completion.json',dict(job=job,requests=24,actual_files=len(list((out/'responses').glob('*.json'))),gpu_seconds=0))
    save(out/'status.json',dict(status='completed',job=job,elapsed_seconds=time.monotonic()-before,gpu_seconds=0))


if __name__=='__main__':
    if sys.argv[1]=='submit':
        p=ROOT/'submission.json'
        if p.exists():print('ALREADY_SUBMITTED',load(p)['job']);sys.exit(0)
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=24',
              '--mem=48G','--time=06:00:00','--job-name=pb_native_cal19','--chdir='+str(ROOT),'--output='+str(ROOT/'native.%j.log'),
              '--wrap='+shlex.join([str(shared.ROOT/'env/bin/python'),'-B',str(Path(__file__)),'run'])]
        job=subprocess.check_output(args,text=True).strip();save(p,dict(job=job,command=args,expected_gpu_seconds=0));print('SUBMITTED',job)
    else:
        try:run()
        except BaseException as e:
            save(ROOT/'results/0/failure.json',dict(error=repr(e),job=os.environ.get('SLURM_JOB_ID')));raise
