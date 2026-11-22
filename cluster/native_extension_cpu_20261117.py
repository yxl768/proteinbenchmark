"""Fixed-weight CPU-only native controls; official preparation and generation."""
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


def audit(model,rows,out,torch):
    from src.model.protein_mpnn_utils import parse_PDB,tied_featurize
    checks=[]
    with torch.inference_mode():
        for pair in sorted({r['pair_id'] for r in rows}):
            chosen=[r for r in rows if r['pair_id']==pair]
            qid=chosen[0]['question_id'];by={r['condition']:r for r in chosen if r['question_id']==qid}
            base=by['paired'];features={}
            for condition in ['paired','identical_A','se3','renumber','anonymous']:
                r=by[condition]
                for f,s in zip(r['pdb_files'],r['sequences']):
                    protein,=parse_PDB(str(ROOT/f['path']),ca_only=False)
                    chains=sorted(k[10:] for k in protein if k.startswith('seq_chain_'))
                    assert protein['seq']==s and len(chains)==r['chain_count'] and len(s)+2<=2048
                    tensor=tied_featurize([copy.deepcopy(protein)],torch.device('cpu'),{protein['name']:(chains,[])},None,None,None,None,None,ca_only=False)
                    assert tensor[2].all() and tensor[0].shape==(1,len(s),4,3)
                    assert tensor[5].unique().tolist()==list(range(1,len(chains)+1))
                enc=model.structure_encoder([str(ROOT/f['path']) for f in r['pdb_files']])
                assert enc['attention_mask'].all() and enc['representation'].shape==(2,len(base['sequences'][0]),128)
                features[condition]=enc['representation']
            seq=model.sequence_encoder(base['sequences'])
            assert seq['attention_mask'].all()
            fused=model.projection(features['paired'],seq['representation'])['fusion_embedding']
            assert not torch.equal(fused[0],fused[1]) and torch.isfinite(fused).all()
            same=model.projection(features['identical_A'],seq['representation'])['fusion_embedding']
            same_error=float((same[0]-same[1]).abs().max());assert same_error<=.002
            se3_error=projected_error=None
            if 'se3' in features:
                moved=model.projection(features['se3'],seq['representation'])['fusion_embedding']
                se3_error=float((features['se3']-features['paired']).abs().max())
                projected_error=float((moved-fused).abs().max())
                assert max(se3_error,projected_error)<=.002
            identifier_errors={}
            for condition in ['renumber','anonymous']:
                represented=model.projection(features[condition],seq['representation'])['fusion_embedding']
                error=float((represented-fused).abs().max());assert error<=.002
                identifier_errors[condition]=error
            checks.append(dict(pair_id=pair,passed=True,chains=base['chain_count'],residues=len(base['sequences'][0]),
                identifier_projected_errors=identifier_errors,all_backbone_rows_present=True,state_features_differ=True,truncated_residues=0,sequence_fallback=False,
                identical_projected_difference=same_error,se3_raw_difference=se3_error,se3_projected_difference=projected_error,atol=.002))
    save(out/'input_audit.json',dict(passed=True,pairs=checks))


def run():
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    shard=int(os.environ['SLURM_ARRAY_TASK_ID']);job=os.environ['SLURM_JOB_ID'];start=time.monotonic()
    out=ROOT/'results'/str(shard);out.mkdir(parents=True,exist_ok=True)
    for name,d in load(ROOT/'packet.lock.json')['files'].items():assert sha(ROOT/name)==d,name
    save(out/'status.json',dict(status='verifying_weights',job=job,shard=shard))
    for f in load(ROOT/'model_manifest.json')['files']:
        p=shared.ROOT/'models'/f['path'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
    import torch,transformers
    save(out/'status.json',dict(status='loading_model',job=job,shard=shard))
    model=shared.init_model(torch,int(os.environ['SLURM_CPUS_PER_TASK']))
    rows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines() if json.loads(s)['shard']==shard]
    assert len(rows)==load(ROOT/'protocol.json')['requests_per_shard'][str(shard)]
    audit(model,rows,out,torch)
    save(out/'runtime.json',dict(job=job,shard=shard,host=platform.node(),device='cpu',dtype='float32',threads=int(os.environ['SLURM_CPUS_PER_TASK']),
        torch=str(torch.__version__),transformers=transformers.__version__,seed=20261115,max_input_tokens=4096,max_new_tokens=256,do_sample=False,
        runner_sha256=sha(__file__),requests_sha256=sha(ROOT/'requests.jsonl'),protocol_sha256=sha(ROOT/'protocol.json'),
        model_manifest_sha256=sha(ROOT/'model_manifest.json'),input_audit_sha256=sha(out/'input_audit.json'),gpu_seconds=0))
    for r in rows:
        dest=out/'responses'/(r['request_id']+'.json')
        if dest.exists():assert load(dest)['prompt_sha256']==r['prompt_sha256'];continue
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        files=[str(ROOT/f['path']) for f in r['pdb_files']]
        model.config.projection_fusion=r['projection_fusion'];model.projection.fusion=r['projection_fusion']
        before=time.monotonic()
        with torch.inference_mode():
            inp=model.prepare_inputs([files] if files else None,[r['sequences']],[r['prompt']])
            width=inp['inputs_embeds'].shape[1]
            assert width<=4096 and inp['attention_mask'].all() and torch.isfinite(inp['inputs_embeds']).all()
            ih=hashlib.sha256(inp['inputs_embeds'].contiguous().numpy().tobytes()).hexdigest()
            save(out/'status.json',dict(status='generating',job=job,shard=shard,request_id=r['request_id'],condition=r['condition'],input_tokens=width))
            gen=model.generate(inputs_embeds=inp['inputs_embeds'],attention_mask=inp['attention_mask'],pad_token_id=model.llm.tokenizer.pad_token_id,
                max_new_tokens=256,do_sample=False,use_cache=True,return_dict_in_generate=True)
        ids=gen.sequences[0].tolist();assert len(ids)<=256
        raw=model.llm.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=True)
        save(dest,{k:v for k,v in r.items() if k not in ('prompt','sequences')}|dict(raw_response=raw,output_ids=ids,output_tokens=len(ids),input_tokens=width,
            input_embeddings_sha256=ih,native_structure_blocks=len(files),job=job,runner_sha256=sha(__file__),
            projection_fusion_flags=[model.config.projection_fusion,model.projection.fusion],inference_seconds=time.monotonic()-before))
        print('ANSWER',shard,r['question_id'],r['condition'],len(ids),flush=True)
    save(out/'completion.json',dict(job=job,shard=shard,requests=len(rows),actual_files=len(list((out/'responses').glob('*.json'))),gpu_seconds=0))
    save(out/'status.json',dict(status='completed',job=job,shard=shard,elapsed_seconds=time.monotonic()-start,gpu_seconds=0))


if __name__=='__main__':
    if sys.argv[1]=='submit':
        p=ROOT/'submission.json'
        if p.exists():print('ALREADY_SUBMITTED',load(p)['job']);sys.exit(0)
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=32',
              '--mem=96G','--time=06:00:00','--array=0-2','--job-name=pb_native_extension_20261117','--chdir='+str(ROOT),'--output='+str(ROOT/'native.%A_%a.log'),
              '--wrap='+shlex.join([str(shared.ROOT/'env/bin/python'),'-B',str(Path(__file__)),'run'])]
        job=subprocess.check_output(args,text=True).strip();save(p,dict(job=job,command=args,expected_gpu_seconds=0));print('SUBMITTED',job)
    else:
        try:run()
        except BaseException as e:
            save(ROOT/'results'/os.environ.get('SLURM_ARRAY_TASK_ID','unknown')/'failure.json',dict(error=repr(e),job=os.environ.get('SLURM_JOB_ID')))
            raise
