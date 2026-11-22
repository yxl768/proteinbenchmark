"""New-family native QA with matched identifier and sequence controls, CPU only."""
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

ROOT = Path(__file__).resolve().parent
shared.ROOT = Path.home() / 'native_evolllama_20261115'
sha, load, save = shared.sha, shared.load, shared.save


def audit_pair(model, rows, torch):
    from src.model.protein_mpnn_utils import parse_PDB, tied_featurize
    first = rows[0]['question_id']
    examples = {r['condition']:r for r in rows if r['question_id']==first}
    parsed, features, hashes = {}, {}, {}
    for condition in ('paired','renumber','anonymous'):
        r=examples[condition]; tensors=[]
        for file,sequence in zip(r['pdb_files'],r['sequences']):
            path=ROOT/file['path'];protein,=parse_PDB(str(path),ca_only=False)
            chains=sorted(k[len('seq_chain_'):] for k in protein if k.startswith('seq_chain_'))
            count=r['chain_count'];length=len(sequence)
            expected=[chr((75 if condition=='anonymous' else 65)+i) for i in range(count)]
            assert chains==expected and protein['seq']==sequence and length+2<=2048
            f=tied_featurize([copy.deepcopy(protein)],torch.device('cpu'),{protein['name']:(chains,[])},None,None,None,None,None,ca_only=False)
            assert f[0].shape==(1,length,4,3) and f[2].all() and f[5].unique().tolist()==list(range(1,count+1))
            tensors.append([f[i] for i in (0,1,2,5,12)])
        parsed[condition]=tensors
        with torch.inference_mode():
            enc=model.structure_encoder([str(ROOT/p['path']) for p in r['pdb_files']])
            assert enc['representation'].shape==(2,length,128) and enc['attention_mask'].all()
        features[condition]=enc['representation']
        hashes[condition]=[hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in enc['representation']]
    differences={}
    with torch.inference_mode():
        sequence=model.sequence_encoder(examples['paired']['sequences'])
        assert sequence['representation'].shape==(2,length,1280) and sequence['attention_mask'].all()
        fusion=model.projection(features['paired'],sequence['representation'])['fusion_embedding']
        assert fusion.shape==(2,length,4096) and torch.isfinite(fusion).all() and not torch.equal(fusion[0],fusion[1])
        for condition in ('renumber','anonymous'):
            for original,changed in zip(parsed['paired'],parsed[condition]):
                assert all(torch.equal(x,y) for x,y in zip(original,changed)),condition
            other=model.projection(features[condition],sequence['representation'])['fusion_embedding']
            differences[condition]=dict(raw=float((features['paired']-features[condition]).abs().max()),projected=float((fusion-other).abs().max()))
            assert max(differences[condition].values())<=.002
    record=dict(passed=True,pair_id=rows[0]['pair_id'],residues=length,chains=count,all_backbone_rows_present=True,native_chain_encoding=True,
        tensor_identity_checked=['coordinates','sequence','mask','chain_encoding','residue_idx'],
        native_feature_sha256=hashes,identifier_control_errors=differences,atol=.002,
        state_features_differ=True,sequence_fallback=False,truncated_residues=0)
    return record


def audit(model,rows,out,torch):
    checks=[audit_pair(model,[r for r in rows if r['pair_id']==pair],torch) for pair in sorted({r['pair_id'] for r in rows})]
    save(out/'input_audit.json',dict(passed=all(c['passed'] for c in checks),pairs=checks))


def run():
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    shard=int(os.environ['SLURM_ARRAY_TASK_ID']);job=os.environ['SLURM_JOB_ID'];started=time.monotonic()
    out=ROOT/'results'/str(shard);out.mkdir(parents=True,exist_ok=True)
    for name,digest in load(ROOT/'packet.lock.json')['files'].items():assert sha(ROOT/name)==digest,name
    save(out/'status.json',dict(status='verifying_weights',job=job,shard=shard))
    for r in load(ROOT/'model_manifest.json')['files']:
        path=shared.ROOT/'models'/r['path'];assert path.stat().st_size==r['bytes'] and sha(path)==r['sha256'],r['path']
    import torch,transformers
    save(out/'status.json',dict(status='loading_model',job=job,shard=shard))
    threads=int(os.environ['SLURM_CPUS_PER_TASK']);model=shared.init_model(torch,threads)
    rows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines() if json.loads(s)['shard']==shard]
    assert len(rows)==load(ROOT/'protocol.json')['requests_per_shard'][str(shard)]
    audit(model,rows,out,torch)
    save(out/'runtime.json',dict(job=job,shard=shard,host=platform.node(),device='cpu',dtype='float32',threads=threads,
        torch=str(torch.__version__),transformers=transformers.__version__,seed=20261115,max_input_tokens=4096,max_new_tokens=256,
        do_sample=False,model_manifest_sha256=sha(ROOT/'model_manifest.json'),runner_sha256=sha(__file__),
        requests_sha256=sha(ROOT/'requests.jsonl'),protocol_sha256=sha(ROOT/'protocol.json'),
        input_audit_sha256=sha(out/'input_audit.json'),gpu_seconds=0,load_seconds=time.monotonic()-started))
    for r in rows:
        dest=out/'responses'/(r['request_id']+'.json')
        if dest.exists():assert load(dest)['prompt_sha256']==r['prompt_sha256'];continue
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        for p in r['pdb_files']:assert sha(ROOT/p['path'])==p['sha256']
        files=[str(ROOT/p['path']) for p in r['pdb_files']]
        model.config.projection_fusion=r['projection_fusion'];model.projection.fusion=r['projection_fusion']
        before=time.monotonic()
        with torch.inference_mode():
            inputs=model.prepare_inputs([files] if files else None,[r['sequences']],[r['prompt']])
            width=inputs['inputs_embeds'].shape[1];assert width<=4096 and inputs['attention_mask'].all() and torch.isfinite(inputs['inputs_embeds']).all()
            embedding_sha=hashlib.sha256(inputs['inputs_embeds'].contiguous().numpy().tobytes()).hexdigest()
            save(out/'status.json',dict(status='generating',job=job,shard=shard,request_id=r['request_id'],condition=r['condition'],input_tokens=width))
            generated=model.generate(inputs_embeds=inputs['inputs_embeds'],attention_mask=inputs['attention_mask'],
                pad_token_id=model.llm.tokenizer.pad_token_id,max_new_tokens=256,do_sample=False,use_cache=True,return_dict_in_generate=True)
        ids=generated.sequences[0].tolist();assert len(ids)<=256
        text=model.llm.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=True)
        save(dest,{k:v for k,v in r.items() if k not in ('prompt','sequences')}|dict(raw_response=text,output_ids=ids,output_tokens=len(ids),input_tokens=width,
            input_embeddings_sha256=embedding_sha,native_structure_blocks=len(files),job=job,runner_sha256=sha(__file__),
            projection_fusion_flags=[model.config.projection_fusion,model.projection.fusion],inference_seconds=time.monotonic()-before))
        print('ANSWER',shard,r['question_id'],r['condition'],len(ids),flush=True)
    save(out/'completion.json',dict(job=job,shard=shard,requests=len(rows),actual_files=len(list((out/'responses').glob('*.json'))),gpu_seconds=0))
    save(out/'status.json',dict(status='completed',job=job,shard=shard,elapsed_seconds=time.monotonic()-started,gpu_seconds=0))


if __name__=='__main__':
    if sys.argv[1]=='submit':
        receipt=ROOT/'submission.json'
        if receipt.exists():print('ALREADY_SUBMITTED',load(receipt)['job']);sys.exit(0)
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=32',
            '--mem=96G','--time=06:00:00','--array=0-2','--job-name=pb_native_families','--chdir='+str(ROOT),'--output='+str(ROOT/'native.%A_%a.log'),
            '--wrap='+shlex.join([str(shared.ROOT/'env/bin/python'),'-B',str(Path(__file__)),'run'])]
        job=subprocess.check_output(args,text=True).strip();save(receipt,dict(job=job,command=args,expected_gpu_seconds=0));print('SUBMITTED',job)
    else:
        try:run()
        except BaseException as exc:
            save(ROOT/'results'/os.environ.get('SLURM_ARRAY_TASK_ID','unknown')/'failure.json',dict(error=repr(exc),job=os.environ.get('SLURM_JOB_ID')))
            raise
