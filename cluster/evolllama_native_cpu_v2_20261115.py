"""Official EvoLlama all-chain QA, with a documented CPU/dtype execution port."""
import ast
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
import types
from typing import List

ROOT=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def load(path):return json.loads(Path(path).read_text())


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False)+'\n');tmp.replace(path)


def init_model(torch,threads):
    import transformers
    assert transformers.__version__=='4.43.2'
    torch.set_num_threads(threads);torch.set_num_interop_threads(1);torch.manual_seed(20261115)
    sys.path.insert(0,str(ROOT/'upstream'))
    from src.model.protein_mpnn_utils import ProteinMPNN,parse_PDB,tied_featurize,StructureDatasetPDB
    p=ROOT/'upstream/src/model/structure_encoder.py'
    node=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='ProteinMPNNStructureEncoder')
    replacement=types.ModuleType('src.model.structure_encoder')
    replacement.__dict__.update(torch=torch,nn=torch.nn,copy=copy,List=List,ProteinMPNN=ProteinMPNN,parse_PDB=parse_PDB,
                                tied_featurize=tied_featurize,StructureDatasetPDB=StructureDatasetPDB,GearNetStructureEncoder=None)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),replacement.__dict__)
    sys.modules['src.model.structure_encoder']=replacement
    # The exact class above is unchanged. Omit unrelated optional GearNet/TorchDrug
    # imports. Override only hardware/dtype on the official Llama load call.
    original=transformers.LlamaForCausalLM.from_pretrained
    @classmethod
    def cpu_loader(cls,*args,**kwargs):
        assert kwargs.get('torch_dtype')=='auto' and kwargs.get('device_map')=='auto'
        kwargs.update(torch_dtype=torch.float32,device_map={'':'cpu'})
        return original(*args,**kwargs)
    transformers.LlamaForCausalLM.from_pretrained=cpu_loader
    from src.infer.infer import init_evo_llama
    try:
        model=init_evo_llama(structure_encoder_path=str(ROOT/'models/proteinmpnn.pt'),structure_encoder_name='ProteinMPNN',
            sequence_encoder_path=str(ROOT/'models/esm2'),llm_path=str(ROOT/'models/llm'),projection_path=str(ROOT/'models/projection_weights.bin'),
            projection_fusion=True,is_inference=True,use_flash_attention=False,use_lora=False,
            sequence_encoder_max_length=2048,llm_max_length=4096,protein_max_length=2048).eval()
    finally:transformers.LlamaForCausalLM.from_pretrained=original
    assert {p.device.type for p in model.parameters()}=={'cpu'}
    assert {p.dtype for p in model.parameters()}=={torch.float32}
    return model


def audit_model(model,rows,out,torch):
    paired=next(r for r in rows if r['condition']=='paired')
    moved=next(r for r in rows if r['condition']=='se3' and r['question_id']==paired['question_id'])
    from src.model.protein_mpnn_utils import parse_PDB,tied_featurize
    files=[str(ROOT/p['path']) for p in paired['pdb_files']]
    with torch.inference_mode():
        native=model.structure_encoder(files)
        seq=model.sequence_encoder(paired['sequences'])
        se3=model.structure_encoder([str(ROOT/p['path']) for p in moved['pdb_files']])
        assert native['representation'].shape==(2,574,128) and seq['representation'].shape==(2,574,1280)
        assert native['attention_mask'].all() and seq['attention_mask'].all()
        fusion=model.projection(native['representation'],seq['representation'])['fusion_embedding']
        fusion_moved=model.projection(se3['representation'],seq['representation'])['fusion_embedding']
        assert fusion.shape==(2,574,4096) and not torch.equal(fusion[0],fusion[1])
        assert torch.isfinite(fusion).all()
        se3_error=float((native['representation']-se3['representation']).abs().max())
        projected_se3_error=float((fusion-fusion_moved).abs().max())
        assert se3_error<=.002 and projected_se3_error<=.002
    tensor_checks=[]
    for path in files:
        protein,=parse_PDB(path,ca_only=False)
        chains=sorted(k[len('seq_chain_'):] for k in protein if k.startswith('seq_chain_'))
        f=tied_featurize([copy.deepcopy(protein)],torch.device('cpu'),{protein['name']:(chains,[])},None,None,None,None,None,ca_only=False)
        assert chains==['A','B','C','D'] and f[0].shape==(1,574,4,3) and f[2].all()
        assert f[5].unique().tolist()==[1,2,3,4] and protein['seq']==paired['sequences'][0]
        tensor_checks.append(dict(pdb_sha256=sha(path),chains=chains,coordinates_sha256=hashlib.sha256(f[0].numpy().tobytes()).hexdigest(),
            chain_encoding_sha256=hashlib.sha256(f[5].numpy().tobytes()).hexdigest(),residue_index_sha256=hashlib.sha256(f[12].numpy().tobytes()).hexdigest()))
    record=dict(passed=True,observed_chains_per_state=4,residues_per_state=574,source_tensors=tensor_checks,
        structure_embedding_shape=list(native['representation'].shape),sequence_embedding_shape=list(seq['representation'].shape),
        fused_embedding_shape=list(fusion.shape),state_features_differ=True,se3_max_abs_difference=se3_error,
        projected_se3_max_abs_difference=projected_se3_error,se3_atol=.002,sequence_fallback=False,truncated_residues=0,
        official_encoder_forward_calls=4,official_sequence_forward_calls=1,official_projection_forward_calls=2,
        native_feature_hashes=[hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in native['representation']],
        fused_feature_hashes=[hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in fusion],
        note='Preflight only, no QA generations. Exact model source except unrelated import isolation and CPU FP32 load override.')
    save(out/'input_path_audit.json',record)


def run(shard):
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    out=ROOT/'qa_results_v2'/str(shard);out.mkdir(parents=True,exist_ok=True);started=time.monotonic();job=os.environ['SLURM_JOB_ID']
    lock=load(ROOT/'native_cpu_v2.lock.json');assert sha(__file__)==lock['runner_sha256']
    for name,value in lock['files'].items():assert sha(ROOT/name)==value,name
    assert (ROOT/'stage_completion.json').exists()
    save(out/'status.json',dict(status='verifying_weights',job=job,shard=shard,gpu_seconds=0,started_epoch=time.time()))
    for r in load(ROOT/'model_manifest.json')['files']:
        path=ROOT/'models'/r['path'];assert path.stat().st_size==r['bytes'] and sha(path)==r['sha256'],r['path']
    import torch,transformers
    save(out/'status.json',dict(status='loading_model',job=job,shard=shard,gpu_seconds=0,started_epoch=time.time()))
    threads=int(os.environ['SLURM_CPUS_PER_TASK']);model=init_model(torch,threads)
    rows=[json.loads(s) for s in (ROOT/'requests.jsonl').read_text().splitlines() if json.loads(s)['shard']==shard];assert len(rows)==24
    audit_model(model,rows,out,torch)
    runtime=dict(job=job,shard=shard,host=platform.node(),device='cpu',dtype='float32',torch=str(torch.__version__),transformers=transformers.__version__,
        threads=threads,seed=20261115,runner_sha256=sha(__file__),requests_sha256=sha(ROOT/'requests.jsonl'),protocol_sha256=sha(ROOT/'protocol.json'),
        model_manifest_sha256=sha(ROOT/'model_manifest.json'),input_audit_sha256=sha(out/'input_path_audit.json'),
        max_input_tokens=4096,max_new_tokens=256,do_sample=False,batch=1,gpu_seconds=0,loaded_seconds=time.monotonic()-started,
        official_classes_unchanged=True,operational_amendment_sha256=sha(ROOT/'native_cpu_v2_amendment.json'),execution_port='Exclude optional TorchDrug/GearNet imports; load fixed Llama weights on CPU in FP32. Official prepare_inputs/generate; no learned adaptation.')
    save(out/'runtime.json',runtime)
    for r in rows:
        dest=out/'responses'/(r['request_id']+'.json')
        if dest.exists():assert load(dest)['prompt_sha256']==r['prompt_sha256'];continue
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        files=[str(ROOT/p['path']) for p in r['pdb_files']]
        assert all(sha(ROOT/p['path'])==p['sha256'] for p in r['pdb_files'])
        model.config.projection_fusion=r['projection_fusion']
        model.projection.fusion=r['projection_fusion']
        assert model.projection.fusion==model.config.projection_fusion
        before=time.monotonic()
        with torch.inference_mode():
            inputs=model.prepare_inputs([files] if files else None,[r['sequences']],[r['prompt']])
            width=inputs['inputs_embeds'].shape[1];assert width<=4096 and inputs['attention_mask'].all()
            assert torch.isfinite(inputs['inputs_embeds']).all()
            embedding_sha=hashlib.sha256(inputs['inputs_embeds'].contiguous().numpy().tobytes()).hexdigest()
            save(out/'status.json',dict(status='generating',job=job,shard=shard,request_id=r['request_id'],condition=r['condition'],input_tokens=width,
                native_structure_blocks=len(files),gpu_seconds=0,started_epoch=time.time()))
            generated=model.generate(inputs_embeds=inputs['inputs_embeds'],attention_mask=inputs['attention_mask'],
                pad_token_id=model.llm.tokenizer.pad_token_id,max_new_tokens=256,do_sample=False,use_cache=True,return_dict_in_generate=True)
        ids=generated.sequences[0].tolist();assert len(ids)<=256
        text=model.llm.tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=True)
        save(dest,{k:v for k,v in r.items() if k not in ('prompt','sequences')}|dict(raw_response=text,output_ids=ids,output_tokens=len(ids),
            input_tokens=width,input_embeddings_sha256=embedding_sha,native_structure_blocks=len(files),job=job,runner_sha256=sha(__file__),
            projection_fusion_flags=[model.config.projection_fusion,model.projection.fusion],
            inference_seconds=time.monotonic()-before))
        print('ANSWER',shard,r['question_id'],r['condition'],len(ids),flush=True)
    save(out/'completion.json',dict(job=job,shard=shard,requests=24,actual_files=len(list((out/'responses').glob('*.json'))),gpu_seconds=0))
    save(out/'status.json',dict(status='completed',job=job,shard=shard,elapsed_seconds=time.monotonic()-started,gpu_seconds=0))


if __name__=='__main__':
    if sys.argv[1]=='submit':
        dest=ROOT/'qa_v2_submission.json'
        if dest.exists():print('ALREADY_SUBMITTED',load(dest)['job']);sys.exit(0)
        dependency=load(ROOT/'stage4_verify_submission.json')['job'].split(';')[0];assert dependency.isdecimal()
        args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=32',
            '--mem=96G','--time=06:00:00','--array=0-2','--job-name=pb_evolllama_native','--dependency=afterok:'+dependency,
            '--chdir='+str(ROOT),'--output='+str(ROOT/'native.%A_%a.log'),
            '--wrap='+shlex.join([str(ROOT/'env/bin/python'),'-B',str(Path(__file__)),'run'])]
        job=subprocess.check_output(args,text=True).strip();save(dest,dict(job=job,command=args,expected_gpu_seconds=0));print('SUBMITTED',job)
    else:
        shard=int(os.environ['SLURM_ARRAY_TASK_ID'])
        try:run(shard)
        except BaseException as exc:save(ROOT/'qa_results_v2'/str(shard)/'failure.json',dict(error=repr(exc),job=os.environ.get('SLURM_JOB_ID')));raise
