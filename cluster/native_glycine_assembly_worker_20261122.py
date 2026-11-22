"""Full four-chain EvoLlama inference with aligned observed backbone masks."""
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

from dispatch import ROOT,read,save,sha,verify
from input_parser import parse_seqres_pdb
import shared_loader as shared


def fingerprint(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def check_model(model,torch,plan,rows):
    from src.model.protein_mpnn_utils import tied_featurize
    sample=next(r for r in rows if r['condition']=='paired')
    roles={r['condition']:r for r in rows if r['question_id']==sample['question_id'] and r['mode']=='json'}
    length=plan['positions'];master=None;proof={};features={}
    for variant in ('paired','swapped','renumber','anonymous'):
        q=roles[variant];paths=[]
        for f,seq in zip(q['pdb_files'],q['sequences']):
            path=ROOT/f['path'];assert sha(path)==f['sha256'];paths.append(str(path))
            if f['sha256'] in proof:continue
            record,=parse_seqres_pdb(path);chains=sorted(k[10:] for k in record if k.startswith('seq_chain_'))
            assert len(chains)==4 and seq==record['seq'] and len(seq)==length
            ft=tied_featurize([copy.deepcopy(record)],torch.device('cpu'),{record['name']:(chains,[])},None,None,None,None,None,ca_only=False)
            X,mask,ids=ft[0],ft[2].bool(),ft[5]
            assert X.shape==(1,length,4,3) and ids.unique().tolist()==[1,2,3,4]
            assert fingerprint(mask[0])==plan['mask_bits_sha256'] and mask.sum().item()==plan['common']
            if master is None:master=mask[0]
            assert torch.equal(master,mask[0]) and not X[~mask].count_nonzero()
            _,knn=model.structure_encoder.model.features(X,ft[2],ft[12],ids)
            both=mask[0,:,None]&mask[0,knn[0]]
            cross=((ids[0,knn[0]]<=2)!=(ids[0,:,None]<=2))&both
            assert int(cross.sum())>0
            proof[f['sha256']]=dict(labels=chains,residues=length,observed=int(mask.sum()),mask=fingerprint(mask[0]),different_partner_edges=int(cross.sum()))
        enc=model.structure_encoder(paths)
        assert enc['representation'].shape==(2,length,128) and enc['attention_mask'].all()
        assert torch.isfinite(enc['representation']).all() and not enc['representation'][:,~master].count_nonzero()
        features[variant]=enc['representation']
    s=model.sequence_encoder(sample['sequences'])
    assert s['representation'].shape==(2,length,1280) and s['attention_mask'].all() and torch.equal(s['representation'][0],s['representation'][1])
    fuse={k:model.projection(v,s['representation'])['fusion_embedding'] for k,v in features.items()}
    pair=fuse['paired'];assert pair.shape==(2,length,4096) and torch.isfinite(pair).all()
    assert not torch.equal(pair[0],pair[1]) and torch.equal(pair[0,~master],pair[1,~master])
    err={k:float((v-(pair.flip(0) if k=='swapped' else pair)).abs().max()) for k,v in fuse.items() if k!='paired'}
    assert max(err.values())<=.002,err
    return dict(passed=True,states=proof,positions=length,common=plan['common'],errors=err,untruncated_ESM2=True,
        sequence_features=fingerprint(s['representation'][0]),native_A=fingerprint(pair[0]),native_B=fingerprint(pair[1]),
        masked_structure_zero=True,full_chains=4,structure_encoder='ProteinMPNN',sequence_encoder='ESM2')


def run(unit):
    verify();plan=read(ROOT/'protocol.json');job=os.environ['SLURM_JOB_ID']
    assert os.environ['SLURM_JOB_NAME']=='pb_gly22_'+unit and os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    out=ROOT/'results'/unit
    rows=[r for line in (ROOT/'requests.jsonl').read_text().splitlines() if (r:=json.loads(line))['shard']==int(unit)]
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    shared.ROOT=Path.home()/'native_evolllama_20261115'
    for f in read(ROOT/'model_manifest.json')['files']:
        p=shared.ROOT/'models'/f['path'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
    for f,h in plan['official_source'].items():assert sha(shared.ROOT/'upstream'/f)==h
    import torch,transformers
    model=shared.init_model(torch,int(os.environ['SLURM_CPUS_PER_TASK']))
    model.structure_encoder.forward.__globals__['parse_PDB']=parse_seqres_pdb
    tok=model.llm.tokenizer
    with torch.inference_mode():proof=check_model(model,torch,plan,rows)
    save(out/'input_audit.json',proof)
    letters={k:[tok.encode(s,add_special_tokens=False) for s in (k,' '+k)] for k in 'ABCDE'}
    assert all(len(w)==1 for v in letters.values() for w in v)
    letters={k:[w[0] for w in v] for k,v in letters.items()}
    rt=dict(job=job,shard=unit,host=platform.node(),model=sha(ROOT/'model_manifest.json'),protocol=sha(ROOT/'protocol.json'),
        runner=sha(__file__),parser=sha(ROOT/'input_parser.py'),audit=sha(out/'input_audit.json'),dtype='float32',
        transformers=transformers.__version__,torch=str(torch.__version__),seed=20261115,option_tokens=letters,do_sample=False)
    save(out/'runtime.json',rt)
    for r in rows:
        dest=out/'responses'/(r['request_id']+'.json');assert not dest.exists()
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        files=[str(ROOT/f['path']) for f in r['pdb_files']];model.config.projection_fusion=model.projection.fusion=bool(files)
        started=time.monotonic();limit=r['max_new_tokens']
        with torch.inference_mode():
            if not r['sequences']:
                conv=model.llm.construct_conversations([r['prompt']]);e=tok(conv,return_tensors='pt',padding=True,truncation=False)
                inp=dict(inputs_embeds=model.get_input_embeddings()(e['input_ids']),attention_mask=e['attention_mask'])
            else:inp=model.prepare_inputs([files] if files else None,[r['sequences']],[r['prompt']])
            em=inp['inputs_embeds'];assert em.shape[1]+limit<=4096 and inp['attention_mask'].all() and torch.isfinite(em).all()
            if r['sequences']:assert em.shape[1]>=2*plan['positions']
            gen=model.generate(inputs_embeds=em,attention_mask=inp['attention_mask'],pad_token_id=tok.pad_token_id,max_new_tokens=limit,
                do_sample=False,use_cache=True,return_dict_in_generate=True,output_scores=r['mode']=='choice')
        ids=gen.sequences[0].tolist();assert 0<len(ids)<=limit;scores={}
        if r['mode']=='choice':
            logits=gen.scores[0][0].float();assert len(ids)==1 and ids[0]==logits.argmax().item()
            raw=tok.decode(ids,skip_special_tokens=False)
            scores=dict(option_scores={k:[logits[i].item() for i in v] for k,v in letters.items()},vocabulary_logsumexp=logits.logsumexp(0).item())
        else:raw=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=True)
        save(dest,dict(request_id=r['request_id'],mode=r['mode'],condition=r['condition'],job=job,runner=rt['runner'],parser=rt['parser'],
            prompt_sha256=r['prompt_sha256'],native_blocks=len(files),input_tokens=em.shape[1],embeddings_sha256=fingerprint(em),
            output_ids=ids,output_tokens=len(ids),seconds=time.monotonic()-started,raw_response=raw,**scores))
        print('ANSWER',r['request_id'],flush=True)
    n=len(list((out/'responses').glob('*.json')));assert len(rows)==n==plan['per_shard'][unit]
    save(out/'completion.json',dict(job=job,shard=unit,requests=len(rows),responses=n))


if __name__=='__main__':
    action,unit=sys.argv[1:];assert action=='run' and unit in ('0','1','2');run(unit)
