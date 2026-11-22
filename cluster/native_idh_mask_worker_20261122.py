"""Frozen end-to-end EvoLlama evaluation using both complete SEQRES and common observed coordinates."""
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

from dispatch import ROOT, read, save, sha, verify
from input_parser import parse_seqres_pdb
import shared_loader as shared


def tensor_sha(t):return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def audit(model,rows,torch,plan):
    from src.model.protein_mpnn_utils import tied_featurize
    qid=rows[0]['question_id'];subset={r['condition']:r for r in rows if r['question_id']==qid}
    master=None;reps={};audit_states={}
    for cond in ('paired','swapped','identical_A','se3','renumber','anonymous'):
        q=subset[cond];paths=[]
        for f,sequence in zip(q['pdb_files'],q['sequences']):
            path=ROOT/f['path'];assert sha(path)==f['sha256'];paths.append(str(path))
            p,=parse_seqres_pdb(path);chains=sorted(k[10:] for k in p if k.startswith('seq_chain_'))
            assert p['seq']==sequence and len(chains)==2 and len(sequence)==plan['full_rows']
            ft=tied_featurize([copy.deepcopy(p)],torch.device('cpu'),{p['name']:(chains,[])},None,None,None,None,None,ca_only=False)
            X,mask,chain=ft[0],ft[2].bool(),ft[5];assert X.shape==(1,693,4,3) and chain.unique().tolist()==[1,2]
            assert int(mask.sum())==plan['common_rows'] and tensor_sha(mask[0])==plan['mask_bits_sha256']
            if master is None:master=mask
            assert torch.equal(master,mask) and torch.equal(X[~mask],torch.zeros_like(X[~mask]))
            if f['sha256'] not in audit_states:
                _,neighbors=model.structure_encoder.model.features(X,ft[2],ft[12],chain)
                across=(chain[0,neighbors[0]]!=chain[0,:,None]) & mask[0,:,None] & mask[0,neighbors[0]]
                assert int(across.sum())>0
                audit_states[f['sha256']]=dict(coordinates_sha256=tensor_sha(X),chain_encoding_sha256=tensor_sha(chain),mask_sha256=tensor_sha(mask[0]),
                    interchain_edges=int(across.sum()),residues=693,observed=int(mask.sum()),chains=chains)
        encoded=model.structure_encoder(paths);rep=encoded['representation'];reps[cond]=rep
        assert rep.shape==(2,693,128) and encoded['attention_mask'].all() and torch.isfinite(rep).all()
        assert (rep[:,~master[0],:]==0).all()
    seq=model.sequence_encoder(subset['paired']['sequences'])
    assert seq['representation'].shape==(2,693,1280) and seq['attention_mask'].all() and torch.equal(seq['representation'][0],seq['representation'][1])
    fused={k:model.projection(v,seq['representation'])['fusion_embedding'] for k,v in reps.items()}
    main=fused['paired'];assert main.shape==(2,693,4096) and torch.isfinite(main).all() and not torch.equal(main[0],main[1])
    assert torch.equal(main[0,~master[0]],main[1,~master[0]])
    errors={k:float((v-main).abs().max()) for k,v in fused.items() if k in ('se3','renumber','anonymous')}
    errors['swapped']=float((fused['swapped']-main.flip(0)).abs().max())
    errors['identical_A']=float((fused['identical_A'][1]-main[0]).abs().max())
    assert max(errors.values())<=.002,errors
    return dict(passed=True,actual_encoder=True,full_rows=693,common_rows=int(master.sum()),masked_structure_representation_zero=True,
        masked_fused_rows_equal_across_states=True,no_truncation=True,states=audit_states,projection_errors=errors,
        fused_A=tensor_sha(main[0]),fused_B=tensor_sha(main[1]),sequence_features_sha256=tensor_sha(seq['representation'][0]))


def run(shard):
    verify();plan=read(ROOT/'protocol.json');job=os.environ['SLURM_JOB_ID']
    assert os.environ['SLURM_JOB_NAME']=='pb_idhmask22_'+shard and os.environ['SLURM_JOB_PARTITION']=='freecpuQ'
    out=ROOT/'results'/shard
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    shared.ROOT=Path.home()/'native_evolllama_20261115'
    for f in read(ROOT/'model_manifest.json')['files']:
        p=shared.ROOT/'models'/f['path'];assert p.stat().st_size==f['bytes'] and sha(p)==f['sha256']
    for f,h in plan['official_source_sha256'].items():assert sha(shared.ROOT/'upstream'/f)==h
    import torch,transformers
    model=shared.init_model(torch,int(os.environ['SLURM_CPUS_PER_TASK']));model.structure_encoder.forward.__globals__['parse_PDB']=parse_seqres_pdb
    tok=model.llm.tokenizer
    letters={k:[tok.encode(sp,add_special_tokens=False) for sp in (k,' '+k)] for k in 'ABCDE'}
    assert all(len(seq)==1 for v in letters.values() for seq in v)
    letters={k:[seq[0] for seq in v] for k,v in letters.items()}
    rows=[];free=[]
    for mode,path in [('json','requests.jsonl'),('choice','choices.jsonl')]:
        subset=[r for line in (ROOT/path).read_text().splitlines() if (r:=json.loads(line))['shard']==int(shard)]
        if mode=='json':free=subset
        rows.extend((mode,r) for r in subset)
    assert len(rows)==57 and len(free)==33
    with torch.inference_mode():proof=audit(model,free,torch,plan)
    save(out/'input_audit.json',proof)
    rt=dict(job=job,shard=shard,host=platform.node(),dtype='float32',partition='freecpuQ',runner=sha(__file__),parser=sha(ROOT/'input_parser.py'),
        model_manifest=sha(ROOT/'model_manifest.json'),protocol=sha(ROOT/'protocol.json'),torch=str(torch.__version__),transformers=transformers.__version__,
        audit=sha(out/'input_audit.json'),seed=20261115,option_tokens=letters,do_sample=False)
    save(out/'runtime.json',rt)
    for mode,r in rows:
        dest=out/'responses'/(r['request_id']+'.json');assert not dest.exists()
        assert hashlib.sha256(r['prompt'].encode()).hexdigest()==r['prompt_sha256']
        files=[str(ROOT/f['path']) for f in r['pdb_files']];model.config.projection_fusion=model.projection.fusion=bool(files)
        start=time.monotonic()
        with torch.inference_mode():
            if mode=='choice' and r['condition']=='text_facts':
                conv=model.llm.construct_conversations([r['prompt']]);e=tok(conv,return_tensors='pt',padding=True,truncation=False)
                inp=dict(inputs_embeds=model.get_input_embeddings()(e['input_ids']),attention_mask=e['attention_mask'])
            else:inp=model.prepare_inputs([files] if files else None,[r['sequences']],[r['prompt']])
            embed=inp['inputs_embeds'];limit=1 if mode=='choice' else 256
            assert embed.shape[1]+limit<=4096 and inp['attention_mask'].all() and torch.isfinite(embed).all()
            gen=model.generate(inputs_embeds=embed,attention_mask=inp['attention_mask'],pad_token_id=tok.pad_token_id,
                max_new_tokens=limit,do_sample=False,use_cache=True,return_dict_in_generate=True,output_scores=mode=='choice')
        ids=gen.sequences[0].tolist();assert 0<len(ids)<=limit
        if mode=='json': raw=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=True);scores={}
        else:
            logits=gen.scores[0][0].float();assert len(ids)==1 and ids[0]==logits.argmax().item()
            raw=tok.decode(ids,skip_special_tokens=False)
            scores=dict(option_scores={k:[logits[i].item() for i in v] for k,v in letters.items()},vocabulary_logsumexp=logits.logsumexp(0).item())
        save(dest,dict(mode=mode,job=job,request_id=r['request_id'],prompt_sha256=r['prompt_sha256'],runner=rt['runner'],parser=rt['parser'],
            native_blocks=len(files),input_tokens=embed.shape[1],embeddings_sha256=tensor_sha(embed),output_ids=ids,output_tokens=len(ids),
            raw_response=raw,seconds=time.monotonic()-start,**scores))
        print('ANSWER',mode,r['request_id'],flush=True)
    save(out/'completion.json',dict(job=job,shard=shard,requests=len(rows),responses=len(list((out/'responses').glob('*.json')))))


if __name__=='__main__':
    action,shard=sys.argv[1:];assert action=='run' and shard in ('0','1','2');run(shard)
