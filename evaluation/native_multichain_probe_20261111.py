"""Official, pinned ProteinMPNN native multichain encoder plus a development-only readout.

This E5 component experiment is NOT a pretrained protein-language-model QA result.
"""
import hashlib
import importlib.util
import json
import math
from collections import defaultdict,Counter
from itertools import product
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from conformation_grounding.io import *
from evaluation.native_heterocomplexes_20261110 import state,digest
from evaluation.remaining_task_screen_20261110 import EXP,OUT
from evaluation.interface_development_20261109 import RELEASE

ASSETS=ROOT/'resources/remaining_tasks_20261110/proteinmpnn'

def tensors(st,variant):
    coords=[];mask=[];idx=[];labels=[];lookup=[];offset=0
    for k,c in enumerate(st['chains']):
        lookup.append({});n=len(c['sequence'])
        for p in range(1,n+1):
            bb=c['backbone'].get(str(p),c['backbone'].get(p));lookup[-1][p]=offset+p-1
            coords.append([bb[a] for a in ('N','CA','C','O')] if bb else np.zeros((4,3)).tolist());mask.append(float(bb is not None));idx.append(offset+p-1+100*k);labels.append(k+1)
        offset+=n
    x=np.asarray(coords,dtype=np.float32)
    if variant=='se3':
        # Proper orthogonal rotation, plus translation, on every chain together.
        x=x@np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],np.float32)+np.array([13.,-7.,4.],np.float32)
    if variant=='chain_names_permuted':labels=[100-7*n for n in labels]
    if variant=='chain_breaks_removed':labels=[1]*len(labels);idx=list(range(len(idx)))
    return (torch.tensor(x)[None],torch.tensor(mask)[None],torch.tensor(idx)[None],torch.tensor(labels)[None]),lookup

def encode(model,utils,st,variant):
    (x,mask,idx,labels),lookup=tensors(st,variant)
    with torch.inference_mode():
        e,edges=model.features(x,mask,idx,labels);hv=torch.zeros((1,x.shape[1],128));he=model.W_e(e)
        attend=utils.gather_nodes(mask.unsqueeze(-1),edges).squeeze(-1)*mask.unsqueeze(-1)
        for layer in model.encoder_layers:hv,he=layer(hv,he,edges,mask,attend)
    hv=hv[0].numpy();he=he[0].numpy();edges=edges[0].numpy();valid=mask[0].numpy().astype(bool)
    lab=labels[0].numpy();cross=int(((lab[:,None]!=lab[edges])&(valid[:,None]&valid[edges])).sum())
    audit=dict(chains=len(st['chains']),actual_distinct_chain_ids=int(len(np.unique(lab))),residues=len(hv),observed_complete_backbone=int(valid.sum()),cross_chain_neighbor_edges=cross,variant=variant,
               input_sha256=hashlib.sha256(x.numpy().tobytes()+mask.numpy().tobytes()+idx.numpy().tobytes()+labels.numpy().tobytes()).hexdigest(),embedding_sha256=hashlib.sha256(hv.tobytes()+he.tobytes()).hexdigest())
    return dict(h=hv,e=he,edges=edges,valid=valid,lookup=lookup,audit=audit)

def feature(enc,k,i,l,j):
    a,b=enc['lookup'][k][i],enc['lookup'][l][j]
    if not enc['valid'][a] or not enc['valid'][b]:raise ValueError('query_backbone_incomplete')
    ee=[]
    for u,v in [(a,b),(b,a)]:
        where=np.flatnonzero(enc['edges'][u]==v)
        ee.append(enc['e'][u,where[0]] if len(where) else np.zeros(128))
    return np.concatenate([enc['h'][a]+enc['h'][b],np.abs(enc['h'][a]-enc['h'][b]),np.mean(ee,0)])

def fit_head(x,y):
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-6]=1;x=(x-mean)/scale
    def objective(w):
        logits=x@w[:-1]+w[-1];p=1/(1+np.exp(-np.clip(logits,-50,50)))
        loss=np.logaddexp(0,logits).mean()-np.mean(y*logits)+.5*np.dot(w[:-1],w[:-1])/len(y)
        grad=np.r_[x.T@(p-y)/len(y)+w[:-1]/len(y),np.mean(p-y)]
        return loss,grad
    opt=minimize(objective,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':400,'gtol':1e-7})
    assert opt.success
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=opt.x.tolist(),optimization_steps=int(opt.nit),train_loss=float(opt.fun))

def probability(head,feature):
    z=(feature-np.array(head['mean']))/np.array(head['scale']);w=np.array(head['weights']);v=z@w[:-1]+w[-1]
    return float(1/(1+np.exp(-np.clip(v,-50,50))))

def main():
    spec=dict(model='dauparas/ProteinMPNN v_48_020, official multichain encoder path, pinned 8907e6671bfbfc92303b5f79c4b5e6ce47cdef57',scope='E5 native multichain representation/readout experiment. No LLM or instruction-tuned protein-language checkpoint; not counted as completion of native multichain LLM QA.',input='Full deposited biological assemblies, native distinct chain IDs and original chain-break residue offsets. Missing backbone residues masked; no chain concatenation in primary.',training='Only two previously frozen original development homodimer cases. Independently ordered inter-chain residue pairs; 64 SHA-selected contact and 64 noncontact examples per state, CA <=7 or >=9 A. Frozen official encoder, L2 logistic readout on symmetric node/edge features; train-only standardization, regularization fixed at 1, no tuning on external families.',evaluation='All frozen heterogeneous family questions with complete query backbone, probability max over the specified chain-copy pairs. Threshold .5; pair success requires both state labels correct. SE3 and chain-name permutation invariance controls; removing chain breaks is a separately labelled invalid-input control.',random_seed=20261111)
    p=EXP/'native_multichain_probe_protocol.json'
    if p.exists():assert load(p)==spec
    else:dump(p,spec)
    torch.set_num_threads(4);torch.manual_seed(20261111)
    verification=load(ASSETS/'weight_git_verification.json');assert verification['matches'] and sha256(ASSETS/'verified_v_48_020.pt')==verification['sha256']
    modspec=importlib.util.spec_from_file_location('official_mpnn_20261111',ASSETS/'protein_mpnn_utils.py');utils=importlib.util.module_from_spec(modspec);modspec.loader.exec_module(utils)
    checkpoint=torch.load(ASSETS/'verified_v_48_020.pt',map_location='cpu',weights_only=True)
    model=utils.ProteinMPNN(num_letters=21,node_features=128,edge_features=128,hidden_dim=128,num_encoder_layers=3,num_decoder_layers=3,k_neighbors=checkpoint['num_edges'],augment_eps=0).eval()
    model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.requires_grad_(False)
    train=[];audit=[];training_sources=[]
    maps=read_jsonl(ROOT/'review/contact_paper_20261109/interface_development/maps.jsonl')
    for m in maps:
        for side in ('A','B'):
            s=state(RELEASE/m['source'][side]['path'],2,m['assemblies'][side]['assembly_id'],False);training_sources.append(s)
            enc=encode(model,utils,s,'native');audit.append(dict(pair_id=m['pair_id'],state=side,pool='development',**enc['audit']))
            assert len(s['chains'])==2 and enc['audit']['actual_distinct_chain_ids']==2
            good=[[p for p in c['ca'] if p in c['backbone']] for c in s['chains']];aa,bb=[np.array([c['ca'][i] for i in pp]) for c,pp in zip(s['chains'],good)];ds=cdist(aa,bb)
            for y,mask in [(1,ds<=7),(0,ds>=9)]:
                indices=sorted(np.argwhere(mask),key=lambda ij:digest(m['pair_id']+'|'+side+'|'+str(good[0][ij[0]])+'|'+str(good[1][ij[1]])))[:64]
                for i,j in indices:train.append((feature(enc,0,good[0][i],1,good[1][j]),y))
    head=fit_head(np.array([x for x,y in train]),np.array([y for x,y in train]))
    d=OUT/'native_multichain';dump(d/'head.json',head)
    cases=[]
    for name in ('heteromers','heteromer_expansion','heteromer_named','insulin_heteromer','insulin_matching_assemblies','bovine_insulin','bovine_insulin_AB'):
        f=OUT/name/'selected_cases.jsonl'
        if f.exists():cases.extend(read_jsonl(f))
    assert cases
    # Prohibit any exact sequence overlap with the two development complexes.
    devseq={c['sequence'] for s in training_sources for c in s['chains']}
    assert not devseq&{c['sequence'] for case in cases for s in case['states'].values() for c in s['chains']}
    outputs=[];invariance=[]
    for case in cases:
        vectors={}
        for side,st in case['states'].items():
            for variant in ('native','se3','chain_names_permuted','chain_breaks_removed'):
                enc=encode(model,utils,st,variant);audit.append(dict(pair_id=case['pair_id'],state=side,pool='external',**enc['audit']));vectors[side,variant]=enc
            base=vectors[side,'native']
            for variant in ('se3','chain_names_permuted','chain_breaks_removed'):
                other=vectors[side,variant];err=float(np.max(np.abs(base['h']-other['h'])));invariance.append(dict(pair_id=case['pair_id'],state=side,variant=variant,max_node_embedding_error=err))
                if variant=='chain_names_permuted':assert err==0
                if variant=='se3':assert err<.002
        for q in case['questions']:
            for variant in ('native','se3','chain_names_permuted','chain_breaks_removed'):
                row=dict(question_id=q['question_id'],pair_id=case['pair_id'],group=case['group'],variant=variant,probabilities={},predictions={},targets={},status='supported');outputs.append(row)
                try:
                    for side,st in case['states'].items():
                        groups=[[k for k,c in enumerate(st['chains']) if c['sequence']==q['sequences'][s]] for s in ('X','Y')]
                        probs=[probability(head,feature(vectors[side,variant],k,q['positions'][0],l,q['positions'][1])) for k,l in product(*groups)]
                        row['probabilities'][side]=max(probs);row['predictions'][side]=int(max(probs)>=.5);row['targets'][side]=int(q['distances'][side]<8)
                    row['pair_correct']=row['predictions']==row['targets']
                except ValueError as exc:row.update(status='unsupported',reason=str(exc))
        write_jsonl(d/'predictions.jsonl',outputs);write_jsonl(d/'encoder_audit.jsonl',audit);write_jsonl(d/'invariance.jsonl',invariance)
        print('NATIVE_ENCODED',case['pair_id'],flush=True)
    scores={}
    for variant in ('native','se3','chain_names_permuted','chain_breaks_removed'):
        rows=[r for r in outputs if r['variant']==variant and r['status']=='supported'];groups=defaultdict(list)
        for r in rows:groups[r['group']].append(r['pair_correct'])
        scores[variant]=dict(supported_questions=len(rows),families=len(groups),pair_correct=sum(r['pair_correct'] for r in rows),family_macro_pair_accuracy=float(np.mean([np.mean(v) for v in groups.values()])) if groups else None)
    summary=dict(scope=spec['scope'],training_samples=len(train),training_complex_groups=len(maps),scores=scores,actual_encoder_calls=len(audit),official_checkpoint_sha256=verification['sha256'],official_source_sha256=sha256(ASSETS/'protein_mpnn_utils.py'),head_sha256=sha256(d/'head.json'))
    dump(d/'summary.json',summary);print(summary,flush=True)

if __name__=='__main__':main()
