"""Three-seed CPU harness controls, not ESM3/DPLM learned representations."""
from __future__ import annotations
import argparse
import time
from collections import Counter, defaultdict
import numpy as np
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl

AA='ARNDCQEGHILKMFPSTWYV'

def validate_split():
    directory=ROOT/'splits/family_holdout_v2'; lock=load(directory/'split.lock.json')
    for name,digest in lock['files'].items():
        if sha256(directory/name)!=digest: raise ValueError('Split changed: '+name)
    rows=read_jsonl(directory/'split_manifest.jsonl'); owners=defaultdict(set)
    for r in rows: owners[r['family_component_id']].add(r['split'])
    if any(len(v)!=1 for v in owners.values()): raise ValueError('Family split leakage')
    return rows

def samples():
    split=validate_split(); out=[]
    for dataset in ('.','datasets/expanded_v2'):
        root=ROOT/dataset; lock=load(root/'runs/pilot_v1/dataset.lock.json')
        for path,digest in lock['files'].items():
            if sha256(root/path)!=digest: raise ValueError('Dataset changed')
        selected={r['pair_id']:r for r in split if r['dataset_root']==dataset and r['split'] in ('train','development')}
        normalized={}
        manifest={r['pair_id']:r for r in read_jsonl(root/'data_manifest/pilot_manifest.jsonl')}
        for truth in read_jsonl(root/'labels_private/pilot_labels.jsonl'):
            p=truth['pair_id']
            if p not in selected: continue  # Never open frozen holdout structures for feature extraction.
            if p not in normalized:
                path=root/'structures/normalized'/f'{p}.json'
                if sha256(path)!=manifest[p]['normalized_sha256']: raise ValueError('Coordinates changed')
                normalized[p]=load(path)
            norm=normalized[p]; i,j=truth['residues']; seq=norm['sequence']; sequence=np.zeros(64)
            sequence[0:3]=[i/len(seq),j/len(seq),(j-i)/len(seq)]
            sequence[3+AA.index(seq[i-1])]=1; sequence[23+AA.index(seq[j-1])]=1
            for state in ('A','B'):
                distance=float(np.linalg.norm(np.array(norm['coordinates_'+state][str(i)])-norm['coordinates_'+state][str(j)]))
                if abs(distance-truth['distance_'+state+'_angstrom'])>1e-6: raise ValueError('Independent feature/label mismatch')
                geometry=np.zeros(64); geometry[0]=distance
                out.append({'sample_id':dataset+':'+truth['question_id']+':'+state,
                    'question_id':dataset+':'+truth['question_id'],'pair_id':dataset+':'+p,'state':state,
                    'family_component_id':selected[p]['family_component_id'],'split':selected[p]['split'],
                    'change':truth['change'],'target':int(truth['contact_'+state]),
                    'sequence_control':sequence.tolist(),'geometry_positive_control':geometry.tolist()})
    return out

def fit(x,y,weights,seed,hidden=0,steps=400,lr=.1):
    rng=np.random.default_rng(seed); n,d=x.shape
    if hidden:
        w1=rng.normal(0,1/np.sqrt(d),(d,hidden)); b1=np.zeros(hidden)
        w2=rng.normal(0,1/np.sqrt(hidden),hidden); b2=0.
    else: w2=np.zeros(d); b2=0.
    for _ in range(steps):
        h=np.tanh(x@w1+b1) if hidden else x
        logits=h@w2+b2; prob=1/(1+np.exp(-np.clip(logits,-40,40)))
        error=(prob-y)*weights; gw2=h.T@error+1e-4*w2; gb2=error.sum()
        if hidden:
            delta=error[:,None]*w2*(1-h*h); gw1=x.T@delta+1e-4*w1; gb1=delta.sum(0)
            w1-=lr*gw1; b1-=lr*gb1
        w2-=lr*gw2; b2-=lr*gb2
    return {'w1':w1,'b1':b1,'w2':w2,'b2':b2} if hidden else {'w2':w2,'b2':b2}

def predict(x,model):
    h=np.tanh(x@model['w1']+model['b1']) if 'w1' in model else x
    return (h@model['w2']+model['b2']>=0).astype(int)

def metrics(rows,predictions):
    families=defaultdict(list); paired=defaultdict(list); changed=defaultdict(list)
    for r,p in zip(rows,predictions):
        correct=bool(p==r['target']); f=r['family_component_id']; families[f].append(correct)
        paired[(f,r['question_id'])].append(correct)
        if r['change'] in ('gained','lost'): changed[(f,r['question_id'])].append(correct)
    def pair_macro(groups):
        by_family=defaultdict(list)
        for (family,q),bits in groups.items():
            if len(bits)!=2: raise ValueError('Incomplete A/B unit')
            by_family[family].append(all(bits))
        return float(np.mean([np.mean(v) for v in by_family.values()])) if by_family else None
    return {'single_macro_family':float(np.mean([np.mean(v) for v in families.values()])),
            'pair_macro_family':pair_macro(paired),'changed_pair_macro_family':pair_macro(changed),
            'family_components':len(families),'single_examples':len(rows),'paired_questions':len(paired)}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',default='experiments/probe_controls_dev_v1')
    args=parser.parse_args(); output=ROOT/args.output
    if output.exists(): raise SystemExit('Refusing to overwrite any probe run directory')
    start=time.perf_counter(); rows=samples(); train=[r for r in rows if r['split']=='train']; dev=[r for r in rows if r['split']=='development']
    y=np.array([r['target'] for r in train]); count=Counter(r['family_component_id'] for r in train)
    weights=np.array([1/count[r['family_component_id']]/len(count) for r in train]); results=[]; scored=[]
    for feature in ('sequence_control','geometry_positive_control'):
        x=np.array([r[feature] for r in train]); z=np.array([r[feature] for r in dev])
        mean=x.mean(0); scale=x.std(0); scale[scale<1e-8]=1; x=(x-mean)/scale; z=(z-mean)/scale
        for hidden in (0,32):
            for seed in (7,17,27):
                model=fit(x,y,weights,seed,hidden); pred=predict(z,model)
                tag=f'{feature}_'+('linear' if hidden==0 else 'MLP32')+f'_seed{seed}'
                results.append({'name':tag,'feature':feature,'hidden_units':hidden,'seed':seed,'steps':400,
                    'parameters':65 if hidden==0 else (64*32+32+32+1),'metrics':metrics(dev,pred)})
                output.mkdir(parents=True,exist_ok=True)
                np.savez(output/(tag+'.npz'),mean=mean,scale=scale,**model)
                scored.extend({'run':tag,'sample_id':r['sample_id'],'prediction':int(p),'target':r['target'],
                    'family_component_id':r['family_component_id']} for r,p in zip(dev,pred))
    write_jsonl(output/'scored.jsonl',scored)
    # Keep feature/target routing for reproducibility, explicitly private and development-only.
    write_jsonl(output/'samples_private.jsonl',rows)
    summary={'created_at_utc':stamp(),'status':'CPU harness controls completed; NOT ESM3/DPLM representation experiment or LLM adaptation',
        'source_split_lock_sha256':sha256(ROOT/'splits/family_holdout_v2/split.lock.json'),
        'train_pairs':len({r['pair_id'] for r in train}),'train_families':len(count),'train_single_examples':len(train),
        'development_pairs':len({r['pair_id'] for r in dev}),'development_families':len({r['family_component_id'] for r in dev}),
        'development_single_examples':len(dev),'test_candidate_examples_used':0,'feature_width':64,'seeds':[7,17,27],
        'optimizer':'full-batch family-balanced BCE gradient descent, lr 0.1, L2 1e-4, fixed 400 steps',
        'feature_definitions':{'sequence_control':'position fractions/gap and two residue one-hots, identical between A/B',
                              'geometry_positive_control':'direct Euclidean CA query distance from normalized coordinates; deliberately near-oracle geometry control'},
        'results':results,'elapsed_CPU_seconds':time.perf_counter()-start,'GPU_hours':0,
        'limits':'Operational homology/Pfam components, not certified evolutionary families. Development accuracy is not formal test accuracy. Controls verify pipeline; do not imply learned protein encoders preserve state.'}
    dump(output/'summary.json',summary)
    dump(output/'results.lock.json',{'files':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}})
    print({k:v for k,v in summary.items() if k!='results'})

if __name__=='__main__': main()
