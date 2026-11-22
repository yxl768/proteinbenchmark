"""Real ESM3 structure-token encoder diagnostics and small probes, CPU/dev only.

Query-local forward is algebraically the official local encoder with only
unqueried center batches omitted. Validate against official full forward first.
No ESM3 multimodal transformer or structure decoder is used in this track.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import time
from collections import Counter,defaultdict
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from .geometry import column
from .io import ROOT,dump,load,read_jsonl,sha256,stamp,write_jsonl
from .probe_controls import validate_split,fit,predict,metrics

def backbone(path,label,length):
    doc=MMCIF2Dict(str(path)); n=len(column(doc,'_atom_site.id')); fields=[column(doc,k,n) for k in (
        '_atom_site.label_asym_id','_atom_site.label_seq_id','_atom_site.label_atom_id',
        '_atom_site.label_alt_id','_atom_site.pdbx_PDB_model_num','_atom_site.occupancy',
        '_atom_site.Cartn_x','_atom_site.Cartn_y','_atom_site.Cartn_z')]
    array=np.full((length,3,3),np.nan,dtype=np.float32); seen=set(); bad=set()
    for chain,pos,atom,alt,model,occ,x,y,z in zip(*fields):
        if chain!=label or not pos.isdigit() or atom not in ('N','CA','C') or model!='1': continue
        p=int(pos)-1; k=('N','CA','C').index(atom)
        if not 0<=p<length: raise ValueError('Backbone residue out of full sequence')
        if alt not in ('.','?') or float(occ)!=1 or (p,k) in seen: bad.add(p)
        seen.add((p,k)); array[p,k]=[float(x),float(y),float(z)]
    for p in bad: array[p]=np.nan
    return array

def query_encode(model,coords,queries):
    """Pinned esm 3.1.6 encode_local_structure math; no motion/label-based selection."""
    import torch
    from esm.utils.structure.affine3d import Affine3D,build_affine3d_from_coordinates
    affine,valid=build_affine3d_from_coordinates(coords=coords)
    attention=torch.ones_like(valid,dtype=torch.bool); sequence=torch.zeros_like(valid,dtype=torch.int64)
    edges,_=model.find_knn_edges(coords,~attention,coord_mask=valid,sequence_id=sequence,knn=model.knn)
    edges=edges[:,queries,:]; q=len(queries); k=edges.shape[-1]
    if not torch.equal(edges[0,:,0],torch.tensor(queries)): raise ValueError('KNN first-node tie; full-forward fallback required')
    local_affine=Affine3D.from_tensor(affine.tensor[:,edges[0]].reshape(q,k,-1))
    local_mask=valid[:,edges[0]].reshape(q,k); local_ids=torch.zeros((q,k),dtype=torch.int64)
    indexes=edges.reshape(q,k); z=model.relative_positional_embedding(indexes[:,0],indexes)
    result=model.transformer.forward(x=z,sequence_id=local_ids,affine=local_affine,affine_mask=local_mask,chain_id=local_ids)
    z=result[0][:,0,:].reshape(1,q,-1); z=z.masked_fill(~valid[:,queries,None],0)
    projected=model.pre_vq_proj(z); quantized,tokens,_=model.codebook(projected)
    return quantized[0],tokens[0]

def prepare_rows():
    split=validate_split(); selected={}; truths=[]; manifests={}
    for dataset in ('.','datasets/expanded_v2'):
        root=ROOT/dataset
        for path,digest in load(root/'runs/pilot_v1/dataset.lock.json')['files'].items():
            if sha256(root/path)!=digest: raise ValueError('Dataset checksum changed')
        selected.update({(dataset,r['pair_id']):r for r in split if r['dataset_root']==dataset and r['split'] in ('train','development')})
        manifests.update({(dataset,r['pair_id']):r for r in read_jsonl(root/'data_manifest/pilot_manifest.jsonl')})
        truths.extend((dataset,r) for r in read_jsonl(root/'labels_private/pilot_labels.jsonl') if (dataset,r['pair_id']) in selected)
    return selected,manifests,truths

def main():
    import torch
    from esm.models.vqvae import StructureTokenEncoder
    import esm.models.vqvae as vqvae
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
    output=ROOT/('experiments/esm3_encoder_smoke_v1' if args.smoke else 'experiments/esm3_encoder_probes_dev_v1')
    if output.exists(): raise SystemExit('Refusing to overwrite an encoder experiment')
    selected,manifests,truths=prepare_rows()
    if args.smoke:
        selected={k:v for k,v in selected.items() if k==('.','pair_0030')}; truths=[(d,t) for d,t in truths if (d,t['pair_id']) in selected]
    torch.set_num_threads(4); torch.manual_seed(20261008); start=time.perf_counter()
    stage=load(ROOT/'resources/esm3_encoder/staging.json'); weights=ROOT/stage['path']
    if sha256(weights)!=stage['sha256']: raise ValueError('Encoder checkpoint changed')
    model=StructureTokenEncoder(d_model=1024,n_heads=1,v_heads=128,n_layers=2,d_out=128,n_codes=4096).eval()
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
    for p in model.parameters(): p.requires_grad_(False)
    projection=np.random.default_rng(20261008).normal(0,1/8,(384,64)).astype(np.float32)
    features=[]; audit=[]; validation=None
    for (dataset,pair),split in selected.items():
        entry=manifests[(dataset,pair)]; local=[t for d,t in truths if d==dataset and t['pair_id']==pair]
        arrays={}
        for s in ('A','B'):
            path=ROOT/dataset/entry['raw_'+s]
            if sha256(path)!=entry['raw_sha256_'+s]: raise ValueError('Raw structure changed')
            arrays[s]=backbone(path,entry['metadata_'+s]['label_chain'],entry['sequence_length'])
        common=np.isfinite(arrays['A']).all((1,2))&np.isfinite(arrays['B']).all((1,2))
        eligible=[t for t in local if all(common[p-1] for p in t['residues'])]
        queries=sorted({p-1 for t in eligible for p in t['residues']}); values={}; tokens={}
        if not queries:
            audit.append({'dataset':dataset,'pair_id':pair,'eligible_questions':0,'all_questions':len(local)}); continue
        for s in ('A','B'):
            coords=torch.from_numpy(arrays[s][None])
            with torch.inference_mode():
                z,token=query_encode(model,coords,queries)
                if validation is None:
                    full_z,full_token=model.encode(coords)
                    error=float((full_z[0,queries]-z).abs().max())
                    same=bool(torch.equal(full_token[0,queries],token))
                    if error>1e-5 or not same: raise ValueError('Query-local optimization differs from official full forward')
                    validation={'dataset':dataset,'pair_id':pair,'state':s,'query_centers':len(queries),'full_length':entry['sequence_length'],
                                'quantized_embedding_max_abs_error':error,'tokens_identical':same}
                values[s]={p:z[n].numpy() for n,p in enumerate(queries)}; tokens[s]={p:int(token[n]) for n,p in enumerate(queries)}
        collision=0; changed=0
        for truth in eligible:
            i,j=[p-1 for p in truth['residues']]
            if truth['change'] in ('gained','lost'):
                changed+=1; collision+=int(tokens['A'][i]==tokens['B'][i] and tokens['A'][j]==tokens['B'][j])
            qid=dataset+':'+truth['question_id']
            for s in ('A','B'):
                v,w=values[s][i],values[s][j]; feature=np.concatenate((v,w,np.abs(v-w)))@projection
                features.append({'sample_id':qid+':'+s,'question_id':qid,'pair_id':dataset+':'+pair,'state':s,
                    'split':split['split'],'family_component_id':split['family_component_id'],'change':truth['change'],
                    'features':feature.tolist(),'target':int(truth['contact_'+s]),'query_tokens':[tokens[s][i],tokens[s][j]]})
        audit.append({'dataset':dataset,'pair_id':pair,'eligible_questions':len(eligible),'all_questions':len(local),
            'changed_questions':changed,'changed_same_both_endpoint_tokens':collision,
            'query_residue_token_change_fraction':sum(tokens['A'][p]!=tokens['B'][p] for p in queries)/len(queries),
            'interpretation':'Endpoint token collision alone is NOT whole-protein token collision or proof of full ESM3 failure'})
        print(dataset,pair,len(eligible),'elapsed',round(time.perf_counter()-start,1),flush=True)
    output.mkdir(parents=True); write_jsonl(output/'features_private.jsonl',features); write_jsonl(output/'token_audit.jsonl',audit)
    np.save(output/'frozen_projection.npy',projection); results=[]; scored=[]
    train=[r for r in features if r['split']=='train']; dev=[r for r in features if r['split']=='development']
    if train:
        x=np.array([r['features'] for r in train]); z=np.array([r['features'] for r in dev]); y=np.array([r['target'] for r in train])
        mean=x.mean(0); scale=x.std(0); scale[scale<1e-8]=1; x=(x-mean)/scale; z=(z-mean)/scale
        count=Counter(r['family_component_id'] for r in train); weights_array=np.array([1/count[r['family_component_id']]/len(count) for r in train])
        for hidden in (0,32):
            for seed in (7,17,27):
                head=fit(x,y,weights_array,seed,hidden); pred=predict(z,head); tag=f'h{hidden}_seed{seed}'
                results.append({'run':tag,'seed':seed,'hidden_units':hidden,'steps':400,'metrics':metrics(dev,pred)})
                np.savez(output/(tag+'.npz'),mean=mean,scale=scale,**head)
                scored.extend({'run':tag,'sample_id':r['sample_id'],'prediction':int(p),'target':r['target'],
                    'family_component_id':r['family_component_id']} for r,p in zip(dev,pred))
        write_jsonl(output/'scored.jsonl',scored)
    dump(output/'summary.json',{'created_at_utc':stamp(),'status':'real frozen ESM3 structure-token encoder CPU experiment completed',
        'component_scope':'StructureTokenEncoder v0 quantized local codebook features ONLY; NOT full ESM3 multimodal transformer; decoder/reconstruction NOT_RUN',
        'checkpoint_sha256':stage['sha256'],'hf_revision':stage['revision'],'source_split_lock_sha256':sha256(ROOT/'splits/family_holdout_v2/split.lock.json'),
        'esm_distribution_version':importlib.metadata.version('esm'),'esm_vqvae_source_sha256':sha256(vqvae.__file__),
        'torch':torch.__version__,'numpy':np.__version__,'dtype':'float32','device':'cpu','threads':4,
        'runtime_packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
        'runtime_scope':'isolated .encoder_venv, minimal imports for structure encoder; NOT full esm application dependency closure',
        'forward_validation_against_official':validation,'pairs_attempted':len(selected),'eligible_questions':len(features)//2,
        'total_questions':len(truths),'coverage_fraction':len(features)/2/len(truths),'train_single_examples':len(train),
        'development_single_examples':len(dev),'test_candidate_examples_used':0,'GPU_hours':0,'elapsed_CPU_seconds':time.perf_counter()-start,
        'feature_protocol':'concat two endpoint quantized 128-vectors plus absolute difference; frozen Gaussian projection to 64, seed 20261008; train-only normalization; same linear/MLP32 400-step family-weighted BCE controls',
        'probe_results':results,'supported_subset_metrics_only':True,
        'limitations':'Missing/alternate/partial-occupancy backbone queried endpoints excluded, never renumbered. Unsupported samples/technical failures are separately reported, not claimed correct. Operational families still require release review. No claim about full ESM3 or DPLM2 from this component track.'})
    dump(output/'results.lock.json',{'files':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}})

if __name__=='__main__': main()
