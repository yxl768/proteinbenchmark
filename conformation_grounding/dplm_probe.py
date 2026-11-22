"""Native DPLM2 clean-token representation probes and sequence ablation, development only."""
from __future__ import annotations
import argparse
import importlib.metadata
import time
from collections import Counter,defaultdict
import numpy as np
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp
from .esm_encoder_probe import prepare_rows,backbone
from .dplm_backend import load_model,forward_hidden,sequence_ids
from .dplm_tokenizer import NativeDPLMTokenizer
from .probe_controls import fit,predict,metrics

def native_ids(sequence,tokens):
    import torch
    vocab={s:i for i,s in enumerate((ROOT/'resources/dplm2_150m/vocab.txt').read_text(encoding='utf-8').splitlines())}
    if len(tokens)!=len(sequence): raise ValueError('No residue collapse allowed')
    if any(not 0<=int(t)<8192 for t in tokens): raise ValueError('Native structure vocabulary out of range')
    struct=[vocab['<cls_struct>']]+[vocab[f'{int(t):04d}'] for t in tokens]+[vocab['<eos_struct>']]
    aa=[vocab['<cls_aa>']]+[vocab[s] for s in sequence]+[vocab['<eos_aa>']]
    return torch.tensor([struct+aa])

def readout(hidden,length):
    # Same frozen local readout for sequence and multimodal conditions.
    if hidden.shape[1]!=2*(length+2): raise ValueError('Full sequence/structure track lengths changed')
    return ((hidden[0,1:length+1]+hidden[0,length+3:2*length+3])/2).numpy().copy()

def project_endpoints(v,w,projection):
    return np.concatenate((v,w,np.abs(v-w)))@projection

def main():
    import torch
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
    output=ROOT/('experiments/dplm2_native_representation_smoke_v1' if args.smoke else 'experiments/dplm2_native_probes_dev_v1')
    if output.exists(): raise SystemExit('Refusing to overwrite an existing DPLM run')
    selected,manifests,truths=prepare_rows()
    if args.smoke:
        selected={k:v for k,v in selected.items() if k==('.','pair_0030')}; truths=[(d,t) for d,t in truths if (d,t['pair_id']) in selected]
    start=time.perf_counter(); torch.set_num_threads(4); torch.manual_seed(20261008)
    # Native tokenizer selects fair-esm namespace in this independent process, not ESM3.
    tokenizer=NativeDPLMTokenizer(); model,model_metadata=load_model(); output.mkdir(parents=True)
    rng=np.random.default_rng(20261008); hidden_projection=rng.normal(0,1/8,(640*3,64)).astype(np.float32)
    token_projection=np.random.default_rng(20261008).normal(0,1/8,(13*3,64)).astype(np.float32)
    feature_rows=[]; audit=[]; full_forward_validation=None
    dump(output/'protocol.json',{'created_at_utc':stamp(),'source_split_lock_sha256':sha256(ROOT/'splits/family_holdout_v2/split.lock.json'),
        'source_code_sha256':sha256(__file__),'model':model_metadata,'tokenizer':tokenizer.metadata,
        'selection':'all existing training/development pairs length <=1024; full sequence with missing backbone mask retained; only queries valid in both states supported; no model-score filtering',
        'representation':'clean native sequence+structure-token forward, no generation/denoising iterations; mean structure and amino-acid last-hidden readout at each query residue',
        'sequence_ablation':'same sequence, full masked structure track; features reused exactly across A/B',
        'missing_backbone':'native tokenizer receives NaN backbone and zero confidence at missing/ambiguous/partial-occupancy positions; its native zero LFQ index retained. Query endpoints with unavailable backbone excluded, no renumbering.',
        'probe_protocol':'concat two endpoints plus abs difference, fixed Gaussian projection to64 seed20261008, train-only normalization, family-weighted BCE, linear/MLP32, 400steps, lr0.1,L2 1e-4, seeds7/17/27',
        'GPU_hours':0,'test_candidate_samples_used':0,'runtime_packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}})
    for key,split in selected.items():
        entry=manifests[key]; local=[t for d,t in truths if (d,t['pair_id'])==key]
        if entry['sequence_length']>1024:
            audit.append({'dataset':key[0],'pair_id':key[1],'status':'unsupported_length_above1024_no_truncation','total_questions':len(local)}); continue
        arrays={}; tokens={}; masks={}; hidden={}; token_features={}; error=None
        try:
            norm=ROOT/key[0]/'structures/normalized'/f"{key[1]}.json"
            if sha256(norm)!=entry['normalized_sha256']: raise ValueError('Normalized input changed')
            sequence=load(norm)['sequence']
            for state in ('A','B'):
                path=ROOT/key[0]/entry['raw_'+state]
                if sha256(path)!=entry['raw_sha256_'+state]: raise ValueError('Raw structure changed')
                arrays[state]=backbone(path,entry['metadata_'+state]['label_chain'],entry['sequence_length'])
                tokens[state],masks[state]=tokenizer(arrays[state])
                with torch.inference_mode():
                    token_features[state]=tokenizer.quantizer.get_codebook_entry(tokens[state][None])[0].numpy().copy()
                    ids=native_ids(sequence,tokens[state]); h=forward_hidden(model,ids)
                    hidden[state]=readout(h,len(sequence))
                    if full_forward_validation is None:
                        emb=model.esm.embeddings(ids,attention_mask=ids.ne(model.pad_id))
                        bias=model.esm.get_extended_attention_mask(ids.ne(model.pad_id),ids.shape).repeat(1,model.config.num_attention_heads,ids.shape[1],1)
                        native=model(input_ids=ids,inputs_embeds=emb,attention_mask=bias,type_ids=ids.lt(33).long())['last_hidden_state']
                        difference=float((native-h).abs().max())
                        if difference>1e-6: raise ValueError('Representation forward differs from native full forward')
                        full_forward_validation={'dataset':key[0],'pair_id':key[1],'state':state,'max_abs_error':difference}
                        del native
                    if not np.isfinite(hidden[state]).all(): raise ValueError('Nonfinite DPLM features')
                    del h
            with torch.inference_mode():
                seq=readout(forward_hidden(model,sequence_ids(sequence)),len(sequence))
            common=masks['A'].numpy()&masks['B'].numpy()
            eligible=[t for t in local if all(common[p-1] for p in t['residues'])]
            changed=[t for t in eligible if t['change'] in ('gained','lost')]
            collision=sum(all(int(tokens['A'][p-1])==int(tokens['B'][p-1]) for p in t['residues']) for t in changed)
            for truth in eligible:
                i,j=[p-1 for p in truth['residues']]; qid=key[0]+':'+truth['question_id']
                for state in ('A','B'):
                    feature_rows.append({'sample_id':qid+':'+state,'question_id':qid,'pair_id':key[0]+':'+key[1],
                        'split':split['split'],'family_component_id':split['family_component_id'],'state':state,
                        'target':int(truth['contact_'+state]),'change':truth['change'],
                        'DPLM2_multimodal':project_endpoints(hidden[state][i],hidden[state][j],hidden_projection).tolist(),
                        'DPLM2_sequence':project_endpoints(seq[i],seq[j],hidden_projection).tolist(),
                        'DPLM2_native_tokenizer':project_endpoints(token_features[state][i],token_features[state][j],token_projection).tolist()})
            record={'dataset':key[0],'pair_id':key[1],'status':'completed','eligible_questions':len(eligible),'total_questions':len(local),
                'changed_questions':len(changed),'changed_same_both_endpoint_tokens':collision}
        except Exception as exc:
            error={'type':type(exc).__name__,'message':str(exc)}
            record={'dataset':key[0],'pair_id':key[1],'status':'technical_failure','error':error,'total_questions':len(local)}
        audit.append(record); write_jsonl(output/'features_private.jsonl',feature_rows); write_jsonl(output/'pair_audit.jsonl',audit)
        print(key,record['status'],record.get('eligible_questions',0),'seconds',round(time.perf_counter()-start,1),flush=True)
    train=[r for r in feature_rows if r['split']=='train']; dev=[r for r in feature_rows if r['split']=='development']; results=[]; scores=[]
    if train:
        count=Counter(r['family_component_id'] for r in train); y=np.array([r['target'] for r in train])
        weights=np.array([1/count[r['family_component_id']]/len(count) for r in train])
        for track in ('DPLM2_multimodal','DPLM2_sequence','DPLM2_native_tokenizer'):
            x=np.array([r[track] for r in train]); z=np.array([r[track] for r in dev]); mean=x.mean(0); std=x.std(0); std[std<1e-8]=1
            x=(x-mean)/std; z=(z-mean)/std
            for hidden in (0,32):
                for seed in (7,17,27):
                    head=fit(x,y,weights,seed,hidden); pred=predict(z,head); name=f'{track}_h{hidden}_seed{seed}'
                    results.append({'run':name,'track':track,'hidden_units':hidden,'seed':seed,'steps':400,'metrics':metrics(dev,pred)})
                    np.savez(output/(name+'.npz'),mean=mean,scale=std,**head)
                    scores.extend({'run':name,'sample_id':r['sample_id'],'prediction':int(p),'target':r['target'],'family_component_id':r['family_component_id']} for r,p in zip(dev,pred))
        write_jsonl(output/'scored.jsonl',scores)
    np.save(output/'hidden_projection.npy',hidden_projection); np.save(output/'token_projection.npy',token_projection)
    dump(output/'summary.json',{'created_at_utc':stamp(),'status':'real frozen native DPLM2 representation experiment completed',
        'pairs_attempted':len(selected),'pair_status_counts':dict(Counter(r['status'] for r in audit)),
        'questions_total':len(truths),'questions_supported':len(feature_rows)//2,'train_single_examples':len(train),'development_single_examples':len(dev),
        'train_pairs':len({r['pair_id'] for r in train}),'development_pairs':len({r['pair_id'] for r in dev}),
        'results':results,'native_full_forward_validation':full_forward_validation,'CPU_seconds':time.perf_counter()-start,
        'GPU_hours':0,'test_candidate_samples_used':0,'torch':torch.__version__,'transformers':importlib.metadata.version('transformers'),
        'limits':'Supported-subset development metrics, not final test. Encoder-only native-tokenizer features are distinct from DPLM2 full multimodal hidden states and ESM3 token encoder. Fixed projection may lose information. Three linear fits identical due to zero initialization. Masked S input never provides conformation.'})
    dump(output/'results.lock.json',{'files':{p.name:sha256(p) for p in output.iterdir() if p.is_file()}})
    print('DPLM supported',len(feature_rows)//2,'/',len(truths),flush=True)

if __name__=='__main__': main()
