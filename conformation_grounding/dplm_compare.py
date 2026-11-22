"""Matched probe comparison; separates tokenizer components from multimodal models."""
from collections import defaultdict
from .io import ROOT,load,read_jsonl,dump,sha256,stamp
from .esm_probe_compare import verify,family_pairs
from .probe_controls import metrics
from .paired_analysis import bootstrap_difference

def main():
    output=ROOT/'experiments/dplm2_matched_comparison_dev_v1.json'
    if output.exists(): raise SystemExit('Comparison output is frozen')
    directories={'DPLM2':ROOT/'experiments/dplm2_native_probes_dev_v1',
        'ESM3_token_encoder':ROOT/'experiments/esm3_encoder_probes_dev_v1',
        'controls':ROOT/'experiments/probe_controls_esm_runtime_v1'}
    for directory in directories.values(): verify(directory)
    sets={}
    for label,directory in directories.items():
        path=directory/('samples_private.jsonl' if label=='controls' else 'features_private.jsonl')
        sets[label]=read_jsonl(path)
    supported=set.intersection(*[{r['sample_id'] for r in rows if r['split']=='development'} for rows in sets.values()])
    train_sets=[{r['sample_id'] for r in rows if r['split']=='train'} for rows in sets.values()]
    if not all(s==train_sets[0] for s in train_sets): raise ValueError('Training units differ; must refit on a matched training cohort before comparing')
    full=[r for r in sets['controls'] if r['split']=='development']; common=[r for r in full if r['sample_id'] in supported]
    truth_lookup={r['sample_id']:(r['target'],r['family_component_id']) for r in sets['controls']}
    for rows in sets.values():
        if any(truth_lookup.get(r['sample_id'])!=(r['target'],r['family_component_id']) for r in rows): raise ValueError('Truth/family routing differs')
    lookup={}; result={}
    for label,directory in directories.items():
        groups=defaultdict(dict)
        for row in read_jsonl(directory/'scored.jsonl'): groups[row['run']][row['sample_id']]=row['prediction']
        for name,predictions in groups.items():
            identity=label+'/'+name; lookup[identity]=[predictions[r['sample_id']] for r in common]
            result[identity]={'common_support':metrics(common,lookup[identity]),
                'full_development_denominator':metrics(full,[predictions.get(r['sample_id'],-1) for r in full]),
                'unsupported_examples_in_full_denominator_as_not_correct':sum(r['sample_id'] not in predictions for r in full)}
    comparisons=[]
    for hidden in (0,32):
        for seed in (7,17,27):
            left=f'DPLM2/DPLM2_multimodal_h{hidden}_seed{seed}'
            sequence=f'DPLM2/DPLM2_sequence_h{hidden}_seed{seed}'
            token=f'DPLM2/DPLM2_native_tokenizer_h{hidden}_seed{seed}'
            esm=f'ESM3_token_encoder/h{hidden}_seed{seed}'
            for a,b,scope in ((left,sequence,'same DPLM2 model, supplied structure versus masked structure'),
                              (token,esm,'native TOKENIZER components only; 13D LFQ vs128D quantized codebook; NOT full model ranking')):
                for changed in (False,True):
                    aa=family_pairs(common,lookup[a],changed); bb=family_pairs(common,lookup[b],changed); families=sorted(aa)
                    if set(aa)!=set(bb): raise ValueError('Family coverage differs')
                    comparisons.append({'left':a,'right':b,'scope':scope,'metric':'changed_pair' if changed else 'pair',
                        **bootstrap_difference([aa[f] for f in families],[bb[f] for f in families],replicates=2000)})
    dump(output,{'created_at_utc':stamp(),'status':'matched exploratory development probe comparison; not final test',
        'common_development_questions':len(common)//2,'full_development_questions':len(full)//2,'matched_train_examples':len(train_sets[0]),
        'source_locks':{label:sha256(directory/'results.lock.json') for label,directory in directories.items()},
        'results':result,'paired_family_bootstrap_comparisons':comparisons,
        'limits':'Operational family components not human/domain-certified. DPLM2 multimodal hidden states and ESM3 tokenizer features are different stages and not a like-for-like full model leaderboard. Heads fixed at64 dimensions, linear/MLP32,400steps,3seeds; zero-initialized linear repeats identical.'})
    print('Matched training examples',len(train_sets[0]),'development questions',len(common)//2)

if __name__=='__main__': main()
