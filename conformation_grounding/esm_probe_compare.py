"""Compare real encoder and controls on identical development units, retaining unsupporteds."""
from collections import defaultdict
from .io import ROOT,load,read_jsonl,dump,sha256,stamp
from .probe_controls import metrics
from .paired_analysis import bootstrap_difference

def verify(directory):
    for name,digest in load(directory/'results.lock.json')['files'].items():
        if sha256(directory/name)!=digest: raise ValueError('Experiment changed: '+name)

def family_pairs(rows,predictions,only_changed=False):
    units=defaultdict(list)
    for row,p in zip(rows,predictions):
        if only_changed and row['change'] not in ('gained','lost'): continue
        units[(row['family_component_id'],row['question_id'])].append(p==row['target'])
    groups=defaultdict(list)
    for (family,q),bits in units.items():
        if len(bits)!=2: raise ValueError('Unmatched pair')
        groups[family].append(int(all(bits)))
    return {f:sum(v)/len(v) for f,v in groups.items()}

def main():
    encoder=ROOT/'experiments/esm3_encoder_probes_dev_v1'; controls=ROOT/'experiments/probe_controls_esm_runtime_v1'
    output=ROOT/'experiments/esm3_encoder_comparison_dev_v1.json'
    if output.exists(): raise SystemExit('Comparison is frozen')
    for directory in (encoder,controls): verify(directory)
    features=read_jsonl(encoder/'features_private.jsonl'); supported={r['sample_id'] for r in features if r['split']=='development'}
    rows=[r for r in read_jsonl(controls/'samples_private.jsonl') if r['split']=='development']
    common=[r for r in rows if r['sample_id'] in supported]; results={}; comparisons=[]
    for directory in (encoder,controls):
        by_run=defaultdict(dict)
        for r in read_jsonl(directory/'scored.jsonl'): by_run[r['run']][r['sample_id']]=r['prediction']
        for run,lookup in by_run.items():
            if not supported<=set(lookup): raise ValueError('Missing supported scored units')
            full=[lookup.get(r['sample_id'],-1) for r in rows]; matched=[lookup[r['sample_id']] for r in common]
            results[run]={'full_development_denominator':metrics(rows,full),'common_support':metrics(common,matched),
                          'unsupported_examples_in_full_denominator_as_not_correct':sum(r['sample_id'] not in lookup for r in rows)}
            if directory==encoder:
                for feature in ('sequence_control','geometry_positive_control'):
                    h='linear' if run.startswith('h0_') else 'MLP32'; seed=run.split('seed')[-1]
                    control_name=f'{feature}_{h}_seed{seed}'
                    lookup_control={r['sample_id']:r['prediction'] for r in read_jsonl(controls/'scored.jsonl') if r['run']==control_name}
                    cp=[lookup_control[r['sample_id']] for r in common]
                    for changed in (False,True):
                        a=family_pairs(common,matched,changed); b=family_pairs(common,cp,changed); families=sorted(a)
                        if set(a)!=set(b): raise ValueError('Family denominator mismatch')
                        comparisons.append({'encoder_run':run,'control_run':control_name,
                            'metric':'changed_pair' if changed else 'pair','cohort':'common support development',
                            **bootstrap_difference([a[f] for f in families],[b[f] for f in families],replicates=2000)})
    dump(output,{'created_at_utc':stamp(),'status':'exploratory development comparison, NOT formal test or full ESM3 evaluation',
        'source_encoder_lock_sha256':sha256(encoder/'results.lock.json'),'source_control_lock_sha256':sha256(controls/'results.lock.json'),
        'train_facts_matched':load(encoder/'summary.json')['train_single_examples']==load(controls/'summary.json')['train_single_examples'],
        'same_numpy_version':load(encoder/'summary.json')['numpy']=='1.26.4',
        'full_development_questions':len(rows)//2,'common_supported_questions':len(common)//2,
        'statistical_unit':'49 operational homology/Pfam family components, human/domain certification pending',
        'results':results,'paired_family_bootstrap_comparisons':comparisons,
        'limits':'Direct-distance features are a near-oracle positive control, not a competing pretrained protein model. Three zero-initialized convex linear fits are identical; MLP seeds vary. Feature projection is fixed and may discard information.'})
    print('Common support questions',len(common)//2,'of',len(rows)//2)

if __name__=='__main__': main()
