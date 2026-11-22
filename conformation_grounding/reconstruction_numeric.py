"""Retain numeric errors even when all reconstructed binary contact labels are correct."""
from collections import Counter,defaultdict
import numpy as np
from .io import ROOT,load,read_jsonl,dump,sha256,stamp

def main():
    source=ROOT/'experiments/esm3_reconstruction_dev_v1'; output=ROOT/'experiments/esm3_reconstruction_numeric_dev_v1.json'
    if output.exists(): raise SystemExit('Numeric diagnostic frozen')
    for name,digest in load(source/'results.lock.json')['files'].items():
        if sha256(source/name)!=digest: raise ValueError('Source changed')
    rows=read_jsonl(source/'scored.jsonl'); valid=[r for r in rows if r['error'] is None]; families=defaultdict(list)
    errors=[]; by_question=[]
    for r in valid:
        e=[abs(r['reconstructed_distances'][s]-r['reference_distances'][s]) for s in ('A','B')]
        errors.extend(e); families[r['family_component_id']].append((e,r['delta_error']))
        by_question.append({'question_id':r['question_id'],'distance_errors_A_B':e,'delta_error':r['delta_error'],'change':r['change']})
    tolerance_results=[]
    for tolerance in (.25,.5,1.):
        per_family=[]; per_family_delta=[]
        for f,samples in families.items():
            per_family.append(float(np.mean([max(e)<=tolerance for e,d in samples])))
            per_family_delta.append(float(np.mean([max(e)<=tolerance and d<=tolerance for e,d in samples])))
        tolerance_results.append({'tolerance_angstrom':tolerance,'both_state_distances_correct_macro_family':float(np.mean(per_family)),
                                  'both_state_distances_and_delta_correct_macro_family':float(np.mean(per_family_delta))})
    dump(output,{'created_at_utc':stamp(),'source_result_lock_sha256':sha256(source/'results.lock.json'),
        'total_paired_questions':len(rows),'numeric_valid_paired_questions':len(valid),'family_components':len(families),
        'label_counts':dict(Counter(r['change'] for r in rows)),
        'state_distance_error_quantiles_angstrom':dict(zip(['median','p90','p95','max'],np.quantile(errors,[.5,.9,.95,1]).tolist())),
        'tolerances':tolerance_results,'all_question_errors':by_question,
        'limits':'Supplement to the same four-pair development codec experiment. Correct binary labels are not exact distance recovery. Not LLM JSON evidence scoring or full-data performance.'})
    print(tolerance_results)

if __name__=='__main__': main()
