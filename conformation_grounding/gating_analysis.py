"""Post-run diagnostics; separate distance/delta error and correctness from consistency."""
import argparse
from collections import defaultdict
from .io import ROOT, dump, load, read_jsonl, sha256, stamp
from .gating import direction
from .gating_evaluate import finite, score, macro, aggregate

def analyze(directory):
    config = load(directory/'run_config.json')
    lock_path = ROOT/config['request_set']; lock = load(lock_path)
    assert sha256(lock_path) == config['request_set_sha256']
    assert sha256(ROOT/lock['requests_path']) == lock['sha256']
    assert sha256(ROOT/lock['targets_path']) == lock['targets_sha256']
    targets = {r['request_id']:r for r in read_jsonl(ROOT/lock['targets_path'])}
    requests = {r['request_id']:r for r in read_jsonl(ROOT/lock['requests_path'])}
    responses = read_jsonl(directory/'responses.jsonl')
    predictions = {r['request_id']:r for r in responses}
    assert len(predictions) == len(responses) and not set(predictions)-set(config['selected_request_ids'])
    by_question = defaultdict(dict); errors = defaultdict(list); scored_rows=[]
    for rid in config['selected_request_ids']:
        t = targets[rid]; r = predictions.get(rid)
        if r: assert r['prompt_sha256'] == requests[rid]['prompt_sha256']
        result = score(t,r)
        scored_rows.append(result)
        p = r.get('prediction') if r and not r.get('error') else None
        by_question[t['question_id']][(t['variant'],t['state'])] = (t,result,p)
        fields = ['distance_angstrom'] if t['protocol']=='single' else ['distance_A_angstrom','distance_B_angstrom','delta_angstrom']
        for field in fields:
            valid = result['numeric_fields_valid']
            errors[(t['variant'],field)].append({'family_component_id':t['family_component_id'],
                'valid':valid,'correct':valid and abs(p[field]-t[field])<=.5,
                'absolute_error':abs(p[field]-t[field]) if valid else None})
    numeric = {}
    for (variant,field), values in errors.items():
        valid = [r for r in values if r['valid']]
        numeric[variant+'/'+field] = {'expected':len(values),'valid':len(valid),
            'accuracy_macro_family':macro(values,'correct'),
            'conditional_MAE_macro_family':macro(valid,'absolute_error')}
    pair_rows, transforms = defaultdict(list), defaultdict(list)
    for values in by_question.values():
        for (variant,state),(a,sa,pa) in values.items():
            if state != 'A' or (variant,'B') not in values: continue
            b,sb,pb = values[(variant,'B')]
            valid = sa['numeric_fields_valid'] and sb['numeric_fields_valid']
            true_delta = b['distance_angstrom']-a['distance_angstrom']
            delta = pb['distance_angstrom']-pa['distance_angstrom'] if valid else None
            pair_rows[variant].append({'family_component_id':a['family_component_id'],
                'valid':valid, 'delta_correct':valid and abs(delta-true_delta)<=.5,
                'direction_correct':valid and direction(delta)==direction(true_delta),
                'both_distances_and_delta_correct':sa['evidence_correct'] and sb['evidence_correct'] and valid and abs(delta-true_delta)<=.5,
                'delta_absolute_error':abs(delta-true_delta) if valid else None})
        for variant in ('se3','renumber'):
            for state in ('A','B'):
                if ('coordinates',state) not in values or (variant,state) not in values: continue
                a,sa,pa = values[('coordinates',state)]; b,sb,pb = values[(variant,state)]
                valid = sa['numeric_fields_valid'] and sb['numeric_fields_valid']
                transforms[variant].append({'family_component_id':a['family_component_id'],
                    'consistent':valid and abs(pa['distance_angstrom']-pb['distance_angstrom'])<=.5,
                    'both_evidence_correct':sa['evidence_correct'] and sb['evidence_correct']})
        if ('dual','AB') in values and ('swap','AB') in values:
            a,sa,pa = values[('dual','AB')]; b,sb,pb = values[('swap','AB')]
            valid = sa['numeric_fields_valid'] and sb['numeric_fields_valid']
            consistent = valid and abs(pa['distance_A_angstrom']-pb['distance_B_angstrom'])<=.5 and abs(pa['distance_B_angstrom']-pb['distance_A_angstrom'])<=.5 and abs(pa['delta_angstrom']+pb['delta_angstrom'])<=.5
            transforms['swap'].append({'family_component_id':a['family_component_id'],
                'consistent':consistent, 'both_evidence_correct':sa['evidence_correct'] and sb['evidence_correct']})
    pairs = {variant:{'questions':len(v),'paired_numeric_coverage':sum(r['valid'] for r in v)/len(v),
              **{k+'_macro_family':macro(v,k) for k in ('delta_correct','direction_correct','both_distances_and_delta_correct')},
              'conditional_delta_MAE_macro_family':macro([r for r in v if r['valid']],'delta_absolute_error')}
             for variant,v in pair_rows.items()}
    comparisons = {variant:{'matched_units':len(v), 'numeric_consistency_macro_family':macro(v,'consistent'),
                            'both_evidence_correct_macro_family':macro(v,'both_evidence_correct')}
                   for variant,v in transforms.items()}
    domain_sensitivity={}
    domain_path=ROOT/'review/domain_release_audit_v1/pair_audit.jsonl'
    if domain_path.exists():
        mapping={r['dataset_root']+':'+r['pair_id']:r['domain_component_id'] for r in read_jsonl(domain_path)}
        grouped=defaultdict(list)
        for row in scored_rows:
            grouped[row['variant']].append({**row,'family_component_id':mapping[row['pair_id']]})
        domain_sensitivity={v:aggregate(rows) for v,rows in grouped.items()}
    output = {'created_at_utc':stamp(), 'analysis_sha256':sha256(__file__), 'responses_sha256':sha256(directory/'responses.jsonl'),
              'fieldwise_errors':numeric,'paired_single_state_delta':pairs,'transformation_checks':comparisons,
              'posthoc_domain_component_sensitivity':domain_sensitivity,
              'diversity_warning':'The two strict literature gates share one original operational family. All four development pairs join one conservative structural-domain component. No independent-family generalization claim.',
              'scope':'posthoc descriptive development diagnostics; primary frozen metrics unchanged; no statistical significance claim'}
    dump(directory/'diagnostics_v1.json',output)
    return output

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);args=parser.parse_args()
    analyze(ROOT/'runs/gating_v1'/args.run)
