"""Final-only synthesis after complete, hash-verified model-output reception."""
import argparse,json
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import ROOT,load,dump,sha256
from evaluation.e6_final_tables_20261113 import main as e6_tables
from evaluation.control_consistency_20261113 import main as controls
from evaluation.response_format_audit_20261114 import main as formats
from evaluation.cluster_cost_audit_20261114 import main as costs

def main(snapshot):
    extended=snapshot/'extended';pocket=snapshot/'prefill_v2'
    e6=load(extended/'e6_scored/summary.json');pq=load(pocket/'scored/summary.json')
    assert e6['complete'] and e6['actual_optimizer_updates']==768 and e6['actual_generations']==2912
    assert pq['complete'] and pq['actual_responses']==18
    for task in ('remaining','atcase'):assert load(extended/(task+'_scored/summary.json'))['complete']
    final=e6_tables(extended/'e6_scored',extended/'e6_final')
    controls(extended/'e6_scored/per_request.jsonl',extended/'e6_scored/control_consistency')
    arms=['single_state','paired','paired_plus_invariance','paired_plus_evidence']
    ef=formats([extended/(a+'_results.zip') for a in arms],extended/'e6_scored/format_failure_audit.json',128)
    assert ef['answers']==2912
    pf=formats([pocket/('pocket_shard_'+str(i)+'_results.zip') for i in range(3)],pocket/'scored/format_failure_audit.json',256)
    assert pf['answers']==18
    for task,name in [('remaining','remaining_qa_results.zip'),('atcase','atcase_qa_results.zip')]:
        formats([extended/name],extended/(task+'_scored/format_failure_audit.json'),256)
    cost=costs(snapshot,snapshot/'cluster_cost_audit.json')
    discarded_count=0;repeated=[]
    discarded=pocket/'discarded_original_v2_shard0.zip'
    if discarded.exists():
        def responses(p):
            with ZipFile(p) as z:return {r['request_id']:r for n in z.namelist() if '/responses/' in n and n.endswith('.json') for r in [json.loads(z.read(n))]}
        old=responses(discarded);selected=responses(pocket/'pocket_shard_0_results.zip');discarded_count=len(old)
        assert old.keys()<=selected.keys()
        for rid,a in old.items():
            b=selected[rid];assert a['prompt_sha256']==b['prompt_sha256'] and a['input_ids_sha256']==b['input_ids_sha256']
            repeated.append(dict(request_id=rid,condition=a['condition'],old_job=a['job'],selected_job=b['job'],input_token_hash_identical=True,
                output_ids_identical=a['output_ids']==b['output_ids'],raw_response_identical=a['raw_response']==b['raw_response']))
        dump(pocket/'scored/discarded_repetition_audit.json',dict(excluded_answers=discarded_count,comparisons=repeated,
            selection='The entire new shard was chosen before reading old or new response contents, solely due to observed node performance. These are secondary reproducibility comparisons, not additional benchmark questions or a best-answer selection.'))
    result=dict(model_outputs_complete=True,qualified_native_multichain_llm_complete=False,
        e6_generations=2912,e6_updates=768,supplementary_generations=664,atcase_generations=80,pocket_generations=18,
        total_generations_in_these_frozen_evaluations=3674,
        discarded_operational_repeat_answers=discarded_count,observed_qa_answer_files_including_discarded_attempt=3674+discarded_count,
        e6_paired_results=[r for r in final['tables'] if r['condition']=='paired' and r['metric'] in ('change_correct','complete_answer_correct')],
        pocket_conditions=pq['conditions'],cost=cost,
        snapshot_receipt_sha256=sha256(snapshot/'transfer_receipt.json'),script_sha256=sha256(__file__),
        scope='Complete listed model evaluations; not completion of the native multichain LLM gap, broad family coverage, or all eight-week publication goals. Format failures retained. No selected best seed or repaired response.')
    dump(snapshot/'final_synthesis.json',result)
    print({k:result[k] for k in ('model_outputs_complete','e6_generations','e6_updates','pocket_generations','qualified_native_multichain_llm_complete')})
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('snapshot',type=Path);a=p.parse_args();main(a.snapshot)
