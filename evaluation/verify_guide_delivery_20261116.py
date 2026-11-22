"""Verify the final research delivery without rerunning inference or geometry."""
from datetime import datetime
import re
from urllib.parse import unquote
from zipfile import ZipFile
from zoneinfo import ZoneInfo
from conformation_grounding.io import ROOT, load, dump, sha256


def main():
    out=ROOT/'review/guide_completion_20261116'
    docs=[ROOT/'docs/md_reaudit_20261114'/name for name in
          ['GUIDE_COMPLETION_RESULTS_20261116.md','STATUS_GUIDE_COMPLETION_20261116.md','REPRODUCE_GUIDE_COMPLETION_20261116.md']]
    broken=[];links=[]
    for doc in docs:
        text=doc.read_text(encoding='utf-8')
        assert '{{' not in text and 'TODO' not in text
        for href in re.findall(r'\]\(([^)]+)\)',text):
            if href.startswith(('http://','https://','#')):
                continue
            path=(doc.parent/unquote(href.split('#')[0])).resolve()
            links.append(dict(document=doc.relative_to(ROOT).as_posix(),target=href,exists=path.exists()))
            if not path.exists():broken.append((str(doc),href))
    assert not broken,broken
    receipt=load(out/'received_complete/transfer_receipt.json')
    native=load(ROOT/'review/native_completion_20261116/scored/summary.json')
    aperture=load(ROOT/'review/aperture_distance_20261116/scored/summary.json')
    corrected=load(ROOT/'review/aperture512_20261116/scored/summary.json')
    pocket=load(ROOT/'review/pocket_blind_remainder_20261116/positive_domain_summary.json')
    assert receipt['stage']=='complete' and native['complete'] and aperture['complete'] and corrected['complete']
    assert native['actual_generations']==154 and aperture['actual_generations']==corrected['actual_generations']==72
    assert sha256(receipt['saved_path'])==receipt['remote_sha256']==native['archive_sha256']==aperture['archive_sha256']==corrected['archive_sha256']
    assert corrected['input_token_hash_matches_parent']==72 and corrected['original_batches_preserved']
    assert pocket['family_blind_admissible_specs']==pocket['model_requests']==pocket['model_generations']==0
    preserved={}
    with ZipFile(receipt['saved_path']) as final_archive:
        for packet,stage,expected in [('native_completion_20261116','native_complete',154),
                                     ('aperture_distance_20261116','original_complete',72)]:
            previous=out/('received_'+stage)
            prior_receipt=load(previous/'transfer_receipt.json')
            assert sha256(previous/'guide_completion_snapshot.zip')==prior_receipt['remote_sha256']
            with ZipFile(previous/'guide_completion_snapshot.zip') as prior_archive:
                names=[n for n in prior_archive.namelist() if n.startswith(packet+'/results/') and '/responses/' in n and n.endswith('.json')]
                assert len(names)==expected
                assert all(prior_archive.read(n)==final_archive.read(n) for n in names)
            assert (previous/'score_snapshot/per_request.jsonl').read_bytes()==(ROOT/'review'/packet/'scored/per_request.jsonl').read_bytes()
            preserved[packet]=dict(raw_responses_byte_identical=expected,per_request_scores_byte_identical=True)
    inventory=dict(date=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        original_research_fully_complete=False,
        native_completion=dict(generations=154,questions=26,families=3,new_families=0,execution_scored=True,
                               strict_json_valid=sum(c['json_valid'] for c in native['conditions']),
                               complete_correct=sum(c['complete_answer_correct'] for c in native['conditions'])),
        aperture_distance=dict(generations=72,questions=8,families=6,natural_stable=6,natural_changed=2,
                               execution_scored=True,strict_pocket_labels=0,functional_gate_claim=False,output_cap=256,
                               limitation='Answer length feasibility omitted in original preflight; budget-limited cohort retained.'),
        aperture512_correction=dict(generations=72,new_questions=0,new_families=0,output_cap=512,
                                    execution_scored=True,all_inputs_match_original=True,original_batching_preserved=True),
        strict_pocket_blind=dict(screened_specifications=876,unique_unordered_pairs=846,
                                new_screened_specifications=482,geometry_positive_specs=6,
                                new_blind_admissible_families=0,model_questions=0,model_generations=0,QA_complete=False),
        prior_E6=dict(training_arms=4,seeds_per_arm=3,updates=768,evaluation_generations=2912,new_training_this_batch=False),
        allocated_CPU_hours=native['allocated_cpu_hours']+aperture['allocated_cpu_hours']+corrected['allocated_cpu_hours'],GPU_hours=0,
        unresolved=['New-family strict-pocket blinded QA.','Broader independent native multichain and functional natural gating coverage.',
                    'Same-question strong/Fold2Reason/native/agent and direct renumber/anonymization controls for the new eight aperture questions.',
                    'Demonstrated strict task success and new-family improvement; current failures retained.'],
        historical_output_preservation=preserved,local_links_checked=len(links),all_local_links_exist=True)
    dump(out/'completion_inventory.json',inventory)
    paths=set(docs+[ROOT/'README.md',ROOT/'results/README.md',ROOT/'docs/md_reaudit_20261114/source_guide_20261116.md',
                   ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'])
    for folder in ['experiments/native_completion_20261116','experiments/aperture_distance_20261116','experiments/aperture512_20261116','review/aperture512_20261116',
                   'experiments/pocket_blind_remainder_20261116','review/native_completion_20261116',
                   'review/aperture_distance_20261116/scored','review/pocket_blind_remainder_20261116',
                   'review/guide_completion_20261116','resources/pocket_blind_remainder_20261116']:
        paths.update(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.name!='delivery_manifest.json')
    for pattern in ['*native_completion*20261116.py','*aperture*20261116.py','*guide*completion*20261116.py','*guide*correction*20261116.py','*answer_budget*20261116.py',
                    '*guide*delivery*20261116.py','*pocket*remainder*20261116.py']:
        for folder in ['evaluation','cluster']:
            paths.update((ROOT/folder).glob(pattern))
    paths.update(ROOT/'evaluation'/name for name in ['score_remaining_qa_20261113.py','supplementary_metrics_20261113.py','crossfamily_pockets_20261110.py','guide_extended_metrics_20261116.py'])
    manifest=dict(created_at=inventory['date'],scope='This delivery and local dependencies; original model weights and shared structure caches remain separately archived.',
                  files={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(paths)},
                  external_weight_manifest_sha256='2bccb36f1bb6ad4f370b78cabfaa88f094e976db0eb3917f835208aade0533b1')
    dump(out/'delivery_manifest.json',manifest)
    print(dict(delivery_verified=True,files=len(paths),links=len(links),native_generations=154,aperture_generations=72,aperture512_generations=72,
               new_blind_pocket_questions=0,original_research_fully_complete=False))


if __name__=='__main__':
    main()
