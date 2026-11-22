"""Verified fixed-denominator scoring; no output repair or cross-task pooling."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation.score_remaining_qa_20261113 import score_row
from evaluation.supplementary_metrics_20261113 import summarize,single_pairs,difference

EXP=ROOT/'experiments/aperture_distance_20261116'
OUT=ROOT/'review/aperture_distance_20261116/scored'


def main(archive,expected_sha):
    assert sha256(archive)==expected_sha
    lock=load(EXP/'packet.lock.json');protocol=load(EXP/'protocol.json')
    assert sha256(EXP/'requests.jsonl')==lock['requests_sha256'] and sha256(EXP/'protocol.json')==lock['protocol_sha256']
    assert sha256(ROOT/'cluster/aperture_distance_cpu_20261116.py')==lock['runner_sha256']
    assert sha256(EXP/'targets_private.jsonl')==protocol['targets_private_sha256']
    assert sha256(ROOT/'evaluation/score_remaining_qa_20261113.py')==protocol['scorer_sha256']
    reqs=read_jsonl(EXP/'requests.jsonl');byid={r['request_id']:r for r in reqs};targets={r['request_id']:r for r in read_jsonl(EXP/'targets_private.jsonl')}
    assert len(reqs)==len(byid)==len(targets)==72
    prefix=EXP.name+'/';responses={}
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
        assert json.loads(z.read(prefix+'packet.lock.json'))==lock
        for name,key in [('runner.py','runner_sha256'),('requests.jsonl','requests_sha256'),('protocol.json','protocol_sha256')]:assert hashlib.sha256(z.read(prefix+name)).hexdigest()==lock[key]
        runtime=json.loads(z.read(prefix+'results/runtime.json'));completion=json.loads(z.read(prefix+'results/completion.json'))
        submission=json.loads(z.read(prefix+'submission.json'));entry=next(e for e in json.loads(z.read('monitor.json'))['entries'] if e['root']==EXP.name)
        job=submission['job'].split(';')[0];assert runtime['job']==completion['job']==entry['job']==job
        account=entry['sacct'].splitlines();assert len(account)==1
        account=account[0].split('|');assert account[0]==job and account[2:4]==['COMPLETED','0:0']
        assert runtime['device']=='cpu' and runtime['dtype']=='float32' and runtime['max_new_tokens']==256 and runtime['batch']==8
        for k in ['runner_sha256','requests_sha256','base_revision']:assert runtime[k]==lock[k]
        for name in z.namelist():
            if not name.startswith(prefix+'results/responses/') or not name.endswith('.json'):continue
            r=json.loads(z.read(name));rid=r['request_id'];assert rid in byid and rid not in responses
            for k in ['question_id','pair_id','group','task','condition','prompt_sha256']:assert r[k]==byid[rid][k]
            assert r['job']==job and r['runner_sha256']==lock['runner_sha256'] and 0<r['input_tokens']<=4096 and len(r['output_ids'])==r['output_tokens']<=256
            responses[rid]=r
        assert len(responses)==completion['requests']==completion['actual_files']==72
    rows=[score_row(r,targets[r['request_id']],responses[r['request_id']]) for r in reqs]
    singles=single_pairs(rows);metrics=summarize(rows+singles)
    per_family={g:summarize([r for r in rows if r['group']==g]) for g in sorted({r['group'] for r in rows})}
    for c in protocol['conditions']:
        actual=[responses[r['request_id']] for r in reqs if r['condition']==c]
        assert len({r['input_ids_sha256'] for r in actual})==8
    paired=[r for r in rows if r['condition']=='paired'];facts=[r for r in rows if r['condition']=='facts']
    write_jsonl(OUT/'per_request.jsonl',rows);write_jsonl(OUT/'single_pairs.jsonl',singles)
    dump(OUT/'per_family.json',per_family)
    report=dict(complete=True,actual_generations=72,questions=8,families=6,natural_stable_questions=6,changed_questions=2,
        scientific_scope=protocol['scope'],strict_pocket_composite_questions=0,metrics=metrics,
        facts_minus_paired={k:difference(paired,facts,k) for k in ['change_correct','distances_correct','complete_answer_correct']},
        runtime=runtime,slurm=entry,archive_sha256=expected_sha,allocated_cpu_hours=int(account[4])*int(account[5])/3600,gpu_hours=0,
        scientific_scorer_sha256=protocol['scorer_sha256'],wrapper_sha256=sha256(__file__),output_repair=False,
        confidence_intervals=None,ci_reason='Six connected family groups; descriptive external diagnostic, no reliable family-generalization interval.')
    dump(OUT/'summary.json',report)
    print(json.dumps(dict(complete=True,generations=72,conditions={c:{k:v[k] for k in ['json_valid','change_correct','complete_answer_correct']} for c,v in metrics.items()})))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--sha256',required=True);a=p.parse_args();main(a.archive,a.sha256)
