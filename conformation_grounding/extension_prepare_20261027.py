"""Prepare the full coordinate heldout run without copying any evaluator answers."""
from collections import Counter
from pathlib import Path
import json
import shutil
from zipfile import ZipFile, ZIP_DEFLATED
from .io import ROOT, dump, read_jsonl, sha256, stamp, write_jsonl
from .paper_protocol import verify_plan
from .baselines import solve
from .prompts import parse_payload
from .extension_runner_20261027 import verify

PLAN = ROOT/'experiments/paper_core_v2_20261026'
OUT = ROOT/'deliverables/formal_coordinates_20261027_v2'
REVIEW = ROOT/'review/extension_20261027'


def main():
    verify_plan(PLAN)
    if OUT.exists(): raise ValueError('Immutable packet exists')
    rows = [r for r in read_jsonl(PLAN/'contact_requests.jsonl') if r['pool']=='main_heldout' and r['condition']=='coordinates']
    cohort = json.loads((PLAN/'cohorts.json').read_text())['main_heldout']['full_question_ids']
    if {r['question_id'] for r in rows} != set(cohort): raise ValueError('Full heldout selection mismatch')
    if len(rows) != 4012 or len({r['pair_id'] for r in rows}) != 223: raise ValueError('Frozen cohort count changed')
    for r in rows:
        p = parse_payload(r['prompt'])
        if set(p) & {'answer','label','state','pdb_id','pair_id'}: raise ValueError('Model-visible metadata leak')
        if solve(r['prompt'])['abstain']: raise ValueError('Required coordinate missing')
    by_q = {}
    for r in rows: by_q.setdefault(r['question_id'], {})[r['state']] = parse_payload(r['prompt'])
    for q, unit in by_q.items():
        if set(unit) != {'A','B'} or unit['A']['sequence'] != unit['B']['sequence']: raise ValueError('Invalid pair')
        if set(unit['A']['coordinates']) != set(unit['B']['coordinates']): raise ValueError('A/B visibility differs')
    OUT.mkdir(parents=True)
    write_jsonl(OUT/'requests.jsonl', rows)
    shutil.copyfile(ROOT/'runs/pilot_v1/qwen35_checkpoint_sha256.import.json', OUT/'checkpoint_expected.json')
    sources = ('__init__.py','extension_runner_20261027.py','device_audit_20261029.py','week3.py','run.py','io.py','baselines.py','prompts.py','tool_backend.py')
    (OUT/'conformation_grounding').mkdir()
    for name in sources: shutil.copyfile(ROOT/'conformation_grounding'/name, OUT/'conformation_grounding'/name)
    spec = {'schema':'formal_coordinates_portable_v1','created_at_utc':stamp(),
        'source_plan_sha256':sha256(PLAN/'experiment.lock.json'), 'evaluator_labels_in_packet':False,
        'max_input_tokens':4096,'max_new_tokens':512,'thinking':False,
        'runs':{'qwen35_9b_heldout_coordinates_20261027':{
            'pool':'main_heldout','cohort':'full','conditions':['coordinates'],
            'request_ids':[r['request_id'] for r in rows], 'checkpoint_manifest':'checkpoint_expected.json'}},
        'resource_policy':{'paid_API_cap_USD':0,'previous_authorized_GPU_hours':8,
            'newly_authorized_GPU_hours':5.98,'total_authorized_GPU_hours':13.98,
            'historical_GPU_seconds':17443,'available_GPU_seconds':32885,
            'this_job_GPUs':1,'this_job_hard_walltime_seconds':23100,
            'request_launch_limit_seconds':22500,'historical_job_ids':['20355919','20356371','20356979','20357098','20357505','20366838','20433962']},
        'files':{p.relative_to(OUT).as_posix():sha256(p) for p in OUT.rglob('*') if p.is_file()}}
    dump(OUT/'packet.lock.json',spec); verify(OUT)
    archive=OUT.with_suffix('.zip')
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(OUT).as_posix())
    manifest={'archive_sha256':sha256(archive),'bytes':archive.stat().st_size,
        'packet_lock_sha256':sha256(OUT/'packet.lock.json'),'pairs':223,'questions':2006,'requests':4012,
        'evaluator_labels_in_packet':False,'all_source_prompt_hashes_preserved':True}
    dump(archive.with_suffix('.manifest.json'),manifest)
    dump(REVIEW/'formal_packet_audit.json',manifest)
    print(json.dumps(manifest))


if __name__=='__main__':main()
