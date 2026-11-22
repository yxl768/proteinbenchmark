"""Freeze the four expanded E6 arms, schedules, unchanged test requests and runner."""
from collections import Counter
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from conformation_grounding.io import ROOT,load,read_jsonl,sha256
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.e6_development100_inputs_20261120 import EXP,OUT,OLD
from cluster.e6_train_20261111 import ARMS,schedule


def main():
    completed=load(OUT/'input_summary.json')
    assert completed['supported_questions']==1024 and sha256(EXP/'development.jsonl')==completed['development_sha256']
    prior=load(OLD/'protocol.json')
    rows=read_jsonl(EXP/'development.jsonl')
    train=[r for r in rows if r['split']=='train']
    schedules={str(seed):[[r['question_id'] for r in step] for step in schedule(train,seed)] for seed in prior['seeds']}
    historical={r['question_id'] for r in read_jsonl(OLD/'development.jsonl')}
    freeze(EXP/'schedules.json',schedules)
    new_exposures={seed:sum(q not in historical for batch in steps for q in batch) for seed,steps in schedules.items()}
    base=ROOT/'cluster/e6_train_20261111.py'
    code=base.read_text('utf8')
    needle="if arm=='single_state':\n            for m in adapters.values():m.reset()"
    assert code.count(needle)==1
    text=code.replace(needle,"if arm=='single_state' and protocol['seeds']==[7]:\n            for m in adapters.values():m.reset()")
    adjusted=EXP/'runner.py'
    if adjusted.exists():assert adjusted.read_text('utf8')==text
    else:adjusted.write_text(text,encoding='utf8',newline='\n')
    plan=dict(prior,date='2026-11-20',training_questions=len(train),training_groups=17,validation_questions=82,validation_groups=4,
        source_questions=1024,source_pairs=100,source_groups=21,scope='Expanded E6 contact diagnostic, matched against the original 64 questions from 32 groups.',
        selection='Original 606 development rows and their group roles retained. New 418 questions encoded with the same frozen ESM3 weights. See input_protocol for original/new family assignments. Validation excluded from optimization. Inputs in question-ID order, before sampling.',
        execution='Each arm and seed runs once in a private Slurm freecpuQ directory, no shared mutable checkpoints. One fresh common base under single_state/seed7. Same 64 updates, FP32 CPU, 128 unique training questions per run, same 224 heldout prompts as the original.',
        original_runner_sha256=sha256(base),operational_runner_sha256=sha256(adjusted),schedules_sha256=sha256(EXP/'schedules.json'),
        new_questions_sampled_per_seed=new_exposures,input_protocol_sha256=sha256(EXP/'input_protocol.json'))
    freeze(EXP/'plan.json',plan)
    units=[]
    for seed in prior['seeds']:
        for idx,arm in enumerate(ARMS):
            units.append(dict(unit=f'a{idx}s{seed}',name=f'pb_e620_a{idx}s{seed}',arm=arm,seed=seed,runner='worker.py',
                python='proteinvlm_smoke/.venv/bin/python',cpus=32,memory='96G',wall='06:00:00'))
    freeze(EXP/'units.json',units)
    files={'plan.json':EXP/'plan.json','units.json':EXP/'units.json','runner.py':adjusted,'development.jsonl':EXP/'development.jsonl',
           'evaluation_requests.jsonl':OLD/'evaluation_requests.jsonl','base.lock.json':ROOT/'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json',
           'worker.py':ROOT/'cluster/e6_development100_worker_20261120.py','dispatch.py':ROOT/'cluster/followup_dispatch_20261120.py',
           'input_protocol.json':EXP/'input_protocol.json','schedules.json':EXP/'schedules.json'}
    lock=dict(files={n:sha256(p) for n,p in files.items()},base_revision=load(OLD/'packet.lock.json')['base_revision'],heldout_gold_in_packet=False)
    freeze(EXP/'packet.lock.json',lock);files['packet.lock.json']=EXP/'packet.lock.json'
    zip_path=ROOT/'deliverables/e6_development100_20261120.zip'
    if not zip_path.exists():
        with ZipFile(zip_path,'x',ZIP_DEFLATED) as z:
            for n,p in files.items():z.write(p,n)
    import hashlib
    with ZipFile(zip_path) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)
        for n,p in files.items():assert hashlib.sha256(z.read(n)).hexdigest()==sha256(p)
    freeze(OUT/'packet_receipt.json',dict(archive=zip_path.relative_to(ROOT).as_posix(),sha256=sha256(zip_path),bytes=zip_path.stat().st_size,
        planned_units=len(units),training_questions=len(train),validation_questions=82,heldout_requests=224,sampled_new_questions_per_seed=new_exposures))
    print(json.dumps(load(OUT/'packet_receipt.json')))


if __name__=='__main__':main()
