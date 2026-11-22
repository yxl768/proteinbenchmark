"""Run one original arm and seed inside its own output directory."""
import os
from pathlib import Path
import subprocess
import sys
from dispatch import ROOT,read,save,sha,verify


def main(unit):
    lock=verify()
    plan=read(ROOT/'plan.json')
    entry=next(r for r in read(ROOT/'units.json') if r['unit']==unit)
    assert os.environ['SLURM_JOB_PARTITION']=='freecpuQ' and os.environ['SLURM_JOB_NAME']==entry['name']
    arm,seed=entry['arm'],entry['seed']
    directory=ROOT/'units'/unit
    directory.mkdir(exist_ok=True,parents=True)
    assert not (directory/'results'/arm/'runtime.json').exists(),'An attempted scientific run already exists.'
    for name in ['development.jsonl','evaluation_requests.jsonl','base.lock.json','runner.py']:
        dst=directory/name
        if not dst.exists():os.link(str(ROOT/name),str(dst))
        assert sha(dst)==lock['files'][name]
    protocol=dict(plan,seeds=[seed],training_arm=arm)
    save(directory/'protocol.json',protocol)
    files={n:sha(directory/n) for n in ['protocol.json','development.jsonl','evaluation_requests.jsonl','base.lock.json','runner.py']}
    save(directory/'packet.lock.json',dict(base_revision=lock['base_revision'],files=files))
    env=dict(os.environ,SLURM_ARRAY_TASK_ID=str(plan['arms'].index(arm)))
    subprocess.run([sys.executable,'-B',str(directory/'runner.py'),'run'],env=env,check=True)
    current=directory/'results'/arm/('seed_'+str(seed))
    trained=read(current/'trained.json'); complete=read(current/'completion.json')
    assert trained['updates']==64 and trained['checkpoint_sha256']==sha(current/'adapter.pt')
    assert len(list((current/'responses').glob('*.json')))==complete['evaluation_requests']==224
    save(directory/'verified_completion.json',dict(unit=unit,job=os.environ['SLURM_JOB_ID'],trained=trained,completion=complete,
         output_archive_sha256=sha(directory/(arm+'_results.zip'))))


if __name__=='__main__':main(sys.argv[2])
