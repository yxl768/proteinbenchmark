"""Queue the unchanged continuation with an audited historical-job queue guard."""
import hashlib,json,shlex,subprocess
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path.home()/'e6_four_arms_20261111'
SOURCE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x)+'\n');t.replace(p)
def main():
    receipt=SOURCE/'e6_guard_submission.json';assert not receipt.exists(),'Already submitted'
    old=read(ROOT/'continuation_submission.json');assert old['job'].split(';')[0]=='20546540'
    state=subprocess.check_output(['sacct','-n','-P','-j','20546540','--format=JobID,State'],text=True)
    assert '20546540_0|FAILED' in state
    save(ROOT/'submission_history/continuation_20546540.json',old)
    wrapper=ROOT/'e6_queue_guard_20261114.py';data=(SOURCE/wrapper.name).read_bytes()
    if wrapper.exists():assert wrapper.read_bytes()==data
    else:wrapper.write_bytes(data)
    runner=ROOT/'e6_continue_20261113.py'
    assert sha(runner)=='6cad2ceb77b53516fde3d2040e5a00a8ae44ce54ef45df58717fd849951b874a'
    args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1',
        '--cpus-per-task=32','--mem=96G','--time=06:00:00','--array=0','--signal=USR1@60',
        '--nodelist=node0885','--dependency=afterany:20546540','--job-name=pb_e6_continue_20261113',
        '--chdir='+str(ROOT),'--output='+str(ROOT/'continuation.%A_%a.log'),
        '--wrap='+shlex.join([str(Path.home()/'proteinvlm_smoke/.venv/bin/python'),'-B',str(wrapper)])]
    job=subprocess.check_output(args,text=True).strip();assert job.split(';')[0].isdecimal()
    record=dict(job=job,command=args,expected_gpu_seconds=0,previous_attempt='20546540',original_job=read(ROOT/'submission.json')['job'].split(';')[0],
        protocol_sha256=sha(ROOT/'continuation_protocol.json'),runner_sha256=sha(runner),wrapper_sha256=sha(wrapper),
        time_utc=datetime.now(timezone.utc).isoformat(),submitter_sha256=sha(Path(__file__)),
        scope='Queue guard only: prove original four array children terminal via sacct and user queue; unchanged model and training/generation code.')
    save(ROOT/'continuation_submission.json',record);save(receipt,record)
    fix=dict(pocket_cancel_command=['scancel','20546453_0'],reason='Cancel the scheduler array child identifier explicitly; preserve every old attempt.',e6=record)
    save(SOURCE/'cpu_migration_guard_correction_20261114.json',fix)
    print('E6_GUARDED_CONTINUATION_SUBMITTED',job,'WRAPPER_SHA256',sha(wrapper),flush=True)
if __name__=='__main__':main()
