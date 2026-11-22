"""Queue only the unfinished single-state arm with the unchanged verified continuation runner."""
import hashlib,json,shlex,subprocess
from pathlib import Path
ROOT=Path.home()/'e6_four_arms_20261111'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert not (ROOT/'continuation_submission.json').exists(),'Already submitted'
    for arm in ('paired','paired_plus_invariance','paired_plus_evidence'):
        assert read(ROOT/'results'/arm/'status.json')['status']=='completed','Other arm still needs completion'
    if read(ROOT/'results/single_state/status.json')['status']=='completed':print('NOOP_ALL_ARMS_COMPLETE');return
    amendment=read(ROOT/'continuation_protocol.json');runner=ROOT/'e6_continue_20261113.py'
    assert sha(runner)==amendment['runner_sha256'] and sha(ROOT/'runner.py')==amendment['original_runner_sha256']
    original=read(ROOT/'submission.json')['job'].split(';')[0];assert original.isdecimal()
    args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1',
        '--cpus-per-task=32','--mem=96G','--time=06:00:00','--array=0','--signal=USR1@60','--dependency=afterany:'+original,
        '--job-name=pb_e6_continue_20261113','--chdir='+str(ROOT),'--output='+str(ROOT/'continuation.%A_%a.log'),
        '--wrap='+shlex.join([str(Path.home()/'proteinvlm_smoke/.venv/bin/python'),'-B',str(runner),'run'])]
    reply=subprocess.check_output(args,text=True).strip()
    receipt=dict(job=reply,command=args,expected_gpu_seconds=0,original_job=original,protocol_sha256=sha(ROOT/'continuation_protocol.json'),
        execution_scope='Only array index0: other three arms independently verified completed. Scientific runner and protocol unchanged.',submitter_sha256=sha(Path(__file__)))
    p=ROOT/'continuation_submission.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(receipt)+'\n');tmp.replace(p)
    print('SUBMITTED_SINGLE_ARM_CONTINUATION',reply)
if __name__=='__main__':main()
