"""Operational compatibility wrapper for an unchanged frozen E6 continuation.

Slurm may purge old jobs from squeue; independently prove all four original
array children ended via sacct AND absence from the user's current queue.
Only that exact read-only liveness call receives the verified empty answer.
"""
import getpass,hashlib,json,os,runpy,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path.home()/'e6_four_arms_20261111'
RUNNER=ROOT/'e6_continue_20261113.py'

def main():
    assert hashlib.sha256(RUNNER.read_bytes()).hexdigest()=='6cad2ceb77b53516fde3d2040e5a00a8ae44ce54ef45df58717fd849951b874a'
    original=json.loads((ROOT/'submission.json').read_text())['job'].split(';')[0]
    exact=['squeue','-h','-j',original,'-o','%i']
    live=subprocess.run(exact,capture_output=True,text=True)
    audit=dict(time_utc=datetime.now(timezone.utc).isoformat(),job=os.environ['SLURM_JOB_ID'],
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),original_job=original,
        original_queue_returncode=live.returncode,original_queue_stdout=live.stdout,original_queue_stderr=live.stderr)
    original_call=subprocess.check_output
    if live.returncode:
        assert 'Invalid job id specified' in live.stderr and not live.stdout.strip()
        q=subprocess.run(['squeue','-h','-u',getpass.getuser(),'-o','%A|%i|%T'],capture_output=True,text=True,check=True)
        assert not any(line.split('|')[0]==original or line.split('|')[1].startswith(original+'_') for line in q.stdout.splitlines())
        a=subprocess.run(['sacct','-n','-P','-j',original,'--format=JobID,State,ExitCode'],capture_output=True,text=True,check=True)
        children={line.split('|')[0]:line.split('|')[1] for line in a.stdout.splitlines() if line and '.' not in line.split('|')[0]}
        assert set(children)=={original+'_'+str(i) for i in range(4)},children
        assert all(s.split()[0] in ('COMPLETED','TIMEOUT','FAILED','CANCELLED','OUT_OF_MEMORY') for s in children.values()),children
        audit.update(fallback_used=True,verified_original_children=children,accounting_stdout=a.stdout,user_queue_stdout=q.stdout)
        def checked(args,*more,**kwargs):
            if args==exact:
                assert not more and kwargs=={'text':True}
                return ''
            return original_call(args,*more,**kwargs)
        subprocess.check_output=checked
    else:
        assert not live.stdout.strip(),'Original array remains active'
        audit['fallback_used']=False
    (ROOT/('queue_guard_'+audit['job']+'.json')).write_text(json.dumps(audit)+'\n')
    sys.argv=[str(RUNNER),'run']
    try:runpy.run_path(str(RUNNER),run_name='__main__')
    finally:
        p=ROOT/'results/single_state/continuations'/audit['job']
        if p.exists():
            (p/'queue_guard.json').write_text(json.dumps(audit)+'\n')
            tmp=ROOT/'single_state_results.tmp'
            with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
                for f in sorted((ROOT/'results/single_state').rglob('*.json')):z.write(f,f.relative_to(ROOT).as_posix())
                for n in ('packet.lock.json','protocol.json','submission.json'):z.write(ROOT/n,n)
            tmp.replace(ROOT/'single_state_results.zip')

if __name__=='__main__':main()
