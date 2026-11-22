"""Reject active or unaccounted old jobs instead of bypassing a failed queue read."""
import json,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from cluster import e6_queue_guard_20261114 as guard

RUNNER=Path(__file__).resolve().parents[1]/'cluster/e6_continue_20261113.py'

class QueueGuardTests(unittest.TestCase):
    def exercise(self,live,queue='',states=None):
        states=states if states is not None else ['COMPLETED','COMPLETED','COMPLETED','TIMEOUT']
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'submission.json').write_text(json.dumps({'job':'20545807'}))
            replies=[live]
            if live.returncode:
                replies+=[subprocess.CompletedProcess([],0,queue,''),subprocess.CompletedProcess([],0,
                    ''.join('20545807_'+str(i)+'|'+state+'|0:0\n' for i,state in enumerate(states)),'')]
            called=[]
            def execute(*a,**kw):
                called.append(True)
                self.assertEqual(guard.subprocess.check_output(['squeue','-h','-j','20545807','-o','%i'],text=True),'')
            with patch.object(guard,'ROOT',root),patch.object(guard,'RUNNER',RUNNER),patch.dict(guard.os.environ,{'SLURM_JOB_ID':'999'}),\
                 patch.object(guard.subprocess,'run',side_effect=replies),patch.object(guard.subprocess,'check_output'),\
                 patch.object(guard.runpy,'run_path',side_effect=execute),patch.object(guard.sys,'argv',[]):
                guard.main()
            self.assertEqual(called,[True])
            return json.loads((root/'queue_guard_999.json').read_text())

    def missing(self):return subprocess.CompletedProcess([],1,'','slurm_load_jobs error: Invalid job id specified\n')
    def test_purged_original_requires_all_four_terminal_children(self):
        result=self.exercise(self.missing());self.assertTrue(result['fallback_used']);self.assertEqual(len(result['verified_original_children']),4)
    def test_running_child_is_rejected(self):
        with self.assertRaises(AssertionError):self.exercise(self.missing(),states=['COMPLETED','RUNNING','COMPLETED','TIMEOUT'])
    def test_missing_accounting_child_is_rejected(self):
        with self.assertRaises(AssertionError):self.exercise(self.missing(),states=['COMPLETED']*3)
    def test_live_original_is_rejected(self):
        with self.assertRaises(AssertionError):self.exercise(subprocess.CompletedProcess([],0,'20545807_0\n',''))
    def test_transport_failure_is_rejected(self):
        with self.assertRaises(AssertionError):self.exercise(subprocess.CompletedProcess([],1,'','Connection timed out'))

if __name__=='__main__':unittest.main()
