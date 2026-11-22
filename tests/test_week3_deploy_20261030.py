import base64
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

PATH=Path(__file__).resolve().parents[1]/'cluster/week3_deploy_template_20261030.py'
spec=importlib.util.spec_from_file_location('week3_deploy',PATH)
deploy=importlib.util.module_from_spec(spec);spec.loader.exec_module(deploy)


def archive(entries):
    b=io.BytesIO()
    with ZipFile(b,'w') as z:
        for name,value in entries:z.writestr(name,value)
    b.seek(0);return b


class DeployTests(unittest.TestCase):
    def test_paths_checked_before_any_write(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'fresh'
            with self.assertRaises(ValueError):
                deploy.safe_extract(archive([('safe.txt',b'a'),('../outside.txt',b'b')]),root)
            self.assertFalse(root.exists());self.assertFalse((Path(d)/'outside.txt').exists())

    def test_symlink_member_rejected(self):
        item=ZipInfo('link');item.external_attr=(0o120777<<16)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):deploy.safe_extract(archive([(item,b'../../target')]),Path(d)/'root')

    def test_repeat_verifies_without_overwriting_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'root';data=[('sub/file',b'verified')]
            deploy.safe_extract(archive(data),root)
            deploy.safe_extract(archive(data),root)
            p=root/'sub/file';p.write_bytes(b'user-change')
            with self.assertRaises(ValueError):deploy.safe_extract(archive(data),root)
            self.assertEqual(p.read_bytes(),b'user-change')

    def test_interrupted_staging_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);partial=root/'file.stage-part';partial.write_bytes(b'partial')
            with self.assertRaises(ValueError):deploy.safe_extract(archive([('file',b'full')]),root)
            self.assertEqual(partial.read_bytes(),b'partial');self.assertFalse((root/'file').exists())

    def test_bad_embedded_hash_rejected_before_deploy(self):
        blob=archive([('packet.lock.json',b'{}')]).getvalue()
        with tempfile.TemporaryDirectory() as d,patch.object(deploy,'HOME',Path(d)),patch.object(deploy,'PACKETS',{'native':{
            'payload':base64.b64encode(blob).decode(),'archive_sha256':'0'*64,'directory':'packet'}}):
            with self.assertRaises(ValueError):deploy.deploy_packet('native')
            self.assertFalse((Path(d)/'packet').exists())

    def test_profile_requires_staging_before_budget_or_submission(self):
        with tempfile.TemporaryDirectory() as d,patch.object(deploy,'deploy_packet',return_value=Path(d)),patch.object(deploy,'ensure_no_active'),patch.object(deploy,'run') as run,patch.object(deploy,'PACKETS',{'native':{}}):
            with self.assertRaises(FileNotFoundError):deploy.submit('native',profile=True)
            run.assert_not_called()

    def test_concurrent_submission_guard_is_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);receipt=root/'deployment_profile_submission.json'
            (root/'deployment_stage_receipt.json').write_text(json.dumps({'stage_complete':True,'packet_lock_sha256':'abc'}))
            calls=[]
            def race(command,cwd=None):
                calls.append(command)
                # Another process wins between the initial exists() check and submission.
                receipt.write_text('other-submission')
                return 'GPU_BUDGET_PASSED'
            with patch.object(deploy,'deploy_packet',return_value=root),patch.object(deploy,'ensure_no_active'),patch.object(deploy,'run',side_effect=race),patch.object(deploy,'PACKETS',{'native':{'packet_lock_sha256':'abc','sbatch':'job.sbatch'}}):
                with self.assertRaises(FileExistsError):deploy.submit('native',profile=True)
            self.assertEqual(len(calls),1)
            self.assertNotEqual(calls[0][0],'sbatch')
            self.assertEqual(receipt.read_text(),'other-submission')


if __name__=='__main__':unittest.main()
