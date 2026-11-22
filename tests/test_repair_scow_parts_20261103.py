"""Offline recovery tests: the scheduler is mocked and the input is a small byte fixture."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile


CLUSTER = Path(__file__).resolve().parents[1] / 'cluster'
with patch.object(sys, 'path', [str(CLUSTER), *sys.path]):
    import repair_scow_parts_20261103 as repair


class PatchRecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = b'abcdefghijklmnopqrstuvwxyz'
        self.fixes = (2, 6, 7)
        self.digest = hashlib.sha256(self.data).hexdigest()
        full = self.root / 'input.zip'
        full.write_bytes(self.data)
        self.packet = self.root / 'patch.zip'
        repair.build(full, self.packet, size=len(self.data), block=4, expected=self.digest, fixes=self.fixes)
        self.archive = zipfile.ZipFile(self.packet)
        self.addCleanup(self.archive.close)
        self.manifest = repair.check_packet(self.archive, len(self.data), 4, self.digest, self.fixes)
        self.source = self.root / 'chunks'
        self.source.mkdir()
        self.files = {}
        for index, expected in enumerate(self.manifest['hashes'][:5], 1):
            data = self.data[(index - 1) * 4:index * 4]
            self.files[index] = self.source / f'{expected}_{index}.scowuploadtemp'
            self.files[index].write_bytes(data[:1] if index == 2 else data)
        self.target = self.root / 'restored.zip'

    def restore(self):
        return repair.restore(self.archive, self.manifest, self.source, self.target)

    def test_missing_and_short_parts_restore_and_originals_remain(self):
        before = {p.name: p.read_bytes() for p in self.source.iterdir()}
        result = self.restore()
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual((result['existing_parts_verified'], result['parts_verified']), (4, 7))
        self.assertEqual({p.name: p.read_bytes() for p in self.source.iterdir()}, before)
        self.assertEqual(self.restore()['status'], 'already_verified')

    def test_missing_outside_supplement_rejects_before_writing(self):
        self.files[3].unlink()
        with self.assertRaisesRegex(ValueError, r'indices: \[3\]'):
            self.restore()
        self.assertFalse(self.target.exists())

    def test_wrong_bytes_in_original_are_detected_even_at_expected_size(self):
        self.files[4].write_bytes(b'xxxx')
        with self.assertRaisesRegex(ValueError, 'mismatch at part 4'):
            self.restore()
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.root.glob('.pb_prot2chat_merge_*')))
        self.assertEqual(self.files[4].read_bytes(), b'xxxx')

    def test_existing_target_is_preserved(self):
        self.target.write_bytes(b'previous file')
        with self.assertRaises(FileExistsError):
            self.restore()
        self.assertEqual(self.target.read_bytes(), b'previous file')

    def test_repacked_but_incorrect_replacement_is_rejected(self):
        broken = self.root / 'broken.zip'
        with zipfile.ZipFile(broken, 'x') as out:
            for name in self.archive.namelist():
                out.writestr(name, b'xxxx' if name == repair.part_name(2) else self.archive.read(name))
        with zipfile.ZipFile(broken) as archive, self.assertRaisesRegex(ValueError, 'replacement part 2'):
            repair.check_packet(archive, len(self.data), 4, self.digest, self.fixes)

    def test_submission_uses_one_cpu_job_and_shared_duplicate_guard(self):
        with patch.object(repair.scow, 'HOME', self.root), patch.object(repair.scow, 'TARGET', self.target), \
                patch.dict(repair.os.environ, {'USER': 'fixture'}), \
                patch.object(repair.subprocess, 'check_output', side_effect=['', '123456;fixture']) as scheduler:
            repair.submit(self.packet, 4)
            repair.submit(self.packet, 4)
        self.assertEqual(scheduler.call_count, 2)
        command = scheduler.call_args_list[1].args[0]
        self.assertEqual(command[0], 'sbatch')
        self.assertIn('--partition=freecpuQ', command)
        self.assertFalse(any('gpu' in arg.lower() for arg in command))
        receipt = json.loads((self.root / 'scow_upload_recovery_20261102.submission.json').read_text())
        self.assertEqual(receipt['job_id'], '123456')
        self.assertTrue(receipt['CPU_only'])


if __name__ == '__main__':
    unittest.main()
