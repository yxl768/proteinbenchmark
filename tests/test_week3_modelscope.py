import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from cluster import week3_modelscope as ms
from conformation_grounding.stage_strong_20261030 import IntegrityError, partial_path


class MirrorSourceTests(unittest.TestCase):
    def test_corrupt_or_duplicate_mirror_entry_cannot_be_used(self):
        files = {'x': {'bytes': 3, 'sha256': '1' * 64}}
        item = {'Path': 'x', 'Size': 3, 'Sha256': '1' * 64}
        for rows in ([], [item, item], [{**item, 'Sha256': '2' * 64}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                ms.check_listing({'Success': True, 'Code': 200, 'Data': {'Files': rows}}, files)

    def test_original_execution_path_and_frozen_packet_are_byte_identical(self):
        root = Path(__file__).resolve().parents[1] / 'deliverables'
        new = root / 'week3_27b_ms.pyz'
        with ZipFile(root / 'week3_27b.pyz') as base, ZipFile(new) as ms_zip:
            self.assertEqual(set(ms_zip.namelist()), {*base.namelist(), 'frozen_launcher.py'})
            for n in base.namelist():
                self.assertEqual(base.read(n), ms_zip.read('frozen_launcher.py' if n == '__main__.py' else n))
        with tempfile.TemporaryDirectory() as cwd:
            frozen = json.loads(subprocess.check_output([sys.executable, '-I', str(new), 'inspect'], cwd=cwd, text=True))
        self.assertEqual(frozen['development_requests'], {'hf': 456, 'hf_fixed_tools': 48, 'hf_agent': 48})
        self.assertFalse(frozen['includes_weights'])

    def test_dns_failure_preserves_partial_does_not_issue_stage_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = SimpleNamespace(ROOT=Path(tmp), MODEL=Path(tmp) / 'weights')
            base.MODEL.mkdir()
            partial = partial_path(base.MODEL / 'x')
            partial.write_bytes(b'a')
            files = {'x': {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}}
            with patch.object(ms, 'expected', return_value=files), \
                 patch.object(ms, 'verify_source', side_effect=OSError('DNS failure')), \
                 patch('conformation_grounding.stage_strong_20261030.resumable_download') as dl, \
                 self.assertRaisesRegex(OSError, 'DNS failure'):
                ms.stage_from_modelscope(base)
            dl.assert_not_called()
            self.assertEqual(partial.read_bytes(), b'a')
            self.assertFalse((base.ROOT / 'submission_audit/modelscope_weights_verified.json').exists())

    def test_identical_local_copy_works_offline_but_bad_existing_bytes_do_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = SimpleNamespace(ROOT=Path(tmp), MODEL=Path(tmp) / 'weights')
            base.MODEL.mkdir()
            weights = base.MODEL / 'x'
            files = {'x': {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}}
            with patch.object(ms, 'expected', return_value=files), \
                 patch.object(ms, 'verify_source', side_effect=AssertionError('No network required')):
                weights.write_bytes(b'bad')
                with self.assertRaises(IntegrityError):
                    ms.stage_from_modelscope(base)
                self.assertEqual(weights.read_bytes(), b'bad')
                weights.write_bytes(b'abc')
                ms.stage_from_modelscope(base)
            receipt = json.loads((base.ROOT / 'submission_audit/modelscope_weights_verified.json').read_text())
            self.assertTrue(receipt['complete'])
            self.assertIsNone(receipt['live_source_check'])

    def test_small_file_prefix_is_preserved_and_cannot_publish_bad_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'config.json'
            ref = {'bytes': 4, 'sha256': hashlib.sha256(b'file').hexdigest()}
            partial_path(target).write_bytes(b'fi')
            with patch.object(ms, 'urlopen', return_value=io.BytesIO(b'fail')), self.assertRaises(ValueError):
                ms.install_small_file(target, ref)
            self.assertFalse(target.exists())
            with patch.object(ms, 'urlopen', return_value=io.BytesIO(b'file')):
                ms.install_small_file(target, ref)
            self.assertEqual(target.read_bytes(), b'file')
            self.assertEqual(partial_path(target).read_bytes(), b'fi')
            with patch.object(ms, 'urlopen', return_value=io.BytesIO(b'file')), self.assertRaises(FileExistsError):
                ms.install_small_file(target, ref)


if __name__ == '__main__':
    unittest.main()
