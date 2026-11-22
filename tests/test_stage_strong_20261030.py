import hashlib
import http.client
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from conformation_grounding import stage_strong_20261030 as m


class Response:
    def __init__(self, events, status=200, headers=None):
        self.events = iter(events); self.status = status; self.headers = headers or {}
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, size):
        event = next(self.events, b'')
        if isinstance(event, BaseException): raise event
        return event


class StageStrongTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.path = Path(self.tmp.name)/'weights.safetensors'
        self.payload = b'abcdef'; self.sha = hashlib.sha256(self.payload).hexdigest()
    def tearDown(self): self.tmp.cleanup()

    def transfer(self, opener, **kw):
        return m.resumable_download('https://huggingface.co/example/pinned/file', self.path,
            len(self.payload), self.sha, opener=opener, sleeper=lambda _: None, **kw)

    def test_early_eof_resumes_persisted_offset(self):
        calls = []
        def opener(request, timeout):
            calls.append((request.get_header('Range'), timeout))
            if len(calls) == 1: return Response([b'ab', b''], headers={'Content-Length': '6'})
            return Response([b'cdef'], 206, {'Content-Range': 'bytes 2-5/6', 'Content-Length': '4'})
        self.assertEqual(self.transfer(opener), {'bytes': 6, 'sha256': self.sha})
        self.assertEqual(calls, [(None, 180), ('bytes=2-', 180)])
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertFalse(m.partial_path(self.path).exists())

    def test_incomplete_read_exception_retains_partial_payload(self):
        calls = []
        def opener(request, timeout):
            calls.append(request.get_header('Range'))
            if len(calls) == 1: return Response([http.client.IncompleteRead(b'abc', 3)])
            return Response([b'def'], 206, {'Content-Range': 'bytes 3-5/6'})
        self.transfer(opener)
        self.assertEqual(calls, [None, 'bytes=3-'])
        self.assertEqual(self.path.read_bytes(), self.payload)

    def test_wrong_range_does_not_append_or_restart(self):
        part = m.partial_path(self.path); part.write_bytes(b'ab'); calls = []
        def opener(request, timeout): calls.append(1); return Response([self.payload], 200)
        with self.assertRaises(m.IntegrityError): self.transfer(opener)
        self.assertEqual(part.read_bytes(), b'ab'); self.assertEqual(len(calls), 1)
        self.assertFalse(self.path.exists())

    def test_full_bad_partial_is_retained_without_network(self):
        part = m.partial_path(self.path); part.write_bytes(b'wrong!')
        with patch.object(m.urllib.request, 'urlopen') as opener:
            with self.assertRaisesRegex(m.IntegrityError, 'SHA256 differs'): self.transfer(opener)
            opener.assert_not_called()
        self.assertEqual(part.read_bytes(), b'wrong!'); self.assertFalse(self.path.exists())

    def test_existing_wrong_complete_file_never_overwritten(self):
        self.path.write_bytes(b'wrong!')
        with patch.object(m.urllib.request, 'urlopen') as opener:
            with self.assertRaises(m.IntegrityError): self.transfer(opener)
            opener.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b'wrong!')

    def test_retry_limit_retains_partial_and_no_source_receipt(self):
        calls = []
        def opener(request, timeout):
            calls.append(1)
            return Response([b'ab', b'']) if len(calls) == 1 else Response([b''], 206, {'Content-Range': 'bytes 2-5/6'})
        with self.assertRaisesRegex(RuntimeError, 'Retry limit'): self.transfer(opener, attempts=2)
        self.assertEqual(len(calls), 2); self.assertEqual(m.partial_path(self.path).read_bytes(), b'ab')
        self.assertFalse(self.path.exists()); self.assertFalse(list(self.path.parent.glob('*.source*')))

    def test_pinned_spec_matches_frozen_identity(self):
        spec = m.load_pinned_spec()
        self.assertEqual(spec['revision'], m.REVISION)
        self.assertEqual(sum(r['bytes'] for r in spec['files'].values()), 55586166412)

    def test_process_guard_ignores_own_launcher_and_unrelated_download(self):
        processes = [
            {'pid': 10, 'ppid': 1, 'command': 'python -m conformation_grounding.stage_strong_20261030'},
            {'pid': 11, 'ppid': 10, 'command': 'python -m conformation_grounding.stage_strong_20261030'},
            {'pid': 30, 'ppid': 1, 'command': 'python zip_range_download.py'},
            {'pid': 31, 'ppid': 1, 'command': 'python -m unittest tests.test_stage_strong_20261030'},
            {'pid': 40, 'ppid': 1, 'command': 'python -m conformation_grounding.stage_strong_20261027'}]
        self.assertEqual(m.active_downloaders(processes, 11), [40])
        processes[-1]['command'] = 'python -m conformation_grounding.stage_strong_20261030'
        self.assertEqual(m.active_downloaders(processes, 11), [40])

    def test_lock_prevents_second_download_instance(self):
        with m.download_lock(self.path.parent):
            with self.assertRaisesRegex(RuntimeError, 'already held'):
                with m.download_lock(self.path.parent): pass
        with m.download_lock(self.path.parent): pass

    def test_main_failure_never_writes_complete_checkpoint_receipt(self):
        spec = {'files': {'weights.safetensors': {'bytes': 6, 'sha256': self.sha}}, 'repo_id': m.REPO, 'revision': m.REVISION}
        with patch.object(m, 'DESTINATION', self.path.parent), patch.object(m, 'load_pinned_spec', return_value=spec), \
             patch.object(m, 'ensure_no_other_downloaders'), patch.object(m.shutil, 'disk_usage', return_value=SimpleNamespace(free=2**50)), \
             patch.object(m, 'resumable_download', side_effect=RuntimeError('synthetic short read')), patch('sys.argv', ['stage']):
            with self.assertRaises(RuntimeError): m.main()
        self.assertFalse((self.path.parent/'checkpoint_expected.json').exists())
        self.assertFalse(json.loads((self.path.parent/'staging_progress_20261030.json').read_text())['complete'])


if __name__ == '__main__': unittest.main()
