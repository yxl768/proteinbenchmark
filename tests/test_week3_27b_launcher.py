import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from cluster import week3_27b as launcher


class StrongLauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(launcher, 'ROOT', self.root))

    def test_unknown_scheduler_outcome_cannot_double_book(self):
        record = self.root / 'submitted.json'
        with patch.object(launcher, 'shell', return_value='unrecognized reply') as call:
            with self.assertRaisesRegex(ValueError, 'Unknown scheduler reply'):
                launcher.submit_once(record, ['sbatch', 'job'])
            launcher.submit_once(record, ['sbatch', 'job'])
            self.assertEqual(call.call_count, 1)
        self.assertEqual(json.loads(record.read_text())['status'], 'submission_attempted')

    def test_live_budget_requires_both_formal_jobs_and_keeps_reports_outside_frozen_export(self):
        def accounting(cmd):
            Path(cmd[-1]).write_text(json.dumps({'jobs': [{'job_id': '20447425', 'GPU_seconds_actual_or_reserved': 272}],
                'passed': True, 'total_GPU_seconds_actual_or_reserved': 17715}))
            return ''
        with patch.object(launcher, 'shell', side_effect=accounting):
            with self.assertRaisesRegex(ValueError, 'allocations missing'):
                launcher.budget(0, 0, 'accounting_before_resume.json')
        self.assertFalse(list(self.root.glob('accounting*.json')))

    def test_no_continuation_without_profile_timing_or_gpu_budget(self):
        (self.root / 'deployment_profile_submission.json').write_text('{"job_id":"321"}')
        with patch.object(launcher, 'active_jobs', return_value=[]), patch.object(launcher, 'completed_job', return_value=900), \
             patch.object(launcher, 'budget', return_value=239), patch.object(launcher, 'submit_once') as submit:
            with self.assertRaisesRegex(RuntimeError, 'needs diagnosis'):
                launcher.request_resume()
            path = launcher.run_dir('hf') / 'responses.jsonl'
            path.parent.mkdir(parents=True)
            path.write_text('{"error":null,"elapsed_seconds":5.0}\n')
            with self.assertRaisesRegex(ValueError, 'Insufficient remaining'):
                launcher.request_resume()
            submit.assert_not_called()

    def test_transfers_reuse_existing_verified_files_without_network(self):
        packet = self.root / 'checkpoint_expected.json'
        model = self.root / 'weights'
        model.mkdir()
        (model / 'config.json').write_bytes(b'abc')
        packet.write_text(json.dumps({'repo_id': 'Qwen/Qwen3.5-27B', 'revision': launcher.REVISION,
            'files': {'config.json': {'bytes': 3, 'sha256': 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'}}}))
        with patch.object(launcher, 'MODEL', model), patch('urllib.request.urlopen', side_effect=AssertionError):
            launcher.stage_weights()
            (model / 'config.json').write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'differs'):
                launcher.stage_weights()
            self.assertEqual((model / 'config.json').read_bytes(), b'bad')

    def test_zip_entrypoint_does_not_depend_on_checkout(self):
        app = Path(__file__).resolve().parents[1] / 'deliverables/week3_27b.pyz'
        import subprocess
        output = subprocess.check_output([sys.executable, '-I', str(app), 'inspect'], cwd=self.root, text=True)
        self.assertEqual(json.loads(output)['development_requests'], launcher.MODES)
