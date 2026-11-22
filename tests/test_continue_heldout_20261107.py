import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from cluster import continue_heldout_20261107 as runner


class HeldoutContinuationTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(runner.os.environ, {'USER':'test'})
        env.start(); self.addCleanup(env.stop)

    def test_pending_same_track_prevents_duplicate(self):
        with patch.object(runner, 'command', return_value='42|pb_native_heldout_20261107'):
            with self.assertRaisesRegex(ValueError, 'active or pending'):
                runner.require_idle('native')

    def test_other_track_and_current_allocation_are_allowed(self):
        with patch.object(runner, 'command', return_value='42|pb_native_heldout_20261107\n43|pb_strong_continue_20261107'), patch.dict(runner.os.environ, {'SLURM_JOB_ID':'42'}):
            runner.require_idle('native')

    def test_runtime_errors_stop_further_expansion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'responses.jsonl').write_text(json.dumps({'error':{'type':'RuntimeError','message':'device mismatch'}})+'\n')
            with self.assertRaisesRegex(ValueError, 'device mismatch'):
                runner.stop_on_runtime_failure(path)

    def test_observed_format_failures_are_retained_and_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            content = json.dumps({'error':{'type':'JSONDecodeError','message':'invalid JSON'}})+'\n'
            (path/'responses.jsonl').write_text(content)
            runner.stop_on_runtime_failure(path)
            self.assertEqual((path/'responses.jsonl').read_text(), content)

    def test_tracks_exclude_completed_legacy_and_duplicate_development(self):
        self.assertEqual(runner.TRACKS['native']['runs'], ('prot2chat_heldout_native', 'prot2chat_heldout_sequence', 'prot2chat_heldout_controls'))
        self.assertEqual(runner.TRACKS['strong']['runs'], ('qwen35_27b_heldout_diagnostic',))

    def test_backfill_shortening_uses_actual_time_limit(self):
        self.assertEqual(runner.scheduled_seconds('JobId=42 TimeLimit=01:00:00 TimeMin=01:00:00', 200), 3600)

    def test_scheduler_cannot_expand_requested_budget(self):
        self.assertEqual(runner.scheduled_seconds('TimeLimit=1-00:00:00', 200), 12000)

    def test_missing_or_unbounded_scheduler_limit_is_rejected(self):
        for value in ('TimeLimit=UNLIMITED', 'RunTime=00:01:00', 'TimeLimit=00:03:00'):
            with self.assertRaises(ValueError):
                runner.scheduled_seconds(value, 200)


if __name__ == '__main__':
    unittest.main()
