import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cluster.watch_heldout_20261107 import parse_job, resume_minutes, run_inventory


class WatchTests(unittest.TestCase):
    def test_budget_counts_full_reservations(self):
        report = {'authorized_GPU_seconds': 108000, 'passed': True,
                  'total_GPU_seconds_actual_or_reserved': 91975}
        self.assertEqual(resume_minutes(report), 120)
        report['total_GPU_seconds_actual_or_reserved'] = 106799
        self.assertEqual(resume_minutes(report), 10)
        report['total_GPU_seconds_actual_or_reserved'] = 106801
        with self.assertRaises(ValueError):
            resume_minutes(report)

    def test_reject_wrong_authorization(self):
        with self.assertRaises(ValueError):
            resume_minutes({'authorized_GPU_seconds': 50328, 'passed': True,
                            'total_GPU_seconds_actual_or_reserved': 0})

    def test_exact_job_identity(self):
        self.assertEqual(parse_job('123|pb_native_heldout_20261107|PENDING|0:0|', '123', 'native')['state'], 'PENDING')
        for raw in ('124|pb_native_heldout_20261107|COMPLETED|0:0|',
                    '123|pb_strong_heldout_20261107|COMPLETED|0:0|', '',
                    '123|pb_native_x|COMPLETED|0:0|\n123|pb_native_x|COMPLETED|0:0|'):
            with self.assertRaises(ValueError):
                parse_job(raw, '123', 'native')

    def make_run(self, root, rows, marker=False):
        (root / 'packet.lock.json').write_text(json.dumps({'runs': {'test': {'request_ids': ['a', 'b']}}}))
        directory = root / 'runs/test'
        directory.mkdir(parents=True, exist_ok=True)
        response = directory / 'responses.jsonl'
        response.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        config = directory / 'run_config.json'; config.write_text('{}')
        if marker:
            (directory / 'completion.json').write_text(json.dumps({
                'completed': True, 'attempt_records': len(rows), 'selected_requests': 2,
                'responses_sha256': hashlib.sha256(response.read_bytes()).hexdigest(),
                'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest()}))

    def test_format_failures_are_attempts_and_are_not_retried(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            self.make_run(root, [{'request_id': 'a', 'error': {'type': 'JSONDecodeError', 'message': 'format'}},
                                 {'request_id': 'b', 'error': {'type': 'ValueError', 'message': 'unterminated_json_fence'}}], True)
            self.assertEqual(run_inventory(root, ['test']), {'expected': 2, 'attempted': 2, 'complete': True})

    def test_partial_not_complete(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); self.make_run(root, [{'request_id': 'a', 'error': None}])
            self.assertFalse(run_inventory(root, ['test'])['complete'])

    def test_runtime_error_or_duplicate_stops(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for rows in ([{'request_id': 'a', 'error': {'type': 'RuntimeError', 'message': 'OOM'}}],
                         [{'request_id': 'a', 'error': {'type': 'ValueError', 'message': 'Residue mapping changed'}}],
                         [{'request_id': 'a'}, {'request_id': 'a'}], [{'request_id': 'unexpected'}]):
                self.make_run(root, rows)
                with self.assertRaises(ValueError):
                    run_inventory(root, ['test'])

    def test_incomplete_marker_stops(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); self.make_run(root, [{'request_id': 'a'}], True)
            with self.assertRaises(ValueError):
                run_inventory(root, ['test'])


if __name__ == '__main__':
    unittest.main()
