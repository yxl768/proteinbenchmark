"""Reject changed checkpoint receipts, frozen inputs, and public answers."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from verify_9b_provenance import CONFIG, INPUT, OUTPUT, verify


BASE = Path(__file__).resolve().parents[1]


class Historical9BProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        paths = [INPUT, OUTPUT, 'results/responses/contact.jsonl', 'questions/contact.jsonl',
                 'data_manifest/historical_9b_20261210.json']
        paths += [p.relative_to(BASE) for p in (BASE / CONFIG).iterdir() if p.is_file()]
        for name in paths:
            dest = self.base / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE / name, dest)

    def test_original_chain(self):
        result = verify(self.base)
        self.assertEqual(result['exact_original_answer_matches'], 4012)
        self.assertEqual(result['weight_shards'], 4)
        self.assertEqual(result['checks_passed'], 44)

    def test_modified_weight_receipt_rejected(self):
        path = self.base / CONFIG / 'preflight.json'
        obj = json.loads(path.read_bytes())
        name = next(n for n in obj['checkpoint']['files'] if n.endswith('.safetensors'))
        obj['checkpoint']['files'][name]['sha256'] = '0' * 64
        path.write_text(json.dumps(obj), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'file_hashes'):
            verify(self.base)

    def test_changed_public_answer_rejected(self):
        path = self.base / 'results/responses/contact.jsonl'
        records = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
        row = next(r for r in records if r['model'] == 'Qwen3.5-9B BF16')
        row['response']['raw_response'] = 'changed after import'
        path.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'exact_original_matches'):
            verify(self.base)

    def test_changed_public_prompt_rejected(self):
        path = self.base / 'questions/contact.jsonl'
        records = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
        records[0]['prompt'] += '\nextra evidence'
        path.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'public_questions_match_frozen_inputs'):
            verify(self.base)

    def test_repacked_input_rejected(self):
        path = self.base / INPUT
        with path.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'file_hashes'):
            verify(self.base)


if __name__ == '__main__':
    unittest.main()
