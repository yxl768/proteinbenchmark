"""Reject corrupt transfers and falsely completed runs before publishing scores."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile, ZIP_DEFLATED
from conformation_grounding.io import ROOT, sha256
from conformation_grounding.week3_import import import_results


class Week3ImportTests(unittest.TestCase):
    def fixture(self, root, mutation=None):
        source = ROOT / 'review/week3_20261026/local_execution'
        with ZipFile(source / 'results.zip') as z:
            files = {name: z.read(name) for name in z.namelist()}
        if mutation:
            mutation(files)
        archive = root / 'transfer.zip'
        with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
            for name, content in files.items():
                z.writestr(name, content)
        meta = json.loads((source / 'results.manifest.json').read_text())
        meta.update(archive_sha256=sha256(archive), bytes=archive.stat().st_size,
                    files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
        manifest = root / 'manifest.json'
        manifest.write_text(json.dumps(meta))
        return archive, manifest

    def rejected(self, mutation=None, wrong_digest=False):
        with tempfile.TemporaryDirectory(dir=ROOT / 'review') as d:
            root = Path(d)
            archive, manifest = self.fixture(root, mutation)
            with self.assertRaises(ValueError):
                import_results(archive, manifest, '0'*64 if wrong_digest else sha256(archive), root / 'scored')
            self.assertFalse((root / 'scored').exists())

    def test_corrupt_transfer_rejected(self):
        self.rejected(wrong_digest=True)

    def test_duplicate_record_rejected_even_with_new_archive_digest(self):
        def mutate(files):
            name = next(k for k in files if k.endswith('/responses.jsonl'))
            files[name] += files[name].splitlines(keepends=True)[0]
        self.rejected(mutate)

    def test_claimed_completion_with_missing_record_rejected(self):
        def mutate(files):
            name = next(k for k in files if k.endswith('/responses.jsonl'))
            files[name] = b''.join(files[name].splitlines(keepends=True)[1:])
        self.rejected(mutate)

    def test_heldout_routing_rejected(self):
        def mutate(files):
            name = next(k for k in files if k.endswith('/run_config.json'))
            config = json.loads(files[name]); config['pool'] = 'main_heldout'
            files[name] = json.dumps(config).encode()
        self.rejected(mutate)

    def test_valid_export_recomputes_original_conditions(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'review') as d:
            root = Path(d); archive, manifest = self.fixture(root)
            report = import_results(archive, manifest, sha256(archive), root / 'scored')
            self.assertEqual(report['geometry']['contact/coordinates']['accuracy'], 1.0)
            self.assertIsNone(report['geometry']['contact/sequence_only']['accuracy'])
            self.assertEqual(report['geometry']['contact/sequence_only']['refusal_protocol_accuracy'], 1.0)


if __name__ == '__main__':
    unittest.main()
