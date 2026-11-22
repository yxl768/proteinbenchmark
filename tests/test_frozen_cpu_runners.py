import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cluster import frozen_cpu_runners
from evaluation import frozen_sources as frozen_evaluation


class FrozenCpuRunnerTests(unittest.TestCase):
    def test_generated_runners_match_packet_digests(self):
        sources = frozen_cpu_runners.frozen_sources()
        expected = frozen_cpu_runners.FROZEN_SHA256
        self.assertEqual(sources.keys(), expected.keys())
        for name, digest in expected.items():
            with self.subTest(runner=name):
                self.assertEqual(hashlib.sha256(sources[name]).hexdigest(), digest)

    def test_export_is_repeatable_and_preserves_a_conflicting_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("sys.argv", ["frozen_cpu_runners", "--output", directory]):
                frozen_cpu_runners.main()
                frozen_cpu_runners.main()
                for name, digest in frozen_cpu_runners.FROZEN_SHA256.items():
                    self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)

                conflict = output / "atcase_qa_cpu_20261113.py"
                conflict.write_bytes(b"local edits")
                with self.assertRaisesRegex(ValueError, "Existing source differs"):
                    frozen_cpu_runners.main()
                self.assertEqual(conflict.read_bytes(), b"local edits")


class FrozenEvaluationSourceTests(unittest.TestCase):
    def test_restore_produces_valid_historical_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("sys.argv", ["frozen_sources", "--output", directory]):
                frozen_evaluation.main()
                frozen_evaluation.main()

            output = Path(directory)
            self.assertEqual({path.name for path in output.iterdir()}, set(frozen_evaluation.SOURCE_SPECS))
            for name, (_, expected) in frozen_evaluation.SOURCE_SPECS.items():
                with self.subTest(script=name):
                    body = (output / name).read_bytes()
                    self.assertEqual(hashlib.sha256(body).hexdigest(), expected)
                    compile(body, name, "exec")
