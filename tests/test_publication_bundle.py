import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from conformation_grounding.publication_bundle import ISOLATION_WRAPPER, ROOT, permitted


class BundleIsolationTests(unittest.TestCase):
    def test_sensitive_and_external_locations_rejected(self):
        for path in (ROOT/'.aws/credentials', ROOT/'.venv/private.txt', ROOT.parent/'outside.json', ROOT/'resources/model/weights.bin'):
            self.assertFalse(permitted(path))

    def test_staged_input_allowed_original_input_denied(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'review', prefix='bundle_guard_test_') as directory:
            origin = Path(directory)
            stage = origin/'stage'; stage.mkdir()
            (origin/'original.txt').write_text('original')
            (stage/'input.txt').write_text('staged')
            (stage/'probe.py').write_text(
                "from pathlib import Path\n"
                "assert Path('input.txt').read_text() == 'staged'\n"
                "try:\n Path('../original.txt').read_text()\n"
                "except PermissionError:\n print('guard_passed')\n"
                "else:\n raise AssertionError('source leak')\n")
            process = subprocess.run([sys.executable, '-c', ISOLATION_WRAPPER, str(origin), str(stage), 'probe'],
                cwd=stage, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertIn('guard_passed', process.stdout)

    def test_network_denied(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'review', prefix='bundle_network_test_') as directory:
            origin = Path(directory); stage = origin/'stage'; stage.mkdir()
            (stage/'probe.py').write_text(
                "import socket\n"
                "try:\n socket.getaddrinfo('localhost', 80)\n"
                "except PermissionError:\n print('offline_passed')\n"
                "else:\n raise AssertionError('network leak')\n")
            process = subprocess.run([sys.executable, '-c', ISOLATION_WRAPPER, str(origin), str(stage), 'probe'],
                cwd=stage, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertIn('offline_passed', process.stdout)
