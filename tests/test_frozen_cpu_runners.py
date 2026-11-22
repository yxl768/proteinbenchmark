import hashlib
import unittest
from pathlib import Path

from cluster import frozen_cpu_runners


class FrozenCpuRunnerTests(unittest.TestCase):
    def test_generated_runners_match_packet_digests_and_checked_in_entries(self):
        expected = {
            "remaining_qa_cpu_20261111.py": "2ad84d878d06ce58c2a788cb301830da45a9f3080b798ccd9c578e4046f980bb",
            "atcase_qa_cpu_20261113.py": "36ec25118ef16f39d22462a9176b6e6d3f4e76778b0ac616ccd21aad6462c321",
            "aperture_distance_cpu_20261116.py": "269ce91d76d5d2849e5f2d244cca7791f5fb4feb12e58fc8a2c31649a0bee7f7",
            "week8_cpu_20261110.py": "532cb42797f27696ba4f3e7e9648b785f82473930debc34d172283b118ce55d6",
        }
        sources = frozen_cpu_runners.frozen_sources()
        self.assertEqual(sources.keys(), expected.keys())
        source_dir = Path(frozen_cpu_runners.__file__).parent
        for name, digest in expected.items():
            with self.subTest(runner=name):
                self.assertEqual(hashlib.sha256(sources[name]).hexdigest(), digest)
                self.assertEqual(sources[name], (source_dir / name).read_bytes())
