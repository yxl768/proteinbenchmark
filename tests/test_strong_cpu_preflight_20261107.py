import unittest
from cluster.strong_cpu_preflight_20261107 import cpu_accelerator


class CpuCompatibilityTests(unittest.TestCase):
    def test_available_device_is_unchanged(self):
        device = object()
        self.assertIs(cpu_accelerator(lambda: device), device)

    def test_existing_none_is_unchanged(self):
        self.assertIsNone(cpu_accelerator(lambda: None))

    def test_only_known_absence_is_mapped_to_none(self):
        def absent():
            raise RuntimeError('Cannot access accelerator device when none is available.')
        self.assertIsNone(cpu_accelerator(absent))

    def test_unrelated_errors_are_preserved(self):
        for exception in (RuntimeError('driver failure'), ValueError('invalid device')):
            def failed():
                raise exception
            with self.subTest(error=exception), self.assertRaises(type(exception)):
                cpu_accelerator(failed)

    def test_arguments_reach_original(self):
        self.assertEqual(cpu_accelerator(lambda *a, **kw: (a, kw), 1, check_available=True),
                         ((1,), {'check_available': True}))


if __name__ == '__main__':
    unittest.main()
