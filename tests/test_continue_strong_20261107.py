import unittest
from cluster.continue_strong_20261107 import allocation_seconds, gpu_count


class ContinuationBudgetTests(unittest.TestCase):
    def test_pending_reserves_requested_gpus_for_full_limit(self):
        self.assertEqual(allocation_seconds('PENDING', '0', '', 'gres/gpu:tesla=2', '200'), 24000)

    def test_running_reserves_full_limit_instead_of_elapsed(self):
        self.assertEqual(allocation_seconds('RUNNING', '30', 'gres/gpu=2,gres/gpu:tesla=2', '', '200'), 24000)

    def test_finished_charges_allocated_time_only(self):
        self.assertEqual(allocation_seconds('COMPLETED', '814', 'gres/gpu:tesla=2', '', '15'), 1628)

    def test_cpu_job_is_not_gpu_usage(self):
        self.assertEqual(allocation_seconds('RUNNING', '60', 'cpu=4,node=1', 'cpu=4', '30'), 0)

    def test_cancelled_before_start_costs_zero(self):
        self.assertEqual(allocation_seconds('CANCELLED', '0', '', 'gres/gpu=2', '200'), 0)

    def test_unbounded_active_gpu_job_is_rejected(self):
        with self.assertRaises(ValueError):
            allocation_seconds('RUNNING', '2', 'gres/gpu=2', '', 'UNLIMITED')

    def test_gpu_totals_do_not_double_count_typed_tres(self):
        self.assertEqual(gpu_count('gres/gpu=2,gres/gpu:tesla=2'), 2)


if __name__ == '__main__':
    unittest.main()
