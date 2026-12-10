"""Check exact binomial endpoints and paired small-family coverage."""
import math
import unittest

from confirmation_precision import clopper_pearson, paired_interval


class ConfirmationPrecisionTests(unittest.TestCase):
    def test_binomial_closed_form_boundaries(self):
        for n in (1, 3, 7, 39):
            low, high = clopper_pearson(0, n)
            self.assertEqual(low, 0)
            self.assertAlmostEqual(high, 1 - .025 ** (1 / n))
            low, high = clopper_pearson(n, n)
            self.assertAlmostEqual(low, .025 ** (1 / n))
            self.assertEqual(high, 1)

    def test_no_families_has_no_interval(self):
        self.assertIsNone(paired_interval([])['ci95'])

    def test_all_ties_do_not_report_zero_width(self):
        result = paired_interval([(False, False)] * 3)
        bound = 1 - .0125 ** (1 / 3)
        self.assertEqual(result['difference_B_minus_A'], 0)
        self.assertAlmostEqual(result['ci95'][0], -bound)
        self.assertAlmostEqual(result['ci95'][1], bound)

    def test_reversing_conditions_negates_interval(self):
        pairs = [(False,True),(True,False),(False,True),(True,True)]
        x, y = paired_interval(pairs), paired_interval([(b,a) for a,b in pairs])
        self.assertAlmostEqual(x['difference_B_minus_A'], -y['difference_B_minus_A'])
        self.assertAlmostEqual(x['ci95'][0], -y['ci95'][1])
        self.assertAlmostEqual(x['ci95'][1], -y['ci95'][0])

    def test_multinomial_coverage_small_samples(self):
        for n in range(1, 6):
            intervals = {}
            for positive in range(n+1):
                for negative in range(n-positive+1):
                    pairs = [(False,True)]*positive+[(True,False)]*negative+[(False,False)]*(n-positive-negative)
                    intervals[positive,negative] = paired_interval(pairs)['ci95']
            for p_positive in (0.,.1,.25,.5,.75,.9,1.):
                for p_negative in (0.,.1,.25,.5,.75,.9,1.):
                    if p_positive+p_negative > 1:continue
                    p_tie = 1-p_positive-p_negative
                    truth = p_positive-p_negative
                    coverage = 0.
                    for (positive,negative),(lo,hi) in intervals.items():
                        if lo-1e-12 <= truth <= hi+1e-12:
                            tie=n-positive-negative
                            coverage += math.factorial(n)/(math.factorial(positive)*math.factorial(negative)*math.factorial(tie))*p_positive**positive*p_negative**negative*p_tie**tie
                    self.assertGreaterEqual(coverage+1e-12,.95,(n,p_positive,p_negative,coverage))


if __name__ == '__main__':
    unittest.main()
