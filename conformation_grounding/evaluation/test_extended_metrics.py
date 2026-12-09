"""Hand-calculated cases for the supplementary statistical estimands."""
import unittest
from extended_metrics import classification, calibration, hierarchy


class MetricsTests(unittest.TestCase):
    def test_invalid_prediction_remains_a_false_negative(self):
        rows=[dict(group='g1',truth='a',prediction='a'),dict(group='g1',truth='a',prediction=None),
              dict(group='g2',truth='b',prediction='a'),dict(group='g2',truth='b',prediction='b')]
        s=classification(rows,['a','b'])
        self.assertEqual(s['confusion'],[[1,0,1],[1,1,0]])
        self.assertEqual(s['invalid_or_abstained'],1)
        self.assertEqual(s['metrics']['accuracy']['value'],.5)
        self.assertEqual(s['metrics']['balanced_accuracy']['value'],.5)
        self.assertAlmostEqual(s['metrics']['macro_f1']['value'],(1/2+2/3)/2)

    def test_calibration_keeps_ties_and_full_coverage_denominator(self):
        rows=[dict(confidence=.8,correct=True),dict(confidence=.8,correct=False),dict(confidence=.2,correct=False)]
        s=calibration(rows,4)
        self.assertAlmostEqual(s['brier'],(.04+.64+.04)/3)
        self.assertEqual(len(s['risk_coverage']),2)
        self.assertEqual(s['risk_coverage'][0]['coverage'],.5)
        self.assertEqual(s['risk_coverage'][0]['risk'],.5)
        self.assertEqual(s['risk_coverage'][-1]['coverage'],.75)

    def test_family_and_pair_weighting(self):
        rows=[dict(group='a',pair_id='p1',correct=True)]*10
        rows += [dict(group='a',pair_id='p2',correct=False),dict(group='b',pair_id='p3',correct=False)]
        s=hierarchy(rows,'correct')
        self.assertAlmostEqual(s['micro'],10/12)
        self.assertEqual(s['macro'],.25)


if __name__=='__main__':unittest.main()
