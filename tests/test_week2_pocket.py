import math
import unittest

import numpy as np

from conformation_grounding.week2_pocket import (
    classify, fit, free_primary, free_independent, grid_points, paired_mc, verify_masks,
)


class Week2PocketTests(unittest.TestCase):
    def test_identical_pair_keeps_sampling_uncertainty(self):
        mask = np.array([True, False]*500)
        r = paired_mc(mask, mask, 4.)
        self.assertEqual(r['delta_B_minus_A_angstrom3'], 0.)
        self.assertEqual(r['paired_standard_error_angstrom3'], 0.)
        self.assertLess(r['finite_sample_Hoeffding_interval_angstrom3'][0], 0)
        self.assertGreater(r['finite_sample_Hoeffding_interval_angstrom3'][1], 0)

    def test_paired_difference_swap_reverses_interval(self):
        a = np.array([True, False, False]*1000); b = np.array([True, True, False]*1000)
        x, y = paired_mc(a,b,6.), paired_mc(b,a,6.)
        self.assertAlmostEqual(x['delta_B_minus_A_angstrom3'], -y['delta_B_minus_A_angstrom3'])
        self.assertAlmostEqual(x['finite_sample_Hoeffding_interval_angstrom3'][0], -y['finite_sample_Hoeffding_interval_angstrom3'][1])

    def test_no_majority_vote_for_direction_conflict(self):
        status, label, why = classify([100.,99.,-1.],[98.,102.], 5.)
        self.assertEqual(status, 'quarantine'); self.assertIsNone(label)
        self.assertIn('METHOD_DIRECTION_CONFLICT',why)

    def test_uncertain_near_zero_not_forced_stable(self):
        self.assertEqual(classify([0.,0.,0.],[-6.,6.],5.)[0], 'quarantine')
        self.assertEqual(classify([0.,0.,0.],[-4.,4.],5.)[:2], ('accept','approximately_stable'))

    def test_changes_require_whole_numeric_envelope(self):
        self.assertEqual(classify([20.,21.,19.],[18.,22.],5.)[:2], ('accept','increased'))
        self.assertEqual(classify([-20.,-21.,-19.],[-22.,-18.],5.)[:2], ('accept','decreased'))
        self.assertEqual(classify([20.,21.,19.],[4.,22.],5.)[0], 'quarantine')

    def test_failed_independent_check_cannot_accept(self):
        self.assertEqual(classify([20.,21.],[18.,22.],5.,False)[0], 'quarantine')

    def test_two_geometry_implementations_and_scalar_agree(self):
        rng = np.random.default_rng(999)
        points = rng.normal(size=(1003,3))*6
        atoms = [(rng.normal(size=3)*3,e) for e in ('C','N','O','S')]
        a = free_primary(points,atoms,1.4)
        np.testing.assert_array_equal(a,free_independent(points,atoms,1.4))
        checked = verify_masks(points,atoms,1.4,a)
        self.assertEqual(checked['full_mask_mismatches'],0)
        self.assertEqual(checked['scalar_mismatches'],0)

    def test_exact_tangent_is_free(self):
        points = np.array([[1.7,0.,0.],[1.69999,0.,0.]])
        atoms = [(np.zeros(3),'C')]
        np.testing.assert_array_equal(free_primary(points,atoms,0.),[True,False])
        np.testing.assert_array_equal(free_independent(points,atoms,0.),[True,False])

    def test_joint_transform_preserves_masks_with_transformed_points(self):
        points = grid_points(np.zeros(3),4.,.75)
        r = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        atoms = [(np.array([.1,.2,.3]),'C')]; t = np.array([7.,8.,9.])
        np.testing.assert_array_equal(free_primary(points,atoms,1.4),
                                      free_primary(points@r+t,[(x@r+t,e) for x,e in atoms],1.4))

    def test_alignment_checks_independent_code_and_proper_rotation(self):
        x = np.array([[0.,0,0],[1.,0,0],[0,2.,0],[0,0,3.]])
        r = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        y = x@r+[4.,7.,-2.]
        rr,tt,error = fit(x,y)
        np.testing.assert_allclose(y@rr+tt,x,atol=1e-12)
        self.assertLess(error,1e-12)
        self.assertAlmostEqual(np.linalg.det(rr),1.)

    def test_alignment_rejects_collinear_anchors(self):
        x = np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]])
        with self.assertRaises(ValueError): fit(x,x)

    def test_alignment_rejects_moving_degeneracy_and_nonfinite(self):
        ref = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        moving = np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]])
        with self.assertRaises(ValueError): fit(ref,moving)
        moving[2,0] = math.nan
        with self.assertRaises(ValueError): fit(ref,moving)

    def test_invalid_numeric_evidence_fail_closed(self):
        for grid, interval, band in [([],[-1,1],5),([1],[],5),([1],[2,1],5),
                ([math.nan],[-1,1],5),([1],[-1,math.inf],5),([1],[-1,1],-1),
                ([1],[-1,1],math.nan)]:
            with self.assertRaises(ValueError): classify(grid,interval,band)

    def test_invalid_grid_parameters_fail_closed(self):
        for radius,spacing in [(0,1),(1,0),(math.nan,1),(1,math.inf)]:
            with self.assertRaises(ValueError): grid_points(np.zeros(3),radius,spacing)

    def test_invalid_mc_parameters_fail_closed(self):
        mask = np.array([True,False])
        with self.assertRaises(ValueError): paired_mc(mask,mask,-1)
        with self.assertRaises(ValueError): paired_mc(np.array([1,0]),mask,1)


if __name__ == '__main__': unittest.main()
