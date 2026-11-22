import unittest

from conformation_grounding.week1_quality_followup import (
    b_outlier, b_statistics, high_confidence, local_flags, peptide_measurement, unique_atom)


def atom(xyz, occupancy=1, altloc='', b=20):
    return {'xyz': xyz, 'occupancy': occupancy, 'altloc': altloc, 'B': b}


class Week1QualityTests(unittest.TestCase):
    def test_cis_with_plausible_bond_not_break(self):
        first = {'CA': [atom([0, 1, 0])], 'C': [atom([0, 0, 0])]}
        second = {'N': [atom([1.33, 0, 0])], 'CA': [atom([1.33, 1, 0])]}
        self.assertEqual(peptide_measurement(first, second)['classification'], 'cis_range_C_N_plausible')

    def test_missing_or_alternate_atom_not_silently_selected(self):
        self.assertIsNone(unique_atom({'C': [atom([0, 0, 0], altloc='A')]}, 'C'))
        self.assertIsNone(unique_atom({'C': [atom([0, 0, 0]), atom([1, 0, 0])]}, 'C'))
        self.assertEqual(peptide_measurement({}, {})['classification'], 'unassessable_missing_or_ambiguous_C_N')

    def test_high_absolute_B_does_not_fail_operational_screen(self):
        self.assertTrue(high_confidence({'CA_B_above_80_context_only': [1]}))
        self.assertTrue(high_confidence({'CA_B_relative_outlier_sensitivity': [1]}))
        self.assertFalse(high_confidence({'CA_occupancy_below_0_8': [1]}))

    def test_relative_B_is_invariant_to_uniform_offset(self):
        values = list(range(20, 40)) + [100]
        first = b_outlier(100, b_statistics(values))
        second = b_outlier(200, b_statistics([v + 100 for v in values]))
        self.assertTrue(first['relative_outlier'])
        self.assertAlmostEqual(first['robust_z'], second['robust_z'])
        self.assertIsNone(b_outlier(20, b_statistics([20] * 5))['robust_z'])

    def test_low_occupancy_and_local_bond_flags_are_question_local(self):
        residue = {name: [atom([0, 0, 0])] for name in ('N', 'CA', 'C', 'O')}
        residue['CA'][0]['occupancy'] = .7
        flags = local_flags({5}, {5: residue}, {4: {'classification': 'C_N_outside_operational_range'}}, b_statistics([20, 21, 22]))
        self.assertEqual(flags['CA_occupancy_below_0_8'], [5])
        self.assertEqual(flags['adjacent_C_N_outside_range'], [4])
        self.assertFalse(high_confidence(flags))
        clean = local_flags({10}, {10: {n: [atom([0, 0, 0])] for n in ('N', 'CA', 'C', 'O')}}, {4: {'classification': 'C_N_outside_operational_range'}}, b_statistics([20, 21, 22]))
        self.assertTrue(high_confidence(clean))

    def test_neighbor_gap_and_unresolved_peptide_remain_explicit(self):
        residue = {name: [atom([0, 0, 0])] for name in ('N', 'CA', 'C', 'O')}
        flags = local_flags({5}, {3: residue, 5: residue, 6: residue},
                            {5: {'classification': 'C_N_plausible_omega_unassessable'}},
                            b_statistics([20, 21, 22]))
        self.assertEqual(flags['adjacent_residue_gap_sensitivity'], [4])
        self.assertEqual(flags['adjacent_peptide_unassessable_sensitivity'], [5])
        self.assertTrue(high_confidence(flags))  # endpoint screen is narrower than local-peptide screen


if __name__ == '__main__':
    unittest.main()
