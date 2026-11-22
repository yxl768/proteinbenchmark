import copy
import math
import unittest

import numpy as np

from conformation_grounding.week2_interface import (
    PROTOCOL, assess_atoms, classify_independent, classify_primary, expected_atoms,
    independent_operations, minimum_numpy, minimum_scalar, operations,
    scalar_transform, symmetric_measure, transformed_chains, validate_pair,
)


def atom(name, xyz=(0., 0., 0.), occupancy=1., alt=".", element="C"):
    return {"name": name, "xyz": xyz, "occupancy": occupancy, "alt": alt, "element": element}


def synthetic_chain(points):
    return {"sequence": "A"*len(points), "chemical_sequence": ["ALA"]*len(points), "topology": [],
            "residues": {pos: {"CA": {"names": ["CA"], "primary": [xyz], "independent": [xyz]}} for pos, xyz in points.items()}}


class Week2InterfaceTests(unittest.TestCase):
    def test_all_four_labels_and_exact_cutoff(self):
        protocol = PROTOCOL["heavy"]
        for a, b, label in [(3., 6., "lost"), (6., 3., "gained"), (3., 3., "retained"), (6., 6., "absent")]:
            self.assertEqual(classify_primary(a, b, protocol), (label, "eligible"))
            self.assertEqual(classify_independent(a, b, protocol), (label, "eligible"))
        self.assertEqual(classify_primary(4.5, 4.5, protocol), ("absent", "quarantined_threshold_buffer"))

    def test_buffers_and_stable_policy_are_task_specific(self):
        for metric, values in [("CA", [7.5, 7.6, 8., 8.4, 8.5]), ("heavy", [4., 4.1, 4.5, 4.9, 5.])]:
            for value in values:
                a = classify_primary(value, value, PROTOCOL[metric]); b = classify_independent(value, value, PROTOCOL[metric])
                self.assertEqual(a, b)
                self.assertEqual(a[1], "eligible" if value in (values[0], values[-1]) else "quarantined_threshold_buffer")
        self.assertEqual(classify_primary(3., 3.5, PROTOCOL["heavy"])[1], "eligible")
        self.assertEqual(classify_primary(2.9, 3.5, PROTOCOL["heavy"])[1], "provisional_outside_stable_control_policy")
        self.assertEqual(classify_primary(11., 11., PROTOCOL["heavy"])[1], "provisional_outside_stable_control_policy")

    def test_missing_sidechain_not_reduced_to_common_atoms(self):
        complete = [atom(name) for name in expected_atoms("LYS")]
        self.assertEqual(assess_atoms(complete, expected_atoms("LYS"))[0], [])
        incomplete = [a for a in complete if a["name"] != "NZ"]
        self.assertIn("missing_required_heavy_atom", assess_atoms(incomplete, expected_atoms("LYS"))[0])
        self.assertIn("missing_required_heavy_atom", assess_atoms(complete, expected_atoms("LYS", last=True))[0])
        self.assertNotIn("OXT", expected_atoms("LYS"))

    def test_altloc_partial_duplicate_unexpected_and_nonfinite_quarantined(self):
        for rows, reason in [([atom("CA", alt="A")], "alternative_conformation"),
                            ([atom("CA", occupancy=.9)], "partial_occupancy"),
                            ([atom("CA", occupancy=math.nan)], "partial_occupancy"),
                            ([atom("CA", occupancy=1.01)], "partial_occupancy"),
                            ([atom("CA"), atom("CA")], "duplicate_atom"),
                            ([atom("CA"), atom("XX")], "unexpected_heavy_atom"),
                            ([atom("CA", xyz=(math.nan, 0., 0.))], "nonfinite_coordinate")]:
            self.assertIn(reason, assess_atoms(rows, {"CA"})[0])
        self.assertEqual(assess_atoms([atom("CA"), atom("H", element="H")], {"CA"})[0], [])

    def test_assembly_expression_and_noncommutative_composition(self):
        self.assertEqual(operations("(1-2)(3,4)"), [("1", "3"), ("1", "4"), ("2", "3"), ("2", "4")])
        doc = {"_pdbx_struct_oper_list.id": ["1", "2"], "_pdbx_struct_assembly_gen.assembly_id": ["1"],
               "_pdbx_struct_assembly_gen.oper_expression": ["(1)(2)"], "_pdbx_struct_assembly_gen.asym_id_list": ["A"]}
        rotate = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        for i in range(3):
            for j in range(3): doc[f"_pdbx_struct_oper_list.matrix[{i+1}][{j+1}]"] = [str(rotate[i][j]), str(int(i == j))]
            doc[f"_pdbx_struct_oper_list.vector[{i+1}]"] = ["0", str(2*int(i == 0))]
        _, matrix, vector = independent_operations(doc, "1", "A")[0]
        self.assertEqual(scalar_transform([1, 0, 0], matrix, vector), (0., 3., 0.))
        with self.assertRaisesRegex(ValueError, "no explicit"): independent_operations(doc, "2", "A")

    def test_reflection_is_not_a_biological_assembly_rotation(self):
        doc = {"_pdbx_struct_oper_list.id": ["1"], "_pdbx_struct_assembly_gen.assembly_id": ["1"],
               "_pdbx_struct_assembly_gen.oper_expression": ["1"], "_pdbx_struct_assembly_gen.asym_id_list": ["A"]}
        for i in range(3):
            for j in range(3): doc[f"_pdbx_struct_oper_list.matrix[{i+1}][{j+1}]"] = [str(int(i == j)*(-1 if i == 0 else 1))]
            doc[f"_pdbx_struct_oper_list.vector[{i+1}]"] = ["0"]
        with self.assertRaisesRegex(ValueError, "improper"): independent_operations(doc, "1", "A")

    def test_homodimer_chain_swap_never_fabricates_change(self):
        a = synthetic_chain({1: [0., 0., 0.], 2: [0., 1., 0.]})
        b = synthetic_chain({1: [6., 0., 0.], 2: [9., 1., 0.]})
        before = symmetric_measure([a, b], 1, 2, "CA")[0]
        after = symmetric_measure([b, a], 1, 2, "CA")[0]
        self.assertEqual(before, after)
        self.assertEqual(classify_primary(before, after, PROTOCOL["CA"])[0], "retained")
        self.assertNotEqual(math.dist([0., 0., 0.], [9., 1., 0.]), math.dist([0., 1., 0.], [6., 0., 0.]))

    def test_whole_complex_rotation_and_translation_preserve_distance(self):
        chains = [synthetic_chain({1: [1., 2., 3.]}), synthetic_chain({1: [-4., 5., 1.]})]
        before = symmetric_measure(chains, 1, 1, "CA")[0]
        after = symmetric_measure(transformed_chains(chains), 1, 1, "CA")[0]
        self.assertAlmostEqual(before, after, places=12)

    def test_minimum_heavy_distance_not_CA_distance(self):
        first, second = [[0., 0., 0.], [5., 1., 0.]], [[10., 0., 0.], [8., 1., 0.]]
        self.assertEqual(minimum_numpy(first, second), (3., [1, 1]))
        self.assertEqual(minimum_scalar(first, second), (3., [1, 1]))

    def test_invalid_distances_and_protocol_fail_closed(self):
        for function in (classify_primary, classify_independent):
            for value in (math.nan, math.inf, -1.):
                with self.assertRaisesRegex(ValueError, "invalid distance"): function(value, 1., PROTOCOL["CA"])
            for change in ({"clear_contact_max": 9.}, {"cutoff": math.nan}, {"stable_delta_max": -1.}):
                with self.assertRaisesRegex(ValueError, "invalid protocol"): function(3., 3., dict(PROTOCOL["CA"], **change))

    def test_empty_malformed_nonfinite_atoms_fail_closed(self):
        for function in (minimum_numpy, minimum_scalar):
            for points in ([], [[1., 2.]], [[1., math.nan, 2.]]):
                with self.assertRaises(ValueError): function(points, [[0., 0., 0.]])

    def test_partner_sequence_topology_and_stoichiometry_rejected(self):
        a = synthetic_chain({1: [0., 0., 0.]}); state = {"A1": a, "A2": copy.deepcopy(a)}
        self.assertEqual(validate_pair([state, copy.deepcopy(state)]), 1)
        bad = copy.deepcopy(state); bad["A2"]["sequence"] = "G"
        with self.assertRaisesRegex(ValueError, "sequence mismatch"): validate_pair([state, bad])
        bad = copy.deepcopy(state); bad["A2"]["topology"] = [(1, 2)]
        with self.assertRaisesRegex(ValueError, "topology"): validate_pair([state, bad])
        bad = copy.deepcopy(state); bad["B1"] = a
        with self.assertRaisesRegex(ValueError, "two-polymer"): validate_pair([state, bad])


if __name__ == "__main__":
    unittest.main()
