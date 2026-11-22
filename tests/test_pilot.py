from __future__ import annotations

import copy
import json
import math
import unittest
from collections import defaultdict

import numpy as np

from conformation_grounding.baselines import constant, solve
from conformation_grounding.evaluate import score
from conformation_grounding.io import ROOT, load, read_jsonl, sha256
from conformation_grounding.prompts import format_prompt, parse_payload
from conformation_grounding.run import extract_json


class GeometryTests(unittest.TestCase):
    def payload(self):
        return {"task": "ca_contact", "sequence": "A" * 10, "query_atoms": ["chain_1:1:CA", "chain_1:7:CA"],
                "contact_cutoff_angstrom": 8., "coordinates": {"chain_1:1:CA": [0, 0, 0], "chain_1:7:CA": [3, 4, 0]}}

    def test_345_distance(self):
        result = solve(format_prompt(self.payload(), "single"))
        self.assertEqual(result["answer"], "contact")
        self.assertEqual(result["evidence"]["distance_angstrom"], 5.)

    def test_cutoff_is_strict(self):
        payload = self.payload()
        payload["coordinates"]["chain_1:7:CA"] = [8, 0, 0]
        self.assertEqual(solve(format_prompt(payload, "single"))["answer"], "no_contact")

    def test_missing_required_atom_abstains(self):
        payload = self.payload()
        payload["coordinates"].pop("chain_1:7:CA")
        prediction = solve(format_prompt(payload, "single"))
        self.assertTrue(prediction["abstain"])
        self.assertIsNone(prediction["evidence"]["distance_angstrom"])

    def test_reversed_atom_order(self):
        payload = self.payload()
        payload["query_atoms"].reverse()
        self.assertEqual(solve(format_prompt(payload, "single"))["evidence"]["distance_angstrom"], 5.)

    def test_se3_is_proper_rotation(self):
        rotation = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
        self.assertAlmostEqual(np.linalg.det(rotation), 1.)
        self.assertTrue(np.array_equal(rotation.T @ rotation, np.eye(3)))


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.target = {"protocol": "single", "answer": "contact", "expected_abstain": False,
                       "atom_pair": ["chain_1:1:CA", "chain_1:7:CA"], "distance_angstrom": 5.}
        self.prediction = {"answer": "contact", "evidence": {"atom_pair": self.target["atom_pair"], "distance_angstrom": 5.},
                           "confidence": .9, "abstain": False}

    def test_correct_option_wrong_evidence(self):
        self.prediction["evidence"]["distance_angstrom"] = 6.
        result = score(self.prediction, self.target, .5)
        self.assertTrue(result["correct"])
        self.assertFalse(result["evidence_correct"])

    def test_fabricated_atom_reference(self):
        self.prediction["evidence"]["atom_pair"] = ["chain_1:1:CA", "chain_1:9:CA"]
        self.assertFalse(score(self.prediction, self.target, .5)["evidence_correct"])

    def test_missing_output_stays_failure(self):
        result = score(None, self.target, .5)
        self.assertTrue(result["technical_failure"])
        self.assertFalse(result["correct"])

    def test_abstention_on_clear_case_is_not_correct(self):
        self.prediction["abstain"] = True
        self.assertFalse(score(self.prediction, self.target, .5)["correct"])

    def test_string_boolean_is_invalid(self):
        self.prediction["abstain"] = "false"
        self.assertTrue(score(self.prediction, self.target, .5)["technical_failure"])

    def test_unhashable_atom_list_does_not_crash(self):
        self.prediction["evidence"]["atom_pair"] = [{"atom": "CA"}, []]
        self.assertFalse(score(self.prediction, self.target, .5)["evidence_correct"])

    def test_nonfinite_distance_not_valid_evidence(self):
        self.prediction["evidence"]["distance_angstrom"] = math.nan
        self.assertFalse(score(self.prediction, self.target, .5)["evidence_correct"])

    def test_reject_nonfinite_json(self):
        with self.assertRaises(ValueError):
            extract_json('{"confidence": NaN}')

    def test_no_silent_json_repair(self):
        with self.assertRaises(ValueError):
            extract_json('Here is an answer: {"answer": "contact"}')


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.requests = read_jsonl(ROOT / "questions" / "pilot_requests.jsonl")
        cls.targets = {row["request_id"]: row for row in read_jsonl(ROOT / "labels_private" / "request_targets.jsonl")}

    def test_unique_ids_and_matching_targets(self):
        ids = [row["request_id"] for row in self.requests]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), set(self.targets))

    def test_sequence_prompts_are_identical(self):
        groups = defaultdict(list)
        for row in self.requests:
            if row["variant"] == "sequence_only":
                groups[row["question_id"]].append(row["prompt"])
        self.assertTrue(all(len(values) == 2 and values[0] == values[1] for values in groups.values()))

    def test_metadata_and_labels_not_model_visible(self):
        forbidden = {"pair_id", "question_id", "sequence_group_id", "pdb_id", "expected", "answer", "change", "source"}
        for row in self.requests:
            self.assertFalse(forbidden & set(parse_payload(row["prompt"])))
            self.assertNotIn(row["pair_id"], row["prompt"])

    def test_state_crops_have_same_atoms(self):
        groups = defaultdict(dict)
        for row in self.requests:
            if row["variant"] == "coordinates":
                groups[row["question_id"]][row["state"]] = set(parse_payload(row["prompt"])["coordinates"])
        self.assertTrue(all(states["A"] == states["B"] for states in groups.values()))

    def test_geometry_solves_every_supported_request(self):
        for row in self.requests:
            if row["variant"] == "sequence_only":
                continue
            result = score(solve(row["prompt"]), self.targets[row["request_id"]], .5)
            self.assertTrue(result["correct"], row["request_id"])
            if row["variant"] != "missing_atom":
                self.assertTrue(result["evidence_correct"], row["request_id"])

    def test_constants_never_solve_changed_pair(self):
        questions = defaultdict(list)
        for row in self.requests:
            if row["variant"] == "coordinates":
                questions[row["question_id"]].append(row)
        for rows in questions.values():
            targets = [self.targets[row["request_id"]] for row in rows]
            if targets[0]["answer"] == targets[1]["answer"]:
                continue
            for contact in (True, False):
                self.assertFalse(all(score(constant(row["prompt"], contact), self.targets[row["request_id"]], .5)["correct"] for row in rows))

    def test_locked_files_and_checksums(self):
        for path, digest in load(ROOT / "runs" / "pilot_v1" / "dataset.lock.json")["files"].items():
            self.assertEqual(sha256(ROOT / path), digest)
        for row in self.requests:
            import hashlib
            self.assertEqual(hashlib.sha256(row["prompt"].encode()).hexdigest(), row["prompt_sha256"])


if __name__ == "__main__":
    unittest.main()
