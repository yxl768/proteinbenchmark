import unittest

from conformation_grounding.week1_human_review import validate


class HumanReviewCompletenessTests(unittest.TestCase):
    def test_blank_is_pending_not_approved(self):
        result = validate([{"pair_id": "p1", "human_decision": ""}], ["p1"])
        self.assertEqual(result["pending"], 1)
        self.assertEqual(result["recorded_accept"], 0)

    def test_decision_without_source_identity_confirmation_is_incomplete(self):
        result = validate([{"pair_id": "p1", "human_decision": "接受"}], ["p1"])
        self.assertEqual(result["incomplete"], 1)
        self.assertEqual(result["recorded_accept"], 0)

    def test_complete_record_does_not_unlock_test(self):
        row = {"pair_id": "p1", "human_decision": "排除", "human_reviewer": "test reviewer",
               "reason": "test reason", "date": "2026-10-23", "evidence_sources": "test source",
               "reviewer_confirmation": "本人确认"}
        result = validate([row], ["p1"])
        self.assertEqual(result["recorded_exclude"], 1)
        self.assertFalse(result["formal_test_authorization_changed"])

    def test_duplicate_or_missing_pairs_rejected(self):
        with self.assertRaises(ValueError):
            validate([{"pair_id": "p1"}, {"pair_id": "p1"}], ["p1", "p2"])


if __name__ == "__main__":
    unittest.main()
