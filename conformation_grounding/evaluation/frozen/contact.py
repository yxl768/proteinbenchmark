import json, math, re, copy
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

def evidence_ok(prediction, target, tolerance):
    evidence = prediction.get("evidence")
    if not isinstance(evidence, dict):
        return False
    atoms = evidence.get("atom_pair")
    if (not isinstance(atoms, list) or len(atoms) != 2 or not all(isinstance(atom, str) for atom in atoms)
        or set(atoms) != set(target["atom_pair"])):
        return False
    fields = ("distance_angstrom",) if target["protocol"] == "single" else (
        "distance_A_angstrom", "distance_B_angstrom", "delta_distance_angstrom")
    for field in fields:
        value, truth = evidence.get(field), target[field]
        if not numeric(value) or abs(value - truth) > tolerance:
            return False
    if target["protocol"] == "dual":
        if abs(evidence["delta_distance_angstrom"] - (evidence["distance_B_angstrom"] - evidence["distance_A_angstrom"])) > tolerance:
            return False
        for state in ("A", "B"):
            implied = "contact" if evidence[f"distance_{state}_angstrom"] < 8.0 else "no_contact"
            if prediction[f"answer_{state}"] != implied:
                return False
    else:
        implied = "contact" if evidence["distance_angstrom"] < 8.0 else "no_contact"
        if prediction["answer"] != implied:
            return False
    return True

def score(prediction, target, tolerance):
    result = {"correct": False, "evidence_correct": False, "technical_failure": False,
              "abstain": False, "distance_error": None}
    if not isinstance(prediction, dict) or not isinstance(prediction.get("abstain"), bool):
        result["technical_failure"] = True
        return result
    confidence = prediction.get("confidence")
    if not numeric(confidence) or not 0 <= confidence <= 1:
        result["technical_failure"] = True
        return result
    if prediction["abstain"]:
        result["abstain"] = True
        # Missing-evidence success requires abstention and no invented classification/distance.
        if target["expected_abstain"]:
            evidence = prediction.get("evidence", {})
            result["correct"] = (prediction.get("answer") is None and isinstance(evidence, dict)
                                   and evidence.get("distance_angstrom") is None)
        return result
    if target["protocol"] == "single":
        if prediction.get("answer") not in ("contact", "no_contact"):
            result["technical_failure"] = True
            return result
        result["correct"] = prediction["answer"] == target["answer"] and not target["expected_abstain"]
    else:
        if (prediction.get("answer_A") not in ("contact", "no_contact")
            or prediction.get("answer_B") not in ("contact", "no_contact")
            or prediction.get("change") not in ("gained", "lost", "retained", "absent")):
            result["technical_failure"] = True
            return result
        result["correct"] = all(prediction[field] == target[field] for field in ("answer_A", "answer_B", "change"))
    if not target["expected_abstain"]:
        result["evidence_correct"] = result["correct"] and evidence_ok(prediction, target, tolerance)
        evidence = prediction.get("evidence", {})
        if isinstance(evidence, dict):
            field = "distance_angstrom" if target["protocol"] == "single" else "distance_A_angstrom"
            if numeric(evidence.get(field)):
                result["distance_error"] = abs(evidence[field] - target[field])
    return result
