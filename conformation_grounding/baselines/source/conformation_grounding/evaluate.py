from __future__ import annotations

import argparse
import math
from collections import defaultdict

import numpy as np

from .io import ROOT, dump, load, read_jsonl, sha256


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


def macro(records, field):
    per_group = defaultdict(list)
    for record in records:
        per_group[record["sequence_group_id"]].append(float(record[field]))
    return float(np.mean([np.mean(values) for values in per_group.values()])) if per_group else None


def bootstrap_ci(records, field):
    groups = defaultdict(list)
    for row in records:
        groups[row["sequence_group_id"]].append(float(row[field]))
    means = np.array([np.mean(values) for values in groups.values()])
    if not len(means):
        return None
    if len(means) == 1:
        return [float(means[0]), float(means[0])]
    rng = np.random.default_rng(20261008)
    resampled = means[rng.integers(0, len(means), size=(2000, len(means)))].mean(axis=1)
    return np.quantile(resampled, [.025, .975]).tolist()


def evaluate(directory):
    config = load(directory / "run_config.json")
    request_lock_path = ROOT / config["request_set"] if config.get("request_set") else ROOT / "questions" / "requests.lock.json"
    if config.get("request_set") and sha256(request_lock_path) != config["request_set_sha256"]:
        raise ValueError("Custom request-set lock changed")
    request_lock = load(request_lock_path)
    for field in ("source_dataset_lock", "source_split_lock"):
        if request_lock.get(field+"_path") and sha256(ROOT/request_lock[field+"_path"])!=request_lock[field+"_sha256"]:
            raise ValueError("Custom request-set source lock changed: "+field)
    request_path = ROOT / request_lock["requests_path"] if config.get("request_set") else ROOT / "questions" / "pilot_requests.jsonl"
    if config["requests_sha256"] != sha256(request_path):
        raise ValueError("Dataset does not match run")
    dataset_lock = load(ROOT / "runs" / "pilot_v1" / "dataset.lock.json")
    for file, digest in dataset_lock["files"].items():
        if sha256(ROOT / file) != digest:
            raise ValueError(f"Locked dataset file changed: {file}")
    target_path = ROOT / request_lock["targets_path"] if config.get("request_set") else ROOT / "labels_private" / "request_targets.jsonl"
    if request_lock["targets_sha256"] != sha256(target_path):
        raise ValueError("Evaluator target checksum mismatch")
    tolerance = load(ROOT / "runs" / "pilot_v1" / "effective_config.json")["evidence_tolerance_angstrom"]
    targets = {row["request_id"]: row for row in read_jsonl(target_path)}
    requests = {row["request_id"]: row for row in read_jsonl(request_path)}
    responses = {}
    response_path = directory / "responses.jsonl"
    if response_path.exists():
        for response in read_jsonl(response_path):
            if response["request_id"] in responses:
                raise ValueError("Duplicate response request_id")
            responses[response["request_id"]] = response
    scored = []
    predictions = {}
    for request_id in config["selected_request_ids"]:
        target = targets[request_id]
        response = responses.get(request_id)
        if response and response["prompt_sha256"] != requests[request_id]["prompt_sha256"]:
            raise ValueError("Response prompt hash mismatch")
        prediction = response.get("prediction") if response and not response.get("error") else None
        predictions[request_id] = prediction
        scored.append({**target, **score(prediction, target, tolerance)})
    by_variant = defaultdict(list)
    for row in scored:
        by_variant[row["variant"]].append(row)
    metrics = {}
    for variant, rows in by_variant.items():
        result = {"requests": len(rows), "sequence_groups": len({row["sequence_group_id"] for row in rows}),
                  "accuracy_macro_sequence": macro(rows, "correct"), "accuracy_ci95": bootstrap_ci(rows, "correct"),
                  "evidence_accuracy_macro_sequence": macro(rows, "evidence_correct"),
                  "technical_failure_rate": sum(row["technical_failure"] for row in rows) / len(rows),
                  "abstain_rate": sum(row["abstain"] for row in rows) / len(rows)}
        errors = [row["distance_error"] for row in rows if row["distance_error"] is not None]
        result["distance_mae_on_numeric_outputs"] = float(np.mean(errors)) if errors else None
        result["numeric_output_coverage"] = len(errors) / len(rows)
        if rows[0]["protocol"] == "single":
            questions = defaultdict(dict)
            for row in rows:
                questions[row["question_id"]][row["state"]] = row
            paired = []
            for states in questions.values():
                sample = next(iter(states.values()))
                paired.append({"sequence_group_id": sample["sequence_group_id"],
                    "correct": len(states) == 2 and all(row["correct"] for row in states.values()),
                    "evidence_correct": len(states) == 2 and all(row["evidence_correct"] for row in states.values()),
                    "changed": len(states) == 2 and states["A"]["answer"] != states["B"]["answer"]})
            result.update({"paired_questions": len(paired), "pair_acc": macro(paired, "correct"),
                           "pair_acc_ci95": bootstrap_ci(paired, "correct"),
                           "evidence_pair_acc": macro(paired, "evidence_correct"),
                           "changed_pair_acc": macro([row for row in paired if row["changed"]], "correct"),
                           "stable_pair_acc": macro([row for row in paired if not row["changed"]], "correct")})
        else:
            result["triplet_acc"] = result["accuracy_macro_sequence"]
        metrics[variant] = result
    # Fixed denominators: invalid or missing outputs are inconsistent, never dropped.
    index = {(row["question_id"], row["variant"], row["state"]): row for row in scored}
    consistency = {}
    for variant in ("se3", "renumber"):
        indicators, joint = [], []
        for row in by_variant.get(variant, []):
            base = index.get((row["question_id"], "coordinates", row["state"]))
            if base is None:
                continue
            a, b = predictions[base["request_id"]], predictions[row["request_id"]]
            valid = (not base["technical_failure"] and not row["technical_failure"]
                     and not base["abstain"] and not row["abstain"])
            indicators.append(valid and a.get("answer") == b.get("answer"))
            joint.append(base["correct"] and row["correct"])
        consistency[variant] = {"matched_requests": len(indicators),
            "answer_consistency": float(np.mean(indicators)) if indicators else None,
            "both_correct": float(np.mean(joint)) if joint else None}
    indicators = []
    for row in by_variant.get("dual_swapped", []):
        base = index.get((row["question_id"], "dual", "AB"))
        if base is None:
            continue
        a, b = predictions[base["request_id"]], predictions[row["request_id"]]
        valid = (not base["technical_failure"] and not row["technical_failure"]
                 and not base["abstain"] and not row["abstain"])
        reverse = {"gained": "lost", "lost": "gained", "retained": "retained", "absent": "absent"}
        indicators.append(valid and a.get("answer_A") == b.get("answer_B")
                          and a.get("answer_B") == b.get("answer_A")
                          and reverse.get(a.get("change")) == b.get("change"))
    consistency["A_B_swap"] = {"matched_requests": len(indicators),
                               "answer_consistency": float(np.mean(indicators)) if indicators else None}
    summary = {"run_name": config["name"], "backend": config["backend"],
               "is_language_model": config["backend"].startswith(("hf", "http")) or config["backend"]=="prot2chat",
               "denominator": "all selected requests, including missing outputs and technical failures",
               "aggregation": "macro over exact sequence groups; not family-isolated statistical inference",
               "metrics": metrics, "consistency": consistency,
               "selected_requests": len(scored), "received_responses": len(responses),
               "elapsed_seconds": sum(row.get("elapsed_seconds", 0) for row in responses.values()),
               "responses_sha256": sha256(response_path) if response_path.exists() else None}
    dump(directory / "metrics.json", summary)
    export_source = directory / "response_export.source.json"
    if export_source.exists():
        provenance = load(export_source)
        if provenance["local_prediction_records_sha256"] != sha256(response_path):
            raise ValueError("Imported prediction record checksum mismatch")
        summary["elapsed_seconds"] = provenance["raw_elapsed_seconds"]
        summary["response_storage"] = "lossless prediction-only derivative; remote original raw text retained"
        summary["remote_raw_responses_sha256"] = provenance["remote_raw_responses_sha256"]
        dump(directory / "metrics.json", summary)
    dump(directory / "scored.json", scored)
    print(config["name"], {name: round(value["accuracy_macro_sequence"], 4) for name, value in metrics.items()})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    evaluate(ROOT / "runs" / "pilot_v1" / args.run)


if __name__ == "__main__":
    main()
