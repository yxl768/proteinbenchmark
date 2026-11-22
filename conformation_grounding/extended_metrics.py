"""Additional diagnostic metrics, kept separate from the original scorer output."""
from __future__ import annotations
import argparse
from collections import defaultdict
import math
import numpy as np
from .evaluate import evidence_ok, numeric
from .io import ROOT, dump, load, read_jsonl, sha256

def classification_metrics(truth, predicted, classes):
    matrix = np.zeros((len(classes), len(classes) + 1), dtype=int)
    for a, b in zip(truth, predicted):
        matrix[classes.index(a), classes.index(b) if b in classes else len(classes)] += 1
    recalls, f1s = [], []
    for i in range(len(classes)):
        tp, support = matrix[i, i], matrix[i].sum()
        fp = matrix[:, i].sum() - tp
        fn = support - tp
        if support: recalls.append(float(tp / support))
        f1s.append(float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.)
    return {"classes": classes, "confusion_with_invalid_column": matrix.tolist(),
            "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
            "macro_f1_fixed_classes": float(np.mean(f1s)),
            "accuracy": float(sum(a == b for a, b in zip(truth, predicted)) / len(truth)) if truth else None}

def calculate(run_directory):
    config = load(run_directory / "run_config.json")
    if config.get("request_set"):
        lock = load(ROOT / config["request_set"])
        request_path, target_path = ROOT / lock["requests_path"], ROOT / lock["targets_path"]
    else:
        request_path, target_path = ROOT / "questions/pilot_requests.jsonl", ROOT / "labels_private/request_targets.jsonl"
    if sha256(request_path) != config["requests_sha256"]: raise ValueError("Request checksum changed")
    targets = {r["request_id"]: r for r in read_jsonl(target_path)}
    response_path = run_directory / "responses.jsonl"
    responses = {r["request_id"]: r for r in read_jsonl(response_path)}
    requests = {r["request_id"]: r for r in read_jsonl(request_path)}
    groups = defaultdict(list)
    for key in config["selected_request_ids"]:
        response = responses.get(key, {})
        prediction = response.get("prediction") or {}
        if response.get("error"): prediction = {}
        target = targets[key]
        groups[target["variant"]].append((target, prediction, response))
    result = {"run_name": config["name"], "response_source_sha256": sha256(response_path),
              "status": "supplementary diagnostic metrics, not a replacement for fixed-denominator primary metrics",
              "confidence_interpretation": "assumes confidence is probability of the chosen binary answer; original prompt only specified 0..1, so calibration is exploratory",
              "sequence_separation_bins": {"medium": [6,23], "long": [24,None]},
              "evidence_tolerances_angstrom": [.25,.5,1.], "variants": {}}
    for variant, rows in groups.items():
        r = {"selected": len(rows), "received": sum(bool(x[2]) for x in rows)}
        valid = [(t,p,z) for t,p,z in rows if not t["expected_abstain"]]
        binary = rows[0][0]["protocol"] == "single"
        if binary and valid:
            y = [t["answer"] for t,p,z in valid]
            pred = [None if p.get("abstain") else p.get("answer") for t,p,z in valid]
            r["binary_micro"] = classification_metrics(y, pred, ["contact", "no_contact"])
            per_sequence = defaultdict(list)
            for target,prediction,_ in valid: per_sequence[target["sequence_group_id"]].append((target,prediction))
            sequence_stats = [classification_metrics([t["answer"] for t,p in members],
                   [None if p.get("abstain") else p.get("answer") for t,p in members], ["contact","no_contact"])
                   for members in per_sequence.values()]
            r["balanced_accuracy_macro_sequence"] = float(np.mean([s["balanced_accuracy"] for s in sequence_stats]))
            r["macro_f1_macro_sequence"] = float(np.mean([s["macro_f1_fixed_classes"] for s in sequence_stats]))
            pairs, true_pairs = defaultdict(dict), defaultdict(dict)
            for target,prediction,_ in valid:
                pairs[target["question_id"]][target["state"]] = prediction
                true_pairs[target["question_id"]][target["state"]] = target["answer"]
            change_y, change_p = [], []
            labels = {(False,True):"gained",(True,False):"lost",(True,True):"retained",(False,False):"absent"}
            for key, states in pairs.items():
                actual = true_pairs[key]
                if set(actual) != {"A", "B"}: continue
                change_y.append(labels[(actual["A"] == "contact", actual["B"] == "contact")])
                a,b = states.get("A",{}), states.get("B",{})
                change_p.append(labels[(a["answer"] == "contact",b["answer"] == "contact")]
                    if all(x.get("answer") in ("contact","no_contact") and not x.get("abstain") for x in (a,b)) else None)
            r["implied_four_class_change_micro"] = classification_metrics(change_y,change_p,["gained","lost","retained","absent"])
            calibration = []
            for target,prediction,_ in valid:
                if prediction.get("answer") in ("contact","no_contact") and not prediction.get("abstain") and numeric(prediction.get("confidence")):
                    c = prediction["confidence"]
                    if 0 <= c <= 1:
                        probability = c if prediction["answer"] == "contact" else 1-c
                        calibration.append((c, prediction["answer"] == target["answer"], (probability-int(target["answer"] == "contact"))**2))
            r["valid_answer_coverage"] = len(calibration)/len(valid)
            r["brier_on_valid_answers"] = float(np.mean([x[2] for x in calibration])) if calibration else None
            calibration.sort(key=lambda x:-x[0])
            r["coverage_risk_curve"] = [{"coverage_over_all_selected": n/len(valid),
                "risk_on_answered_prefix": 1-float(np.mean([x[1] for x in calibration[:n]]))}
                for n in sorted({max(1,int(len(calibration)*fraction)) for fraction in (.1,.25,.5,.75,1.)})] if calibration else []
            r["separation_accuracy_micro"] = {}
            for name,lo,hi in (("medium",6,23),("long",24,10**9)):
                subset = [(t,p) for t,p,_ in valid if lo <= abs(int(t["atom_pair"][1].split(":")[-2])-int(t["atom_pair"][0].split(":")[-2])) <= hi]
                r["separation_accuracy_micro"][name] = {"requests":len(subset), "accuracy":float(np.mean([p.get("answer") == t["answer"] and not p.get("abstain") for t,p in subset])) if subset else None}
        fields = ["distance_angstrom"] if binary else ["distance_A_angstrom","distance_B_angstrom","delta_distance_angstrom"]
        r["numeric_fields"] = {}
        for field in fields:
            errors = [abs(p.get("evidence",{}).get(field)-t[field]) for t,p,_ in valid
                      if isinstance(p.get("evidence"),dict) and numeric(p["evidence"].get(field))]
            r["numeric_fields"][field] = {"coverage":len(errors)/len(valid) if valid else None,
                 "mae_on_numeric":float(np.mean(errors)) if errors else None}
        r["evidence_tolerance_joint_success"] = {str(tolerance):float(np.mean([
            ((p.get("answer") == t.get("answer")) if binary else all(p.get(f)==t[f] for f in ("answer_A","answer_B","change")))
            and not p.get("abstain",True) and evidence_ok(p,t,tolerance) for t,p,_ in valid])) if valid else None
            for tolerance in result["evidence_tolerances_angstrom"]}
        r["atom_reference_valid_rate"] = float(np.mean([isinstance(p.get("evidence"),dict) and isinstance(p["evidence"].get("atom_pair"),list)
            and len(p["evidence"]["atom_pair"]) == 2 and all(isinstance(x,str) for x in p["evidence"]["atom_pair"]) and set(p["evidence"]["atom_pair"]) == set(t["atom_pair"]) for t,p,_ in valid])) if valid else None
        r["total_model_calls"] = sum(z.get("usage",{}).get("model_calls",int(bool(z))) for _,_,z in rows)
        r["total_tool_calls"] = sum(z.get("usage",{}).get("tool_calls",0) for _,_,z in rows)
        r["token_totals"] = {field:sum(z.get("usage",{}).get(field,0) for _,_,z in rows) for field in ("input_tokens","output_tokens")}
        result["variants"][variant] = r
    dump(run_directory / "metrics_extended.json",result)
    return result

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--run",required=True); args=parser.parse_args()
    result=calculate(ROOT / "runs/pilot_v1" / args.run)
    print(result["run_name"], list(result["variants"]))
if __name__ == "__main__": main()
