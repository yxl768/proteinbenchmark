"""Exploratory paired comparisons from complete, hash-routed scoring flags."""
from __future__ import annotations
import argparse
import base64
from collections import defaultdict
import hashlib
import json
import random
import numpy as np
from .io import ROOT, dump, load, read_jsonl, sha256


def routing_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def selected_requests(config):
    if config.get("request_set"):
        lock_path = ROOT/config["request_set"]
        if sha256(lock_path) != config["request_set_sha256"]: raise ValueError("Request lock changed")
        lock = load(lock_path)
        path = ROOT/lock["requests_path"]
    else:
        path = ROOT/"questions/pilot_requests.jsonl"
    if sha256(path) != config["requests_sha256"]: raise ValueError("Requests changed")
    rows = read_jsonl(path)
    if config["variants"] != "all": rows = [r for r in rows if r["variant"] in config["variants"].split(",")]
    if config.get("max_questions"):
        ids = sorted({r["question_id"] for r in rows}); random.Random(config["seed"]).shuffle(ids)
        keep = set(ids[:config["max_questions"]]); rows = [r for r in rows if r["question_id"] in keep]
    return rows


def bootstrap_difference(left, right, seed=20261008, replicates=10000):
    """Equal-weight clusters, reusing the same sampled clusters on both sides."""
    if len(left) != len(right) or not len(left): raise ValueError("Need nonempty matched clusters")
    difference = np.array(left, dtype=float) - np.array(right, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(difference), size=(replicates, len(difference)))
    samples = difference[draws].mean(1)
    return {"difference": float(difference.mean()), "ci95": np.quantile(samples, [.025, .975]).tolist(),
            "clusters": len(difference), "bootstrap_replicates": replicates, "seed": seed}


def load_scoring_flags(package_path):
    package = load(package_path)
    if package["schema"] != "scored_flag_export_v1": raise ValueError("Unknown scoring export")
    requests = selected_requests(package["config_without_ids"])
    if routing_digest([r["request_id"] for r in requests]) != package["request_ids_order_sha256"]:
        raise ValueError("Scoring flags do not match local request routing")
    if routing_digest([r["prompt_sha256"] for r in requests]) != package["prompt_hashes_order_sha256"]:
        raise ValueError("Scoring flags do not match local prompts")
    flags = base64.b64decode(package["flags_base64"], validate=True)
    if len(flags) != len(requests) or len(flags) != package["count"]: raise ValueError("Incomplete scoring export")
    if hashlib.sha256(flags).hexdigest() != package["flags_sha256"]: raise ValueError("Flag transport changed")
    if any(f > 15 for f in flags): raise ValueError("Unknown scoring flag bits")
    return package, requests, flags


def calculate(package_path):
    package, requests, flags = load_scoring_flags(package_path)
    lookup = {(r["question_id"], r["variant"], r["state"]): (r, f) for r, f in zip(requests, flags)}
    variants = {r["variant"] for r in requests}
    comparisons = []
    for left, right in (("coordinates", "sequence_only"), ("facts", "coordinates"),
                        ("se3", "coordinates"), ("renumber", "coordinates")):
        if not {left,right} <= variants: continue
        for name, bit, paired in (("single_accuracy", 0, False), ("pair_accuracy", 0, True),
                                  ("evidence_pair_accuracy", 1, True)):
            groups = defaultdict(list)
            questions = sorted({r["question_id"] for r in requests})
            for q in questions:
                # Only match selected requests, never filter on validity or model answer.
                if any((q,v,s) not in lookup for v in (left,right) for s in ("A","B")): continue
                group = lookup[(q,left,"A")][0]["sequence_group_id"]
                a = [bool(lookup[(q,left,s)][1] & (1<<bit)) for s in ("A","B")]
                b = [bool(lookup[(q,right,s)][1] & (1<<bit)) for s in ("A","B")]
                groups[group].append((int(all(a)), int(all(b))) if paired else (np.mean(a), np.mean(b)))
            keys = sorted(groups)
            lhs = [np.mean([x[0] for x in groups[k]]) for k in keys]
            rhs = [np.mean([x[1] for x in groups[k]]) for k in keys]
            comparisons.append({"left":left, "right":right, "metric":name,
                "matched_questions":sum(map(len,groups.values())), "left_macro_sequence":float(np.mean(lhs)),
                "right_macro_sequence":float(np.mean(rhs)), **bootstrap_difference(lhs,rhs)})
    output = {"run_name":package["config_without_ids"]["name"],
        "status":"exploratory paired diagnostics; not a preregistered formal test",
        "statistical_unit":"complete sequence groups, not certified independent evolutionary families",
        "source_export_sha256":sha256(package_path), "source_scored_sha256":package["scored_sha256"],
        "source_raw_response_sha256":package["raw_response_sha256"], "routing_and_flags_verified":True,
        "comparisons":comparisons,
        "limits":"Only scoring flags imported; no claim that raw text or full prediction records were recovered. Sequence prompt explicitly requests abstention without coordinates."}
    directory = ROOT/"runs/pilot_v1"/output["run_name"]
    dump(directory/"metrics_paired_exploratory.json",output)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return output


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("package",type=str); args=parser.parse_args()
    calculate(ROOT/args.package)

if __name__=="__main__": main()
