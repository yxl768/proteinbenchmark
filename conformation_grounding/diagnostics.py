"""Freeze a source/label-stratified follow-up set without changing pilot_v1."""
from __future__ import annotations
import hashlib
import random
from collections import Counter, defaultdict
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from .prompts import SINGLE_INSTRUCTION, parse_payload

DUAL_V2 = (
    "Compare structures A and B using the specified CA atoms. A contact means Euclidean distance strictly less than contact_cutoff_angstrom. "
    "All coordinates/distances are in angstroms. Define change from A to B exactly: gained=no_contact->contact; "
    "lost=contact->no_contact; retained=contact->contact; absent=no_contact->no_contact. "
    "Return one JSON object with answer_A, answer_B (contact or no_contact), change (gained, lost, retained, absent), "
    "evidence {atom_pair:[two identifiers],distance_A_angstrom,distance_B_angstrom,delta_distance_angstrom}, "
    "confidence (0 to 1), abstain (boolean). delta_distance_angstrom=distance_B_angstrom-distance_A_angstrom. "
    "Use only supplied geometry, not protein identity.\nInput:\n"
)

def select_questions(manifests, truths, review, seed=20261008, per_source=6):
    rng = random.Random(seed)
    by_pair = defaultdict(list)
    for row in truths: by_pair[row["pair_id"]].append(row)
    selected = []
    pair_ids = []
    for source in ("ProMiSE", "CryptoBench"):
        pool = sorted([entry for entry in manifests if entry["source"] == source], key=lambda x:x["pair_id"])
        rng.shuffle(pool)
        # Quality ordering is independent of every model response; warnings remain in the selection log.
        pool.sort(key=lambda entry: len(review.get(entry["pair_id"], {}).get("warnings", [])))
        for entry in pool[:per_source]:
            pair_ids.append(entry["pair_id"])
            for label in ("gained", "lost", "retained", "absent"):
                options = sorted([row for row in by_pair[entry["pair_id"]] if row["change"] == label], key=lambda x:x["question_id"])
                if options: selected.append(rng.choice(options)["question_id"])
    return pair_ids, selected

def main():
    directory = ROOT / "experiments" / "diagnostic_v2"
    lock_path = directory / "request_set.lock.json"
    if lock_path.exists():
        raise SystemExit("diagnostic_v2 is frozen; use existing requests, do not overwrite")
    manifests = read_jsonl(ROOT / "data_manifest/pilot_manifest.jsonl")
    truths = read_jsonl(ROOT / "labels_private/pilot_labels.jsonl")
    reviews = {row["pair_id"]: row for row in read_jsonl(ROOT / "review/automated_review.jsonl")}
    pair_ids, question_ids = select_questions(manifests, truths, reviews)
    targets = {row["request_id"]: row for row in read_jsonl(ROOT / "labels_private/request_targets.jsonl")}
    requests = []
    expected = []
    for old in read_jsonl(ROOT / "questions/pilot_requests.jsonl"):
        if old["question_id"] not in set(question_ids): continue
        row = dict(old)
        row["source_request_id"] = old["request_id"]
        row["request_id"] = hashlib.sha256(("diagnostic_v2/" + old["request_id"]).encode()).hexdigest()[:24]
        if old["protocol"] == "dual":
            import json
            row["prompt"] = DUAL_V2 + json.dumps(parse_payload(old["prompt"]), separators=(",", ":"))
        row["prompt_sha256"] = hashlib.sha256(row["prompt"].encode()).hexdigest()
        requests.append(row)
        expected.append({**targets[old["request_id"]], "request_id": row["request_id"]})
    request_path, target_path = directory / "requests.jsonl", directory / "targets_private.jsonl"
    write_jsonl(request_path, requests)
    write_jsonl(target_path, expected)
    dump(lock_path, {"created_at_utc": stamp(), "sha256": sha256(request_path), "targets_sha256": sha256(target_path),
         "requests_path": request_path.relative_to(ROOT).as_posix(), "targets_path": target_path.relative_to(ROOT).as_posix(),
         "source_requests_sha256": sha256(ROOT / "questions/pilot_requests.jsonl"),
         "source_labels_sha256": sha256(ROOT / "labels_private/pilot_labels.jsonl"),
         "selection_seed": 20261008, "pair_ids": pair_ids, "question_ids": question_ids,
         "selection": "six pairs per source; quality-warning count then fixed random seed; one available question per change category; no model output used",
         "questions": len(question_ids), "requests": len(requests),
         "category_counts": dict(Counter(row["change"] for row in truths if row["question_id"] in question_ids)),
         "review_warnings": {pair_id: reviews[pair_id]["warnings"] for pair_id in pair_ids},
         "purpose": "diagnostic development subset, not unseen family test; v2 explicitly defines dual labels"})
    print("Frozen", len(pair_ids), "pairs", len(question_ids), "questions", len(requests), "requests")

if __name__ == "__main__": main()
