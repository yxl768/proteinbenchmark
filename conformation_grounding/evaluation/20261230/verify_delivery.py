"""Verify the December 30 delivery and optionally its local evaluator bundle."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VERSION = "20261230"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, mode="rt" if path.suffix == ".gz" else "r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_checksums(root, manifest):
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        require(path.is_relative_to(root.resolve()), f"Invalid manifest path: {relative}")
        require(path.is_file() and sha(path.read_bytes()) == digest, f"Checksum mismatch: {relative}")


def verify_questions():
    directory = ROOT / "questions" / VERSION
    index_rows = jsonl(directory / "request_index.jsonl")
    index = {row["id"]: row for row in index_rows}
    require(len(index_rows) == len(index) == 2068, "Duplicate or missing request IDs")
    split_rows = jsonl(ROOT / "splits" / VERSION / "frozen_test.jsonl")
    split = {row["question_id"]: row for row in split_rows}
    require(len(split_rows) == len(split) == 1034, "Duplicate or missing question IDs")
    require(Counter(row["task"] for row in split_rows) == {"T1": 839, "T2": 79, "T4": 48, "T5": 68},
            "Unexpected task membership")
    require(len({row["family"] for row in split_rows}) == 185, "Unexpected family coverage")
    require(len({pdb for row in split_rows for pdb in row["pdb_ids"]}) == 428, "Unexpected PDB coverage")
    states = defaultdict(set)
    membership = Counter()
    frozen = load(ROOT / "data_manifest" / VERSION / "frozen_version.json")
    for track in "CF":
        path = directory / f"{track}.jsonl"
        records = jsonl(path)
        meta = frozen["prompts"][track]
        require(len(records) == meta["requests"] and sha(path.read_bytes()) == meta["sha256"],
                f"Frozen {track} track mismatch")
        for row in records:
            require(set(row) == {"id", "prompt"}, "Model input must contain only id and prompt")
            item = index[row["id"]]
            qid = item["question_id"]
            require(item["track"] == track and item["prompt_sha256"] == sha(row["prompt"].encode()),
                    f"Request hash or track mismatch: {row['id']}")
            require(item["task"] == split[qid]["task"], f"Task mismatch: {qid}")
            membership[qid, track] += 1
            if item["mode"] == "single_state":
                require(item["task"] == "T1" and track == "C", f"Unexpected single-state request: {qid}")
                states[qid].add(item["state"])
            else:
                require(item["mode"] == "paired_states" and item["task"] != "T1", f"Unexpected paired request: {qid}")
        require(len({row["id"] for row in records}) == len(records), f"Duplicate {track} request")
    for qid, row in split.items():
        require(all(membership[qid, track] == row["requests"][track] for track in "CF"), f"Missing track: {qid}")
        if row["task"] == "T1":
            require(states[qid] == {"A", "B"}, f"Incomplete single-state pair: {qid}")
    coverage = jsonl(ROOT / "data_manifest" / VERSION / "audit_coverage.jsonl")
    require(len(coverage) == 1034 and {r["question_id"] for r in coverage if r["traceable_ai_review"]} == set(split),
            "Audit coverage mismatch")
    return index, split


def verify_splits(split):
    directory = ROOT / "splits" / VERSION
    development = jsonl(directory / "development_panel.jsonl")
    require(len(development) == len({r["question_id"] for r in development}) == 43, "Development coverage mismatch")
    require(not ({r["question_id"] for r in development} & split.keys()), "Shared development and frozen question")
    frozen_families = {r["family"] for r in split.values()}
    require(not ({r["family"] for r in development} & frozen_families), "Shared development and frozen family")
    conservative = jsonl(directory / "t1_conservative_membership.jsonl")
    require({row["question_id"] for row in conservative} == {qid for qid, row in split.items() if row["task"] == "T1"},
            "Conservative T1 coverage mismatch")
    require(Counter(r["split"] for r in conservative) == {"frozen_test": 747, "exclude_train_connected": 92},
            "Unexpected conservative T1 partition")
    for path in (directory / "legacy_training").glob("*train_dev_test.jsonl"):
        rows = jsonl(path)
        by_block = defaultdict(set)
        for row in rows:
            by_block[row["block"]].add(row["split"])
        require(all(len(sides) == 1 for sides in by_block.values()), f"Shared split block: {path.name}")
        require(len({row["question_id"] for row in rows}) == len(rows), f"Repeated question: {path.name}")
        development_side = [row for row in rows if row["split"] != "frozen_test"]
        require(not ({r["question_id"] for r in development_side} & split.keys()), f"Training/validation question overlap: {path.name}")
        require(not ({r["block"] for r in development_side} & frozen_families), f"Training/validation family overlap: {path.name}")


def verify_structures(split):
    refs = load(ROOT / "structures" / VERSION / "raw_sources.json")
    normalized = jsonl(ROOT / "structures" / VERSION / "normalized_ca.jsonl.gz")
    mapping = jsonl(ROOT / "mapping" / VERSION / "residue_crosswalk.jsonl.gz")
    groups = jsonl(ROOT / "data_manifest" / VERSION / "exact_sequence_groups.jsonl.gz")
    pdb_ids = {pdb for row in split.values() for pdb in row["pdb_ids"]}
    for rows in (refs, normalized, mapping):
        require(len(rows) == len(pdb_ids) and {row["pdb_id"] for row in rows} == pdb_ids, "PDB index mismatch")
    by_pdb = {row["pdb_id"]: row for row in mapping}
    known = {}
    for group in groups:
        digest = sha(group["sequence"].encode())
        require(digest == group["sequence_sha256"], "Incorrect exact sequence hash")
        for pdb, chain in group["members"]:
            require((pdb, chain) not in known, "Duplicate sequence membership")
            known[pdb, chain] = digest
    for row in normalized:
        pdb = row["pdb_id"]
        crosswalk = by_pdb[pdb]
        forward = crosswalk["label_to_author"]
        for chain, digest in row["sequence_sha256_by_label_asym_id"].items():
            require(known[pdb, chain] == digest and chain in forward, f"Chain mismatch: {pdb} {chain}")
            positions = {entry[0] for entry in forward[chain]}
            require(all(atom[0] in positions and len(atom) == 6 for atom in row["ca_by_label_asym_id"].get(chain, [])),
                    f"Unmapped Cα: {pdb} {chain}")
        expected_reverse = defaultdict(set)
        for chain, positions in forward.items():
            for pos, _, author, number, insertion, _ in positions:
                if author and number:
                    expected_reverse[author, number, insertion].add((chain, pos))
        actual_reverse = {
            (chain, number, insertion): {tuple(key) for key in keys}
            for chain, positions in crosswalk["author_to_label"].items()
            for number, insertion, keys in positions
        }
        require(actual_reverse == expected_reverse, f"Author crosswalk mismatch: {pdb}")


def verify_local(root, index):
    directory = root / "labels_private" / VERSION / "frozen"
    verify_checksums(root, root / "SHA256SUMS_20261230.txt")
    path = directory / "独立判分记录.jsonl"
    privacy = load(directory / "合并请求版本.json")["scoring"]
    labels = jsonl(path)
    require(sha(path.read_bytes()) == privacy["sha256"] and len(labels) == privacy["records"], "Scoring archive mismatch")
    require({row["request_id"] for row in labels} == index.keys(), "Label/request IDs differ")
    for row in labels:
        prompt = index[row["request_id"]]
        require(row["question_id"] == prompt["question_id"] and row["prompt_sha256"] == prompt["prompt_sha256"],
                f"Label/request alignment error: {row['request_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator-root", type=Path)
    args = parser.parse_args()
    verify_checksums(ROOT, ROOT / "data_manifest" / VERSION / "SHA256SUMS.txt")
    index, split = verify_questions()
    verify_splits(split)
    verify_structures(split)
    if args.evaluator_root:
        verify_local(args.evaluator_root, index)
    print(f"Verified {len(split)} questions, {len(index)} requests, and 428 structure crosswalks.")


if __name__ == "__main__":
    main()
