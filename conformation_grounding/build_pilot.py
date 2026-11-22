from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .geometry import Reject, read_chain, sample_questions
from .io import ROOT, dump, fetch, load, sha256, stamp, write_jsonl


SOURCE_ROOT = ROOT


def candidates(seed):
    upstream = SOURCE_ROOT / "data_manifest" / "upstream"
    by_source = defaultdict(list)
    for category in ("intrinsic", "ligand-induced"):
        with (upstream / f"promise_{category}.csv").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                by_source["ProMiSE"].append({"source": "ProMiSE", "category": category,
                    "source_group": row["cluster"], "pdb_A": row["pdb_a"].upper(), "pdb_B": row["pdb_b"].upper(),
                    "reference_A": {"kind": "assembly", "chain": row["chain_a"], "assembly": row["asm_a"]},
                    "reference_B": {"kind": "assembly", "chain": row["chain_b"], "assembly": row["asm_b"]}})
    crypto = load(upstream / "cryptobench.json")
    for apo, states in crypto.items():
        ordered = sorted(states, key=lambda row: (not row.get("is_main_holo_structure", False), row["holo_pdb_id"]))
        seen = set()
        for row in ordered:
            key = (row["holo_pdb_id"], row["apo_chain"], row["holo_chain"])
            if key in seen:
                continue
            seen.add(key)
            by_source["CryptoBench"].append({"source": "CryptoBench", "category": "cryptic_site_candidate",
                "source_group": row["uniprot_id"], "pdb_A": apo.upper(), "pdb_B": row["holo_pdb_id"].upper(),
                "reference_A": {"kind": "auth", "chain": row["apo_chain"]},
                "reference_B": {"kind": "auth", "chain": row["holo_chain"]},
                "upstream_site_A": row["apo_pocket_selection"], "upstream_site_B": row["holo_pocket_selection"]})
    # Round-robin groups and sources prevents a prolific family from filling the pilot.
    grouped = {}
    rng = random.Random(seed)
    for source, rows in by_source.items():
        groups = defaultdict(list)
        for row in rows:
            groups[row["source_group"]].append(row)
        keys = sorted(groups)
        rng.shuffle(keys)
        queue = []
        level = 0
        while any(len(groups[key]) > level for key in keys):
            for key in keys:
                if len(groups[key]) > level:
                    queue.append(groups[key][level])
            level += 1
        grouped[source] = queue
    result = []
    for i in range(max(map(len, grouped.values()))):
        for source in ("ProMiSE", "CryptoBench"):
            if i < len(grouped[source]):
                result.append(grouped[source][i])
    return result


def get_structure(pdb_id):
    target = ROOT / "structures" / "raw" / f"{pdb_id}.cif"
    cached = SOURCE_ROOT / "structures" / "raw" / f"{pdb_id}.cif"
    if ROOT != SOURCE_ROOT and cached.exists() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, target)
        shutil.copy2(cached.with_suffix(".cif.source.json"), target.with_suffix(".cif.source.json"))
    return fetch(f"https://files.rcsb.org/download/{pdb_id}.cif", target)


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pilot.json")
    parser.add_argument("--target-pairs", type=int)
    parser.add_argument("--max-candidates", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--exclude-manifest", type=Path)
    parser.add_argument("--start-candidate", type=int, default=1)
    args = parser.parse_args()
    config = load(ROOT / args.config)
    if args.target_pairs:
        config["target_pairs"] = args.target_pairs
    if args.max_candidates:
        config["max_candidates"] = args.max_candidates
    if args.output_root:
        output_root = args.output_root.resolve()
        if not output_root.is_relative_to(SOURCE_ROOT / "datasets"):
            parser.error("New dataset output must be under this workspace's datasets directory")
        ROOT = output_root
        config["status"] = "expanded_candidates_pending_review_and_family_split"
    excluded_sequences = set()
    excluded_source_groups = set()
    if args.exclude_manifest:
        for row in __import__("conformation_grounding.io", fromlist=["read_jsonl"]).read_jsonl(args.exclude_manifest):
            excluded_sequences.add(row["sequence_group_id"])
            excluded_source_groups.add((row["source"], row["source_group"]))
        config["exclude_manifest_sha256"] = sha256(args.exclude_manifest)
    config["start_candidate"] = args.start_candidate
    run_dir = ROOT / "runs" / "pilot_v1"
    if (run_dir / "dataset.lock.json").exists():
        raise SystemExit("pilot_v1 is already frozen; use the existing dataset or an explicitly new run directory.")
    dump(run_dir / "effective_config.json", config)
    rows = candidates(config["seed"])
    write_jsonl(ROOT / "data_manifest" / "candidates.jsonl", rows)
    audits, accepted, labels = [], [], []
    seen_sequences, seen_groups = set(), set()
    chain_cache = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        for number, candidate in enumerate(rows[args.start_candidate - 1:config["max_candidates"]], args.start_candidate):
            entry = {"candidate_index": number, **candidate}
            if (candidate["source"], candidate["source_group"]) in seen_groups | excluded_source_groups:
                audits.append({**entry, "status": "skipped", "reason": "source_group_already_in_pilot"})
                continue
            try:
                if candidate["pdb_A"] == candidate["pdb_B"]:
                    path = get_structure(candidate["pdb_A"])
                    paths = [path, path]
                else:
                    paths = list(executor.map(get_structure, (candidate["pdb_A"], candidate["pdb_B"])))
                chains = []
                for path, state in zip(paths, ("A", "B")):
                    reference = candidate[f"reference_{state}"]
                    key = (str(path), str(sorted(reference.items())))
                    if key not in chain_cache:
                        chain_cache[key] = read_chain(path, reference)
                    chains.append(chain_cache[key])
                a, b = chains
                if a["chemical_sequence"] != b["chemical_sequence"]:
                    raise Reject("full_construct_sequence_mismatch")
                if a["metadata"]["disulfide_topology"] != b["metadata"]["disulfide_topology"]:
                    raise Reject("disulfide_topology_mismatch")
                if a["metadata"]["n_models"] != 1 or b["metadata"]["n_models"] != 1:
                    raise Reject("multimodel_structure_out_of_scope")
                length = len(a["sequence"])
                if not config["min_length"] <= length <= config["max_length"]:
                    raise Reject("sequence_length_outside_pilot_range")
                group = hashlib.sha256(a["sequence"].encode()).hexdigest()
                if group in excluded_sequences:
                    raise Reject("pilot_sequence_excluded_from_new_dataset")
                if group in seen_sequences:
                    raise Reject("exact_sequence_already_in_pilot")
                common = set(a["coords"]) & set(b["coords"])
                if len(common) / length < config["min_common_ca_fraction"]:
                    raise Reject("insufficient_common_ca_coverage")
                # Randomize the orientation without exposing apo/holo identities.
                digest = hashlib.sha256(str(candidate).encode()).hexdigest()
                swapped = int(digest[:8], 16) % 2 == 1
                if swapped:
                    a, b = b, a
                    paths = paths[::-1]
                rng = np.random.default_rng(config["seed"] + int(digest[:8], 16))
                common, queries, pools = sample_questions(a, b, config, rng)
                pair_id = f"pair_{len(accepted) + 1:04d}"
                public = {"pair_id": pair_id, "sequence": a["sequence"],
                          "chain": "chain_1", "positions": common,
                          "coordinates_A": {str(p): a["coords"][p].tolist() for p in common},
                          "coordinates_B": {str(p): b["coords"][p].tolist() for p in common}}
                dump(ROOT / "structures" / "normalized" / f"{pair_id}.json", public)
                dump(ROOT / "mapping" / f"{pair_id}.json", {"A": a["mapping"], "B": b["mapping"]})
                manifest = {"pair_id": pair_id, "sequence_group_id": group,
                    "source": candidate["source"], "source_group": candidate["source_group"],
                    "source_candidate": candidate, "display_states_swapped": swapped,
                    "sequence_length": length, "common_ca_count": len(common),
                    "chemical_sequence_identical": True, "scope": "intrachain_CA_only",
                    "raw_A": paths[0].relative_to(ROOT).as_posix(), "raw_B": paths[1].relative_to(ROOT).as_posix(),
                    "raw_sha256_A": sha256(paths[0]), "raw_sha256_B": sha256(paths[1]),
                    "metadata_A": a["metadata"], "metadata_B": b["metadata"],
                    "question_count": len(queries), "available_label_pools": pools,
                    "normalized_sha256": sha256(ROOT / "structures" / "normalized" / f"{pair_id}.json"),
                    "manual_review": "pending"}
                accepted.append(manifest)
                for index, query in enumerate(queries, 1):
                    labels.append({"question_id": f"{pair_id}_q{index:02d}", "pair_id": pair_id,
                        "sequence_group_id": group, **query,
                        "contact_A": query["distance_A_angstrom"] < config["contact_cutoff_angstrom"],
                        "contact_B": query["distance_B_angstrom"] < config["contact_cutoff_angstrom"],
                        "delta_distance_angstrom": query["distance_B_angstrom"] - query["distance_A_angstrom"]})
                audits.append({**entry, "status": "accepted", "pair_id": pair_id})
                seen_sequences.add(group)
                seen_groups.add((candidate["source"], candidate["source_group"]))
                print(f"[{number}] ACCEPT {pair_id} {candidate['source']} {candidate['pdb_A']}/{candidate['pdb_B']} length={length} questions={len(queries)}", flush=True)
            except Exception as error:
                audits.append({**entry, "status": "rejected", "reason": str(error), "exception_type": type(error).__name__})
                print(f"[{number}] REJECT {candidate['pdb_A']}/{candidate['pdb_B']}: {error}", flush=True)
            write_jsonl(ROOT / "data_manifest" / "audit.jsonl", audits)
            write_jsonl(ROOT / "data_manifest" / "pilot_manifest.jsonl", accepted)
            write_jsonl(ROOT / "labels_private" / "pilot_labels.jsonl", labels)
            if len(accepted) >= config["target_pairs"]:
                break
    summary = {"created_at_utc": stamp(), "attempted_candidates": len(audits),
        "accepted_pairs": len(accepted), "exact_sequence_groups": len(seen_sequences),
        "sources": dict(Counter(pair["source"] for pair in accepted)),
        "questions": len(labels), "labels": dict(Counter(row["change"] for row in labels)),
        "rejection_reasons": dict(Counter(row["reason"] for row in audits if row["status"] == "rejected")),
        "max_independent_distance_error_angstrom": max((row["independent_error_max_angstrom"] for row in labels), default=0),
        "manual_review": "pending_all_pairs", "family_clustering": "not_yet_performed",
        "status": "pilot_only_no_model_results", "config": config}
    dump(run_dir / "data_summary.json", summary)
    dump(run_dir / "dataset.lock.json", {"created_at_utc": stamp(), "files": {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in
        [ROOT / "data_manifest" / "pilot_manifest.jsonl", ROOT / "labels_private" / "pilot_labels.jsonl", run_dir / "effective_config.json"]}})
    print(summary, flush=True)


if __name__ == "__main__":
    main()
