"""Recheck the original week-1 pilot without changing frozen data or model inputs.

Run: python -m conformation_grounding.week1_audit --output review/week1_20261023
The output is evaluator-side audit material, not a new benchmark split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from .build_pilot import candidates
from .extension_geometry import SIDE, site_positions
from .geometry import column, read_chain
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl


def check(condition, message):
    if not condition:
        raise ValueError(message)


def ins_code(value):
    return "" if value in (".", "?", " ", "") else value


def detailed_mapping(doc, parsed):
    """Preserve every sequence position and every deposited target-chain atom.

    No missing atoms are filled. Alternative atom records remain separate.
    Author IDs from poly_seq_scheme are retained even where coordinates are absent.
    """
    label = parsed["metadata"]["label_chain"]
    auth = parsed["metadata"]["auth_chain"]
    records = {p: {"sequence_position": p, "residue_name": mon,
                   "author_scheme": [], "atoms": [],
                   "ca_usable_by_pilot_rule": p in parsed["coords"]}
               for p, mon in enumerate(parsed["chemical_sequence"], 1)}
    scheme_fields = ("asym_id", "seq_id", "mon_id", "auth_seq_num", "pdb_seq_num", "pdb_ins_code")
    n = len(column(doc, "_pdbx_poly_seq_scheme.seq_id"))
    for chain, pos, mon, anum, pnum, ins in zip(*[
            column(doc, "_pdbx_poly_seq_scheme." + k, n) for k in scheme_fields]):
        if chain != label or not pos.isdigit():
            continue
        p = int(pos)
        check(p in records and mon == records[p]["residue_name"], "poly_seq_scheme mismatch")
        records[p]["author_scheme"].append({"auth_seq_num": anum, "pdb_seq_num": pnum,
                                               "insertion_code": ins_code(ins)})
    fields = ("id", "label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id",
              "auth_asym_id", "auth_seq_id", "auth_atom_id", "pdbx_PDB_ins_code",
              "label_alt_id", "pdbx_PDB_model_num", "occupancy", "type_symbol",
              "Cartn_x", "Cartn_y", "Cartn_z")
    n = len(column(doc, "_atom_site.id"))
    reverse = {}
    for row in zip(*[column(doc, "_atom_site." + k, n) for k in fields]):
        rid, chain, pos, mon, atom, achain, anum, aatom, ins, alt, model, occ, elem, x, y, z = row
        if chain != label or not pos.isdigit():
            continue
        p = int(pos)
        check(p in records and mon == records[p]["residue_name"], "atom/sequence identity mismatch")
        check(achain == auth and rid not in reverse, "ambiguous atom identity")
        xyz = [float(x), float(y), float(z)]
        check(all(math.isfinite(v) for v in xyz), "nonfinite deposited coordinate")
        record = {"atom_site_id": rid, "atom_name": atom, "auth_chain": achain,
                  "auth_seq_id": anum, "auth_atom_id": aatom, "insertion_code": ins_code(ins),
                  "altloc": ins_code(alt), "model": model, "occupancy": float(occ),
                  "element": elem, "xyz_angstrom": xyz}
        records[p]["atoms"].append(record)
        reverse[rid] = {"sequence_position": p, "atom_name": atom}
    author_reverse = defaultdict(set)
    for p, r in records.items():
        heavy = [a for a in r["atoms"] if a["model"] == "1" and a["element"] not in ("H", "D")]
        names = Counter(a["atom_name"] for a in heavy if a["occupancy"] > 0)
        expected = set(("N CA C O " + SIDE.get(r["residue_name"], "")).split())
        r["missing_expected_heavy_atoms"] = sorted(expected - names.keys())
        r["heavy_atom_ambiguous_or_partial"] = any(a["altloc"] or a["occupancy"] < 1 for a in heavy) or any(v > 1 for v in names.values())
        r["heavy_atoms_complete_unambiguous"] = not r["missing_expected_heavy_atoms"] and not r["heavy_atom_ambiguous_or_partial"]
        r["coordinate_status"] = "observed" if r["atoms"] else "no_deposited_atoms"
        for a in r["atoms"]:
            author_reverse[json.dumps([a["auth_chain"], a["auth_seq_id"], a["insertion_code"]])].add(p)
    check(all(len(v) == 1 for v in author_reverse.values()), "author-residue mapping not one-to-one")
    return {"label_chain": label, "auth_chain": auth, "sequence": parsed["sequence"],
            "positions": list(records.values()), "atom_site_to_sequence": reverse,
            "observed_author_residue_to_sequence": {k: next(iter(v)) for k, v in author_reverse.items()},
            "scope": "Deposited target chain. Intrachain distances use source coordinates; no assembly transforms are inferred here."}


def write_tsv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="review/week1_20261023")
    args = parser.parse_args()
    out = (ROOT / args.output).resolve()
    check(out.is_relative_to(ROOT / "review") and out != ROOT / "review", "Output must be a child of review/")
    check(not (out / "audit.lock.json").exists(), "Audit already frozen; use a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    entries = read_jsonl(ROOT / "data_manifest/pilot_manifest.jsonl")
    labels = read_jsonl(ROOT / "labels_private/pilot_labels.jsonl")
    audits = read_jsonl(ROOT / "data_manifest/audit.jsonl")
    candidate_rows = read_jsonl(ROOT / "data_manifest/candidates.jsonl")
    config = load(ROOT / "runs/pilot_v1/effective_config.json")
    check(candidate_rows == candidates(config["seed"]), "Candidate order differs from frozen upstream reconstruction")
    protected = {}

    def protect(path):
        path = Path(path)
        key = path.relative_to(ROOT).as_posix()
        protected[key] = sha256(path)
        return protected[key]

    for folder in ("data_manifest", "mapping", "labels_private", "questions"):
        for p in (ROOT / folder).rglob("*"):
            if p.is_file():
                protect(p)
    for lock in ("runs/pilot_v1/dataset.lock.json", "splits/family_holdout_v2/split.lock.json",
                 "experiments/gating_distance_dev_v1/dataset.lock.json", "review/expert_review_decision.json"):
        protect(ROOT / lock)
    for rel, expected in load(ROOT / "runs/pilot_v1/dataset.lock.json")["files"].items():
        check(protect(ROOT / rel) == expected, "Pilot lock mismatch: " + rel)
    source_rows = []
    for p in sorted((ROOT / "data_manifest/upstream").glob("*.source.json")):
        meta = load(p)
        target = p.with_name(p.name.removesuffix(".source.json"))
        check(sha256(target) == meta["sha256"], "Upstream source checksum mismatch")
        source_rows.append({"file": target.relative_to(ROOT).as_posix(), "url": meta["url"],
                            "retrieved_at_utc": meta["retrieved_at_utc"], "sha256": meta["sha256"], "checksum_verified": True})
    source_lock = load(ROOT / "data_manifest/upstream/sources.lock.json")
    check(sha256(ROOT / "data_manifest/upstream/cryptobench.json") == source_lock["cryptobench_sha256"], "CryptoBench pinned digest mismatch")
    for row in audits:
        ref = candidate_rows[row["candidate_index"] - 1]
        check(all(row[k] == v for k, v in ref.items()), "Audit candidate provenance mismatch")
        check(row["status"] == "accepted" or bool(row.get("reason")), "Missing exclusion reason")
    check({r["pair_id"] for r in audits if r["status"] == "accepted"} == {r["pair_id"] for r in entries}, "Accepted records mismatch")
    source_counts = {}
    for category in ("intrinsic", "ligand-induced", "protein-induced"):
        with (ROOT / f"data_manifest/upstream/promise_{category}.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        source_counts["promise_" + category] = len(rows)
        if category == "protein-induced":
            write_jsonl(out / "interface_source_candidates.jsonl", [{"source": "ProMiSE", "source_row": i,
                "candidate": r, "status": "upstream_candidate_only_not_admitted",
                "warning": "Protein-induced does not establish same partners or sequence."} for i, r in enumerate(rows, 1)])
    site_results = {r["pair_id"]: r for r in read_jsonl(ROOT / "experiments/geometry_extension_dev_v1/site_results.jsonl")}
    interface_results = {r["pair_id"]: r for r in read_jsonl(ROOT / "experiments/geometry_extension_dev_v1/interface_results.jsonl")}
    for rel in ("experiments/geometry_extension_dev_v1/site_results.jsonl", "experiments/geometry_extension_dev_v1/interface_results.jsonl",
                "experiments/gating_distance_dev_v1/truths_private.jsonl", "experiments/gating_distance_dev_v1/protocol.json"):
        protect(ROOT / rel)
    extension_lock = load(ROOT / "experiments/geometry_extension_dev_v1/results.lock.json")
    for name, digest in extension_lock["files"].items():
        check(sha256(ROOT / "experiments/geometry_extension_dev_v1" / name) == digest, "Extension evidence changed: " + name)
    gate_questions = defaultdict(list)
    for r in read_jsonl(ROOT / "experiments/gating_distance_dev_v1/truths_private.jsonl"):
        gate_questions[r["pair_id"]].append({"question_id": r["question_id"], "tier": r["tier"], "positions": r["groups_positions"]})
    by_pair = defaultdict(list)
    for r in labels:
        by_pair[r["pair_id"]].append(r)
    results, coverage, eligibility = [], [], []
    max_error = 0.0
    atom_count = 0
    for e in entries:
        pid = e["pair_id"]
        print("AUDIT", pid, flush=True)
        normalized = load(ROOT / f"structures/normalized/{pid}.json")
        mapping = load(ROOT / f"mapping/{pid}.json")
        check(protect(ROOT / f"structures/normalized/{pid}.json") == e["normalized_sha256"], "Normalized input changed")
        parsed, full_maps = {}, {}
        for state in ("A", "B"):
            path = ROOT / e["raw_" + state]
            check(protect(path) == e["raw_sha256_" + state], "Raw structure checksum mismatch")
            meta = load(path.with_suffix(".cif.source.json"))
            check(meta["sha256"] == sha256(path), "Raw provenance checksum mismatch")
            parsed[state] = read_chain(path, e["metadata_" + state]["reference"])
            full_maps[state] = detailed_mapping(MMCIF2Dict(str(path)), parsed[state])
            for p in full_maps[state]["positions"]:
                coverage.append({"pair_id": pid, "state": state, "sequence_position": p["sequence_position"],
                    "residue_name": p["residue_name"], "author_scheme": p["author_scheme"],
                    "coordinate_status": p["coordinate_status"], "ca_usable": p["ca_usable_by_pilot_rule"],
                    "complete_heavy_atoms": p["heavy_atoms_complete_unambiguous"],
                    "missing_heavy_atoms": p["missing_expected_heavy_atoms"], "ambiguous_or_partial": p["heavy_atom_ambiguous_or_partial"]})
                atom_count += len(p["atoms"])
        a, b = parsed["A"], parsed["B"]
        check(a["chemical_sequence"] == b["chemical_sequence"], "Construct chemistry mismatch")
        check(a["sequence"] == b["sequence"] == normalized["sequence"], "Full sequence mismatch")
        check(hashlib.sha256(a["sequence"].encode()).hexdigest() == e["sequence_group_id"], "Sequence hash mismatch")
        check(a["metadata"]["disulfide_topology"] == b["metadata"]["disulfide_topology"], "Topology mismatch")
        common = set(a["coords"]) & set(b["coords"])
        check(common == set(normalized["positions"]), "Common coordinate range mismatch")
        for state in ("A", "B"):
            check({int(p) for p in mapping[state]} == set(parsed[state]["mapping"]), "Stored mapping coverage mismatch")
            for p in parsed[state]["mapping"]:
                check(mapping[state][str(p)] == parsed[state]["mapping"][p], "Stored author mapping mismatch")
            for p in common:
                error = float(np.max(np.abs(np.array(normalized["coordinates_" + state][str(p)]) - parsed[state]["coords"][p])))
                check(error <= 0.0001, "Normalized coordinate drift")
        for q in by_pair[pid]:
            i, j = q["residues"]
            for state in ("A", "B"):
                d = math.dist(parsed[state]["independent"][i], parsed[state]["independent"][j])
                err = abs(d - q["distance_" + state + "_angstrom"])
                max_error = max(max_error, err)
                check(err < 1e-6, "Independent distance recheck failed")
                check((d < config["contact_cutoff_angstrom"]) == q["contact_" + state], "Contact truth mismatch")
        quality = load(ROOT / f"review/pairs/{pid}.json")
        site = site_results.get(pid)
        site_status, site_detail = "not_annotated_in_selected_source", "ProMiSE contact selection supplies no fixed gate definition."
        if e["source"] == "CryptoBench":
            try:
                positions = site_positions(e, mapping)
                site_status, site_detail = "source_site_mapped", positions
            except ValueError as exc:
                site_status, site_detail = "source_site_mapping_excluded", str(exc)
        interface = interface_results[pid]
        gates = gate_questions.get(".:" + pid, [])
        common_atoms = []
        for p in common:
            state_atoms = {}
            for state in ("A", "B"):
                grouped = defaultdict(list)
                for atom in full_maps[state]["positions"][p - 1]["atoms"]:
                    if atom["model"] == "1" and atom["occupancy"] > 0:
                        grouped[atom["atom_name"]].append(atom)
                state_atoms[state] = {name: atoms[0] for name, atoms in grouped.items() if len(atoms) == 1 and not atoms[0]["altloc"]}
            for name in sorted(state_atoms["A"].keys() & state_atoms["B"].keys()):
                common_atoms.append({"sequence_position": p, "atom_name": name,
                    "A_atom_site_id": state_atoms["A"][name]["atom_site_id"],
                    "B_atom_site_id": state_atoms["B"][name]["atom_site_id"],
                    "both_full_occupancy": all(state_atoms[s][name]["occupancy"] == 1 for s in ("A", "B"))})
        dump(out / "mapping" / (pid + ".json"), {"pair_id": pid, "states": full_maps,
            "common_unambiguous_atom_correspondence": common_atoms,
            "warning": "Atom correspondence does not certify pocket completeness or biological interface equivalence."})
        results.append({"pair_id": pid, "source": e["source"], "sequence_group_id": e["sequence_group_id"],
            "pdb_A": Path(e["raw_A"]).stem, "pdb_B": Path(e["raw_B"]).stem,
            "full_sequence_length": len(a["sequence"]), "common_ca_count": len(common),
            "same_pdb_different_chain": e["raw_A"] == e["raw_B"], "questions_verified": len(by_pair[pid]),
            "common_atom_pairs": len(common_atoms), "geometry_audit": "pass", "warnings": quality.get("warnings", []),
            "human_approval": "not_granted"})
        eligibility.append({"pair_id": pid, "contact": "usable_development_geometry",
            "site_status": site_status, "site_detail": site_detail, "literature_gate_definitions": gates,
            "proxy_distance_available": bool(site and "gate_distances_angstrom" in site),
            "roi_diagnostic_available": bool(site and "ROI_measurements" in site),
            "pocket_limit": "No approved cavity/accessibility label; mapped site is not an entrance definition.",
            "interface_status": interface["status"], "interface_reason": interface.get("reason", ""),
            "interface_rule": "Historical conservative whole-chain heavy-atom/assembly rule; exclusion is not proof of no biological interface.",
            "human_approval": "not_granted"})
    check(len(entries) == len({e["sequence_group_id"] for e in entries}), "Duplicate sequence groups")
    check(30 <= len(entries) <= 50, "Pilot size outside week-1 target")
    check(all(sha256(ROOT / p) == digest for p, digest in protected.items()), "Frozen input changed during audit")
    write_jsonl(out / "pair_audit.jsonl", results)
    write_tsv(out / "pilot_manifest.tsv", results)
    write_tsv(out / "residue_coverage.tsv", coverage)
    write_tsv(out / "task_availability.tsv", eligibility)
    write_jsonl(out / "task_availability.jsonl", eligibility)
    write_tsv(out / "candidate_decisions.tsv", [{"candidate_index": r["candidate_index"], "source": r["source"],
        "pdb_A": r["pdb_A"], "pdb_B": r["pdb_B"], "status": r["status"], "pair_id": r.get("pair_id", ""),
        "reason": r.get("reason", "accepted")} for r in audits])
    dump(out / "source_inventory.json", {"sources": source_rows, "upstream_rows": source_counts,
        "contact_queue_candidates": len(candidate_rows), "contact_queue_sources": dict(Counter(r["source"] for r in candidate_rows)),
        "queue_reconstructed_identically": True, "audited_candidates": len(audits),
        "not_audited_contact_candidates": len(candidate_rows) - len(audits),
        "interface_queue_note": "protein-induced source list exported separately; not newly admitted or scored"})
    summary = {"audit_date_local": "2026-10-23", "created_at_utc": stamp(), "pairs": len(entries),
        "sequence_groups": len({e["sequence_group_id"] for e in entries}), "questions_recomputed": len(labels),
        "max_independent_distance_error_angstrom": max_error, "deposited_atom_records_mapped": atom_count,
        "residue_state_rows": len(coverage), "pairs_with_existing_quality_warnings": sum(bool(r["warnings"]) for r in results),
        "same_entry_chain_pairs": sum(r["same_pdb_different_chain"] for r in results),
        "rejection_reasons": dict(Counter(r["reason"] for r in audits if r["status"] == "rejected")),
        "candidate_status_counts": dict(Counter(r["status"] for r in audits)),
        "task_availability": {"contact_pairs": len(entries),
            "source_sites_mapped": sum(r["site_status"] == "source_site_mapped" for r in eligibility),
            "distance_proxy_pairs": sum(r["proxy_distance_available"] for r in eligibility),
            "roi_diagnostic_pairs": sum(r["roi_diagnostic_available"] for r in eligibility),
            "strict_gate_questions_in_original_pilot": sum(g["tier"] == "literature_gate" for r in eligibility for g in r["literature_gate_definitions"]),
            "strict_gate_pairs_in_original_pilot": sum(any(g["tier"] == "literature_gate" for g in r["literature_gate_definitions"]) for r in eligibility),
            "interface_status_counts": dict(Counter(r["interface_status"] for r in eligibility)),
            "admitted_interface_pairs": 0},
        "human_approvals": 0, "formal_test_authorization_changed": False, "protected_inputs_unchanged": True,
        "acceptance": "Week-1 data inventory/mapping/feasibility checks passed; literature signoff is documented separately. Development-only, not formal release.",
        "scope": "Original 30-pair pilot. Existing supplemental gate pairs are not silently added. No GPU/API or new model evaluation."}
    dump(out / "summary.json", summary)
    dump(out / "protected_inputs.sha256.json", protected)
    dump(out / "audit.lock.json", {"created_at_utc": stamp(), "script_sha256": sha256(Path(__file__)),
        "files": {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
