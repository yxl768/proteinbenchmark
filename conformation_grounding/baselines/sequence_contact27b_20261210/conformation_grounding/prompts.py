from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path

import numpy as np

from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl

SINGLE_INSTRUCTION = (
    "Use only the supplied evidence. Coordinates and distances are in angstroms. "
    "A contact means the Euclidean distance between the two specified CA atoms is strictly less than contact_cutoff_angstrom. "
    "Return one JSON object with answer (contact or no_contact, or null when evidence is insufficient), "
    "evidence {atom_pair: [two atom identifiers], distance_angstrom: number or null}, "
    "confidence (0 to 1), and abstain (boolean). If required coordinates or facts are absent, abstain; do not invent distances. "
    "Chain and residue identifiers in query_atoms are authoritative.\nInput:\n"
)
DUAL_INSTRUCTION = (
    "Compare the two supplied structures using the specified CA atoms and strictly-less-than contact cutoff. "
    "Coordinates and distances are in angstroms. Return one JSON object with answer_A and answer_B "
    "(contact or no_contact), change (gained, lost, retained, or absent), "
    "evidence {atom_pair: [two atom identifiers], distance_A_angstrom, distance_B_angstrom, delta_distance_angstrom}, "
    "confidence (0 to 1), and abstain (boolean). Use supplied geometry, not protein identity.\nInput:\n"
)


def format_prompt(payload, protocol):
    return (SINGLE_INSTRUCTION if protocol == "single" else DUAL_INSTRUCTION) + json.dumps(payload, separators=(",", ":"))


def parse_payload(prompt):
    return json.loads(prompt.split("\nInput:\n", 1)[1])


def main():
    global ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path)
    parser.add_argument("--protocol-version",choices=("v1","v2"),default="v1")
    parser.add_argument("--namespace",default="")
    args=parser.parse_args()
    if args.root:
        target=args.root.resolve()
        if not target.is_relative_to(ROOT/"datasets"): parser.error("Alternative root must be under datasets")
        ROOT=target
    if (ROOT/"questions/requests.lock.json").exists():
        raise SystemExit("Requests already frozen; refusing to overwrite historical inputs")
    config = load(ROOT / "runs" / "pilot_v1" / "effective_config.json")
    manifest = {row["pair_id"]: row for row in read_jsonl(ROOT / "data_manifest" / "pilot_manifest.jsonl")}
    truths = read_jsonl(ROOT / "labels_private" / "pilot_labels.jsonl")
    records, expected = [], []
    normalized = {}
    for truth in truths:
        pair_id, question_id = truth["pair_id"], truth["question_id"]
        if args.namespace: question_id=args.namespace+":"+question_id
        if pair_id not in normalized:
            normalized_path = ROOT / "structures" / "normalized" / f"{pair_id}.json"
            if sha256(normalized_path) != manifest[pair_id]["normalized_sha256"]:
                raise ValueError("Normalized structure checksum mismatch")
            normalized[pair_id] = load(normalized_path)
        pair = normalized[pair_id]
        residues = truth["residues"]
        radius = config["crop_radius_sequence_positions"]
        visible = [p for p in pair["positions"] if any(abs(p - residue) <= radius for residue in residues)]
        atom_names = [f"chain_1:{p}:CA" for p in residues]
        base = {"task": "ca_contact", "sequence": pair["sequence"], "query_atoms": atom_names,
                "contact_cutoff_angstrom": config["contact_cutoff_angstrom"]}
        common_metadata = {"question_id": question_id, "pair_id": pair_id,
                           "sequence_group_id": manifest[pair_id]["sequence_group_id"]}

        def append(variant, protocol, state, payload, target):
            request_id = hashlib.sha256(f"{question_id}/{variant}/{state}".encode()).hexdigest()[:24]
            if args.protocol_version=="v2" and protocol=="dual":
                from .diagnostics import DUAL_V2
                prompt=DUAL_V2+json.dumps(payload,separators=(",",":"))
            else: prompt = format_prompt(payload, protocol)
            records.append({"request_id": request_id, "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "protocol": protocol, "variant": variant, "state": state, **common_metadata})
            expected.append({"request_id": request_id, "protocol": protocol, "variant": variant,
                             "state": state, **common_metadata, **target})

        rendered = {}
        # Same query-derived crop in both states; no change-maximizing spatial crop.
        for state in ("A", "B"):
            coordinates = {f"chain_1:{p}:CA": [round(value, config["coordinate_decimals"])
                           for value in pair[f"coordinates_{state}"][str(p)]] for p in visible}
            rendered[state] = coordinates
            target = {"answer": "contact" if truth[f"contact_{state}"] else "no_contact",
                      "distance_angstrom": truth[f"distance_{state}_angstrom"],
                      "atom_pair": atom_names, "expected_abstain": False}
            append("coordinates", "single", state, {**base, "coordinates": coordinates}, target)
            # Deterministic proper rotation with det=+1, plus translation.
            rotation = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
            transformed = {atom: np.round(rotation @ np.array(coord) + [31., -17., 8.],
                           config["coordinate_decimals"]).tolist() for atom, coord in coordinates.items()}
            append("se3", "single", state, {**base, "coordinates": transformed}, target)
            renamed = {f"renamed_chain:{p * 3 + 101}:CA": coordinates[f"chain_1:{p}:CA"] for p in visible}
            renamed_atoms = [f"renamed_chain:{p * 3 + 101}:CA" for p in residues]
            append("renumber", "single", state, {**base, "query_atoms": renamed_atoms,
                   "coordinates": renamed}, {**target, "atom_pair": renamed_atoms})
            # Sequence-only prompts are byte-identical for A and B.
            append("sequence_only", "single", state, base, target)
            append("facts", "single", state, {**base, "distance_fact": {
                   "atom_pair": atom_names, "distance_angstrom": round(truth[f"distance_{state}_angstrom"], 4)}}, target)
            missing = {atom: coord for atom, coord in coordinates.items() if atom != atom_names[-1]}
            append("missing_atom", "single", state, {**base, "coordinates": missing,
                   "missing_atoms": [atom_names[-1]]}, {**target, "answer": None,
                   "distance_angstrom": None, "expected_abstain": True})
        dual_target = {"answer_A": "contact" if truth["contact_A"] else "no_contact",
                       "answer_B": "contact" if truth["contact_B"] else "no_contact",
                       "change": truth["change"], "atom_pair": atom_names,
                       "distance_A_angstrom": truth["distance_A_angstrom"],
                       "distance_B_angstrom": truth["distance_B_angstrom"],
                       "delta_distance_angstrom": truth["delta_distance_angstrom"], "expected_abstain": False}
        dual = {**base, "task": "ca_contact_change", "coordinates_A": rendered["A"], "coordinates_B": rendered["B"]}
        append("dual", "dual", "AB", dual, dual_target)
        append("dual_swapped", "dual", "BA", {**dual, "coordinates_A": rendered["B"], "coordinates_B": rendered["A"]},
               {**dual_target, "answer_A": dual_target["answer_B"], "answer_B": dual_target["answer_A"],
                "change": {"gained": "lost", "lost": "gained", "retained": "retained", "absent": "absent"}[truth["change"]],
                "distance_A_angstrom": truth["distance_B_angstrom"], "distance_B_angstrom": truth["distance_A_angstrom"],
                "delta_distance_angstrom": -truth["delta_distance_angstrom"]})
        append("identical", "dual", "AA", {**dual, "coordinates_B": rendered["A"]},
               {**dual_target, "answer_B": dual_target["answer_A"],
                "change": "retained" if truth["contact_A"] else "absent",
                "distance_B_angstrom": truth["distance_A_angstrom"], "delta_distance_angstrom": 0.})
    write_jsonl(ROOT / "questions" / "pilot_requests.jsonl", records)
    write_jsonl(ROOT / "labels_private" / "request_targets.jsonl", expected)
    # Assert isolation before any model call.
    by_question = {}
    for row in records:
        if row["variant"] == "sequence_only":
            by_question.setdefault(row["question_id"], []).append(row["prompt"])
    assert all(len(prompts) == 2 and prompts[0] == prompts[1] for prompts in by_question.values())
    dump(ROOT / "questions" / "requests.lock.json", {"created_at_utc": stamp(),
         "sha256": sha256(ROOT / "questions" / "pilot_requests.jsonl"), "requests": len(records),
         "targets_sha256": sha256(ROOT / "labels_private" / "request_targets.jsonl"),
         "inference_visibility": "Only prompt is sent to model; routing metadata stays in runner."})
    print(f"Generated {len(records)} requests from {len(truths)} paired questions.")


if __name__ == "__main__":
    main()
