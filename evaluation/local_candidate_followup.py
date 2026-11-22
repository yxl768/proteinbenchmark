"""Build a supplemental question set from deposited coordinates, then score sealed ESM3 decodes."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
from pathlib import Path

import gemmi
import numpy as np
from Bio.Data.PDBData import protein_letters_3to1

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.paper_protocol import verify_plan
from evaluation.current_esm3_reconstruction import visible_inputs
from evaluation.heldout_representations_20261106 import pair_key
from evaluation.offline_representation import PLAN, RELEASE, freeze_files, require, verify_files

OUT = ROOT / "experiments/local_completion_20261108"
DESIGN = OUT / "boundary_protocol.json"
RECON = ROOT / "experiments/local_followup_20261107/esm3_reconstruction"


def source_ca(raw, sequence):
    path = RELEASE / raw["path"]
    require(sha256(path) == raw["sha256"], "Source mmCIF hash mismatch")
    doc = gemmi.cif.read(str(path)).sole_block()
    fields = ["label_asym_id", "label_seq_id", "label_atom_id", "label_comp_id", "label_alt_id",
              "pdbx_PDB_model_num", "occupancy", "Cartn_x", "Cartn_y", "Cartn_z"]
    xyz = np.full((len(sequence), 3), np.nan)
    seen, invalid = set(), set()
    for chain, pos, atom, res, alt, model, occ, x, y, z in doc.find("_atom_site.", fields):
        if chain != raw["label_chain"] or atom != "CA" or model != "1" or not pos.isdigit():
            continue
        i = int(pos)-1
        require(0 <= i < len(sequence), "Unexpected polymer position")
        if i in seen or alt not in (".", "?") or float(occ) != 1 or protein_letters_3to1.get(res) != sequence[i]:
            invalid.add(i)
        seen.add(i)
        xyz[i] = [float(x), float(y), float(z)]
    if invalid:
        xyz[list(invalid)] = np.nan
    revisions = [date.fromisoformat(day) for kind, day in doc.find("_pdbx_audit_revision_history.",
                 ["data_content_type", "revision_date"]) if gemmi.cif.as_string(kind).lower() == "structure model"]
    release = min(revisions).isoformat() if revisions else None
    return xyz, dict(raw, first_public_structure_date=release)


def seed_for(pid, band, changed):
    digest = hashlib.sha256(f"pb-boundary-v1/{pid}/{band}/{changed}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def select(output):
    verify_plan(PLAN)
    visible, pairs = visible_inputs()
    blocks = {r["pair_id"]: r["block_id"] for r in visible}
    excluded = defaultdict(set)
    for name in ("labels.jsonl", "quarantined_labels.jsonl"):
        for r in read_jsonl(RELEASE/"contact"/name):
            excluded[r["pair_id"]].add(tuple(sorted(r["positions"])))
    bands = load(DESIGN)["margin_bands_angstrom"]
    cases, inventory, sources = [], [], []
    for pid, pair in sorted(pairs.items()):
        seq = pair["sequence"]
        parsed = {s: source_ca(raw, seq) for s, raw in pair["raw_states"].items()}
        xyz = np.stack([parsed[s][0] for s in ("A", "B")])
        i, j = np.triu_indices(len(seq), 6)
        valid = np.isfinite(xyz).all(axis=(0, 2))
        take = valid[i] & valid[j]
        i, j = i[take], j[take]
        dist = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=2)
        margin = np.abs(dist-8).min(axis=0)
        changed = (dist[0] < 8) != (dist[1] < 8)
        near = np.flatnonzero(margin < bands[-1][1])
        near = np.array([k for k in near if (int(i[k])+1, int(j[k])+1) not in excluded[pid]], dtype=int)
        for band, (low, high) in enumerate(bands):
            for flips in (False, True):
                options = near[(margin[near] >= low) & (margin[near] < high) & (changed[near] == flips)]
                sample = np.random.default_rng(seed_for(pid, band, flips)).choice(options, size=min(4,len(options)), replace=False)
                inventory.append({"pair_id": pid, "pool": pair["pool"], "band": band, "changed": flips,
                                  "candidates": len(options), "selected": len(sample)})
                for k in sorted(sample):
                    indices = [int(i[k]), int(j[k])]
                    pos = [p+1 for p in indices]
                    cases.append({"question_id": f"boundary-v1/{pid}/{pos[0]}-{pos[1]}", "pair_id": pid,
                         "pool": pair["pool"], "block_id": blocks[pid], "positions": pos, "band": band,
                         "changed": flips, "coordinates": xyz[:, indices].tolist()})
        dates = [parsed[s][1]["first_public_structure_date"] for s in ("A","B")]
        sources.append({"pair_id": pid, "pool": pair["pool"], "block_id": blocks[pid],
                        "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
                        "homology_component_id": pair["homology_component_id"], "dependency_group_id": pair["dependency_group_id"],
                        "raw_states": {s: parsed[s][1] for s in ("A","B")},
                        "both_public_by": max(dates) if all(dates) else None,
                        "first_state_public": min(dates) if all(dates) else None})
    require(len(pairs)==280 and len(cases)==len({r["question_id"] for r in cases}), "Incomplete or duplicated pool")
    for key in ("pair_id", "sequence_sha256", "homology_component_id", "dependency_group_id"):
        train = {r[key] for r in sources if r["pool"] == "main_development"}
        test = {r[key] for r in sources if r["pool"] == "main_heldout"}
        require(train.isdisjoint(test), "Frozen splits overlap: "+key)
    write_jsonl(output/"questions_private.jsonl", cases)
    write_jsonl(output/"pair_sources.jsonl", sources)
    write_jsonl(output/"inventory.jsonl", inventory)
    dump(output/"source.json", {"protocol_sha256":sha256(DESIGN), "code_sha256":sha256(__file__),
         "freeze":sha256(PLAN/"experiment.lock.json"), "model_outputs_used_for_selection":0,
         "excluded_sources":{n:sha256(RELEASE/"contact"/n) for n in ("labels.jsonl","quarantined_labels.jsonl")}})
    freeze_files(output, ["questions_private.jsonl","pair_sources.jsonl","inventory.jsonl","source.json"], "selection.lock.json")
    print("Selected", dict(Counter(r["pool"] for r in cases)), flush=True)


def decode(output):
    verify_files(output,"selection.lock.json")
    verify_files(RECON,"encoding.lock.json")
    cohort = {r["pair_id"] for r in read_jsonl(RECON/"eligibility.jsonl") if r["reason"] == "eligible"}
    require(len(cohort)==16, "Unexpected original reconstruction cohort")
    by_pair = defaultdict(list)
    for r in read_jsonl(output/"questions_private.jsonl"):
        if r["pair_id"] in cohort:
            by_pair[r["pair_id"]].append(r)
    observations = []
    for pid, rows in sorted(by_pair.items()):
        with np.load(RECON/"pairs"/(pair_key(pid)+".npz")) as data:
            for r in rows:
                ii = np.array(r["positions"])-1
                observations.append({"question_id":r["question_id"],
                    "decoded_coordinates":[data["decoded_"+s][ii,1,:].astype(float).tolist() for s in ("A","B")]})
    require(set(by_pair)==cohort, "Missing reconstructed chain")
    write_jsonl(output/"decoded_private.jsonl", observations)
    print("Read archived ESM3 coordinate predictions for", len(observations), "new questions", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("select","decode"))
    p.add_argument("--output", type=Path, default=OUT/"boundary")
    a = p.parse_args()
    (select if a.stage=="select" else decode)(a.output)
