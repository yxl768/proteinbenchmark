"""Extract Prot2Chat residue features on development fragments and native heldout PDBs."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import groupby
from pathlib import Path
import random
import tempfile
import time

import gemmi
import numpy as np
from Bio.Data.PDBData import protein_letters_3to1

from baselines.prot2chat_encoder_audit import ASSETS, cpu_preprocessor
from conformation_grounding.extension_native_20261027 import ATOMS, pdb_text
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.paper_protocol import verify_plan
from conformation_grounding.probe_controls import AA
from evaluation.current_esm3_reconstruction import visible_inputs
from evaluation.offline_representation import PLAN, RELEASE, require

OUT = ROOT / "experiments/local_completion_20261108"
PROTOCOL = OUT / "protocol.json"
COORDS = ["Cartn_x", "Cartn_y", "Cartn_z"]


def valid_residues(raw, sequence):
    path = RELEASE / raw["path"]
    require(sha256(path) == raw["sha256"], "Source mmCIF changed")
    block = gemmi.cif.read(str(path)).sole_block()
    fields = ["label_asym_id", "label_seq_id", "label_atom_id", "label_comp_id", "label_alt_id",
              "pdbx_PDB_model_num", "occupancy", *COORDS]
    atoms = defaultdict(dict)
    invalid = set()
    for chain, pos, atom, res, alt, model, occ, x, y, z in block.find("_atom_site.", fields):
        if chain != raw["label_chain"] or model != "1" or atom not in ATOMS or not pos.isdigit():
            continue
        pos = int(pos)
        require(1 <= pos <= len(sequence), "Invalid polymer position")
        xyz = (float(x), float(y), float(z))
        if (atom in atoms[pos] or alt not in (".", "?") or float(occ) != 1
                or not np.isfinite(xyz).all() or protein_letters_3to1.get(res) != sequence[pos-1]):
            invalid.add(pos)
        atoms[pos][atom] = (res, xyz)
    return {p: a for p, a in atoms.items() if p not in invalid and len(a) == 4}


def windows(common):
    result = []
    for _, positions in groupby(enumerate(sorted(common)), key=lambda item: item[1]-item[0]):
        span = [pos for _, pos in positions]
        if len(span) < 48:
            continue
        if len(span) <= 512:
            result.append((span[0], span[-1]))
        else:
            starts = sorted(set(range(span[0], span[-1]-510, 256)) | {span[-1]-511})
            result.extend((start, start+511) for start in starts)
    return result


def wrong_positions(i, j, length):
    amount = length // 2
    if {(i+amount) % length, (j+amount) % length} == {i, j}:
        amount += 1
    return (i+amount) % length, (j+amount) % length


def endpoint(projection, i, j):
    a, b = projection[i], projection[j]
    return np.concatenate((np.abs(a-b), a*b))


def seq_feature(sequence, i, j):
    vector = np.zeros(64)
    vector[:3] = [(i+1)/len(sequence), (j+1)/len(sequence), (j-i)/len(sequence)]
    vector[3+AA.index(sequence[i])] = 1
    vector[23+AA.index(sequence[j])] = 1
    return vector


def get_projection(body, forward, projection, cache, temp, torch):
    digest = hashlib.sha256(body).hexdigest()
    file = cache / (digest + ".npz")
    record = file.with_suffix(".json")
    if record.is_file():
        require(sha256(file) == load(record)["sha256"], "Corrupt CPU feature cache")
    else:
        inp = temp / (digest + ".pdb")
        inp.write_bytes(body)
        random.seed(20261008)
        np.random.seed(20261008)
        torch.manual_seed(20261008)
        with torch.inference_mode():
            feature = forward(str(inp)).detach().numpy()
        require(feature.dtype == np.float32 and feature.shape[1] == 1152 and np.isfinite(feature).all(),
                "Invalid native feature tensor")
        temp_file = file.with_suffix(".tmp.npz")
        np.savez_compressed(temp_file, residue_projection=feature @ projection)
        temp_file.replace(file)
        dump(record, {"pdb_sha256": digest, "sha256": sha256(file), "shape": list(feature.shape),
                      "full_feature_sha256": hashlib.sha256(feature.tobytes()).hexdigest()})
    with np.load(file) as data:
        return digest, data["residue_projection"]


def encode(output):
    import torch
    started = time.perf_counter()
    verify_plan(PLAN)
    packet = ROOT / "deliverables/native_evaluation_20261027"
    assets = load(packet / "native_assets_expected.json")["files"]
    used = {k: v["sha256"] for k, v in assets.items()
            if ("/ProteinMPNN/" in k and k.endswith((".pt", ".py"))) or k.endswith("prot2chat/preprocess.py")}
    require(any(k.endswith(".pt") for k in used) and all(sha256(ASSETS/k) == v for k, v in used.items()),
            "Prot2Chat encoders differ from the frozen assets")
    inputs, pairs = visible_inputs()
    native = {}
    for row in read_jsonl(ROOT / "experiments/native_extension_20261027/requests.jsonl"):
        if row["pool"] == "main_heldout" and row["condition"] == "native_structure":
            ref = row["transport"]
            require(sha256(ROOT/ref["pdb_path"]) == ref["pdb_sha256"], "Actual QA PDB changed")
            native[row["pair_id"], row["state"]] = ref["pdb_sha256"]
    source = {k: sha256(p) for k, p in {"design": PROTOCOL, "encoder": Path(__file__),
              "cpu_binding": ROOT/"baselines/prot2chat_encoder_audit.py", "plan": PLAN/"experiment.lock.json",
              "exporter": ROOT/"conformation_grounding/extension_native_20261027.py",
              "native_lock": ROOT/"experiments/native_extension_20261027/extension.lock.json"}.items()}
    source["weights"] = used
    output.mkdir(parents=True, exist_ok=True)
    if (output / "sources.json").exists():
        require(source == load(output/"sources.json"), "Input, weights or feature code changed since caching")
    else:
        dump(output/"sources.json", source)
    cache = output / "cache"
    cache.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    forward, models = cpu_preprocessor(ASSETS, torch)
    require(len(models) == 9, "Unexpected number of active encoder branches")
    calls = Counter()
    def count(index):
        def hook(_model, _args):
            calls[index] += 1
        return hook
    hooks = [model.register_forward_pre_hook(count(i)) for i, model in enumerate(models)]
    projection = np.random.default_rng(20261108).normal(size=(1152, 32)).astype(np.float32) / np.float32(np.sqrt(1152))
    by_pair = defaultdict(list)
    for row in inputs:
        if row["pool"] == "main_development" or (row["pair_id"], "A") in native:
            by_pair[row["pair_id"]].append(row)
    arrays = defaultdict(list)
    samples, eligibility = [], []
    with tempfile.TemporaryDirectory(prefix="pb_native_probe_") as work:
        for n, (pid, rows) in enumerate(sorted(by_pair.items()), 1):
            pair = pairs[pid]
            seq = pair["sequence"]
            dev = pair["pool"] == "main_development"
            atoms = {s: valid_residues(raw, seq) for s, raw in pair["raw_states"].items()}
            spans = windows(atoms["A"].keys() & atoms["B"].keys())
            if not dev:
                require(spans == [(1, len(seq))], "The QA cohort requires complete, uncut input")
            by_window = defaultdict(list)
            skipped = []
            for row in rows:
                i, j = sorted(row["positions"])
                selected = next((w for w in spans if w[0] <= i <= j <= w[1]), None)
                if selected is not None:
                    by_window[selected].append(row)
                elif row["state"] == "A":
                    skipped.append(row["question_id"])
            eligibility.append({"pair_id": pid, "pool": pair["pool"], "full_length": len(seq), "windows": list(by_window),
                                "total_questions": len(rows)//2, "excluded_questions": skipped})
            for (start, end), unit in sorted(by_window.items()):
                for state in ("A", "B"):
                    local = {(p-start+1, a): val for p in range(start, end+1) for a, val in atoms[state][p].items()}
                    body = pdb_text(local).encode("ascii")
                    digest, h = get_projection(body, forward, projection, cache, Path(work), torch)
                    require(h.shape == (end-start+1, 32), "Incorrect residue correspondence")
                    if not dev:
                        require(digest == native[pid, state], "Holdout does not match the actual QA PDB bytes")
                    pooled = np.concatenate((h.mean(axis=0), h.std(axis=0)))
                    for row in unit:
                        if row["state"] != state:
                            continue
                        p, q = row["positions"]
                        i, j = p-start, q-start
                        coords = np.array([local[i+1, "CA"][1], local[j+1, "CA"][1]])
                        require(np.max(np.abs(coords - row["query_coordinates"])) < 1e-6,
                                "State, residue mapping or coordinate disagrees with frozen prompt")
                        arrays["endpoint"].append(endpoint(h, i, j))
                        arrays["wrong"].append(endpoint(h, *wrong_positions(i, j, len(h))))
                        arrays["pooled"].append(pooled)
                        arrays["sequence"].append(seq_feature(seq, p-1, q-1))
                        samples.append({**row, "span": [start, end], "pdb_sha256": digest})
            print(f"{n}/{len(by_pair)} {pid} {len(samples)//2} questions", flush=True)
    for hook in hooks:
        hook.remove()
    require(len({r["request_id"] for r in samples}) == len(samples) and len({r["pair_id"] for r in eligibility}) == 73,
            "Unexpected native cohort or repeated samples")
    require(len(set(calls.values())) <= 1, "Uneven ProteinMPNN branch executions")
    np.savez_compressed(output/"features.npz", **{key: np.asarray(val) for key, val in arrays.items()})
    write_jsonl(output/"samples.jsonl", samples)
    write_jsonl(output/"eligibility.jsonl", eligibility)
    totals = {p: sum(row["pool"] == p for row in samples)//2 for p in ("main_development", "main_heldout")}
    require(totals["main_heldout"] == 146 and totals["main_development"] > 0, "Incompatible native cohort")
    dump(output/"encoding.json", {"questions": totals, "distinct_pdbs": len({r["pdb_sha256"] for r in samples}),
         "uncached_branch_forwards_this_invocation": sum(calls.values()), "cpu_wall_seconds": time.perf_counter()-started,
         "torch": str(torch.__version__), "numpy": np.__version__, "files": {p: sha256(output/p) for p in
         ["sources.json", "samples.jsonl", "features.npz", "eligibility.jsonl"]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT/"native_probe")
    encode(parser.parse_args().output)
