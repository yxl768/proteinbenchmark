"""Build first-model Cα tables and residue maps from the locked mmCIF cache."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import gemmi


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_jsonl(path, rows):
    with path.open("wb") as binary:
        with gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def value(field):
    return gemmi.cif.as_string(field) if field is not None else ""


def records(block, prefix, columns):
    for row in block.find(prefix, columns):
        yield tuple(value(field) for field in row)


def extract(ref, source_root, sequences):
    path = source_root / ref["source_path"]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError(f"mmCIF checksum mismatch: {path}")
    block = gemmi.cif.read_string(raw).sole_block()
    pdb = ref["pdb_id"]
    if value(block.find_value("_entry.id")).upper() != pdb:
        raise ValueError(f"mmCIF entry ID mismatch: {path}")
    revision_dates = block.find_values("_pdbx_audit_revision_history.revision_date")
    ref["archive_revision_date"] = max(map(value, revision_dates), default="")
    entities = {}
    for entity, kind, sequence in records(
        block, "_entity_poly.", ["entity_id", "type", "pdbx_seq_one_letter_code_can"]
    ):
        if kind.lower().startswith("polypeptide") and sequence:
            entities[entity] = "".join(sequence.split())

    selected = {chain["label_asym_id"]: chain["sequence_sha256"] for chain in ref["selected_chains"]}
    chain_sequences = {}
    forward = defaultdict(list)
    reverse = defaultdict(lambda: defaultdict(set))
    seen_residues = set()
    for chain, entity, pos, mon, pdb_num, auth_num, auth_chain, ins in records(
        block,
        "_pdbx_poly_seq_scheme.",
        ["asym_id", "entity_id", "seq_id", "mon_id", "pdb_seq_num", "auth_seq_num", "pdb_strand_id", "pdb_ins_code"],
    ):
        if chain not in selected or entity not in entities:
            continue
        seq = entities[entity]
        digest = chain_sequences.setdefault(chain, hashlib.sha256(seq.encode("ascii")).hexdigest())
        if digest != selected[chain]:
            raise ValueError(f"Selected sequence mismatch: {pdb} {chain}")
        sequences.setdefault(digest, {"sequence": seq, "members": set()})["members"].add((pdb, chain))
        key = (chain, int(pos))
        entry = (chain, int(pos), mon, auth_chain, auth_num, ins, pdb_num)
        if entry not in seen_residues:
            forward[chain].append(list(entry[1:]))
            seen_residues.add(entry)
        if auth_chain and auth_num:
            reverse[auth_chain][(auth_num, ins)].add(key)

    missing = selected.keys() - chain_sequences.keys()
    if missing:
        raise ValueError(f"Selected chains missing from residue scheme: {pdb} {sorted(missing)}")

    coordinates = defaultdict(list)
    model = value(next(iter(block.find_values("_atom_site.pdbx_PDB_model_num")), None)) or "1"
    for atom, chain, pos, alt, occ, x, y, z, model_id in records(
        block,
        "_atom_site.",
        ["label_atom_id", "label_asym_id", "label_seq_id", "label_alt_id", "occupancy",
         "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"],
    ):
        if atom == "CA" and chain in selected and pos and model_id == model:
            coordinates[chain].append([int(pos), alt, float(occ) if occ else None, float(x), float(y), float(z)])
    structure = {
        "pdb_id": pdb, "model": model, "sequence_sha256_by_label_asym_id": chain_sequences,
        "ca_by_label_asym_id": dict(coordinates),
    }
    mapping = {
        "pdb_id": pdb,
        "label_to_author": dict(forward),
        "author_to_label": {
            chain: [[num, ins, sorted(keys)] for (num, ins), keys in sorted(positions.items())]
            for chain, positions in sorted(reverse.items())
        },
    }
    return structure, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Root of the original mmCIF archive")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    root = directory.parents[1]
    ref_path = directory / "raw_sources.json"
    refs = read_json(ref_path)
    sequences = {}
    structures = []
    mappings = []
    for index, ref in enumerate(refs, 1):
        structure, mapping = extract(ref, args.source_root, sequences)
        structures.append(structure)
        mappings.append(mapping)
        if index % 100 == 0:
            print(f"Verified {index}/{len(refs)} mmCIF files", flush=True)
    groups = [
        {"sequence_sha256": digest, "sequence": entry["sequence"], "members": sorted(entry["members"])}
        for digest, entry in sorted(sequences.items())
    ]
    write_jsonl(directory / "normalized_ca.jsonl.gz", structures)
    write_jsonl(root / "mapping/20261230/residue_crosswalk.jsonl.gz", mappings)
    write_jsonl(root / "data_manifest/20261230/exact_sequence_groups.jsonl.gz", groups)
    ref_path.write_text(json.dumps(refs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(structures)} structures, {len(groups)} exact sequence groups")


if __name__ == "__main__":
    main()
