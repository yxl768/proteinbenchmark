"""Week-2 assembly-preserving interface labels, verified from raw CIF independently.

CLI: python -m conformation_grounding.week2_interface prepare|run [--out PATH]
Output is versioned: prepare freezes the protocol; a completed run is immutable.
No downloads, model calls, dataset promotion, or use of protected test candidates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import io
import math
import re
import unittest
from collections import Counter, defaultdict
from pathlib import Path

import gemmi
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from .geometry import CANONICAL, column, read_chain
from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl
from .probe_controls import validate_split

OUT = ROOT / "review/week2_20261025/interface"
BASE = ROOT / "experiments/week1_interface_followup_20261023"
SIDECHAINS = dict(zip(
    CANONICAL,
    ["CB", "CB CG CD NE CZ NH1 NH2", "CB CG OD1 ND2", "CB CG OD1 OD2", "CB SG",
     "CB CG CD OE1 NE2", "CB CG CD OE1 OE2", "", "CB CG ND1 CD2 CE1 NE2",
     "CB CG1 CG2 CD1", "CB CG CD1 CD2", "CB CG CD CE NZ", "CB CG SD CE",
     "CB CG CD1 CD2 CE1 CE2 CZ", "CB CG CD", "CB OG", "CB OG1 CG2",
     "CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2", "CB CG CD1 CD2 CE1 CE2 CZ OH", "CB CG1 CG2"]))

PROTOCOL = {
    "version": "week2_interface_v1",
    "scope": "One existing selected development pair, 1HHP/1HSG; no new sample search, no formal scoring or biological approval.",
    "assembly": "Explicit biological assembly 1; preserve complex relative positions; Gemmi merge_dist=0; never independently superpose chains or replace assembly with ASU.",
    "identity": "Exactly two canonical protein chains, complete chemical sequence and per-chain disulfide topology identical across states; no modified residues/covalent adducts; source and split checks before geometry.",
    "homodimer_metric": "Unordered sequence positions i<=j; minimum of distance(chain1_i,chain2_j) and distance(chain1_j,chain2_i). For heavy atoms each component is the complete residue heavy-atom minimum. This is an OR across equivalent chain directions, not unique directed chain identity.",
    "CA": {"cutoff": 8.0, "clear_contact_max": 7.5, "clear_noncontact_min": 8.5,
           "stable_delta_max": 0.5, "max_stable_distance": 16.0,
           "origin": "Week-1 interface protocol unchanged. Its 7.5/8.5 buffer differs from core intrachain CA 7/9; labels must retain task identity."},
    "heavy": {"cutoff": 4.5, "clear_contact_max": 4.0, "clear_noncontact_min": 5.0,
              "stable_delta_max": 0.5, "max_stable_distance": 10.0,
              "atom_sets": "All required canonical heavy atoms N CA C O plus sidechain; last full-sequence residue additionally requires OXT. No hydrogen, ligand, ion or water. Each required atom must have one full-occupancy unambiguous record in every chain and state. Missing, unknown, partial occupancy, duplicated, altloc or unexpected heavy atoms quarantine the full residue across all states, never silently intersect atom sets.",
              "meaning": "Complete local polymer-residue contact, not protein-ligand contact, pocket openness, BSA, affinity or full-interface completeness."},
    "enumeration": "All unordered full-sequence pairs; all observations including uncertainty and missingness retained. Clear changed labels eligible; clear stable labels additionally require |delta|<=0.5 and task-specific maxdistance. No label balancing or model-based selection.",
    "verification": "NumPy on Gemmi assembly vs separately parsed raw CIF, independently composed scalar assembly matrices and math.dist. Independent label decision tree; per-row global SE(3), each-state chain swap and state A/B reversal. Tolerance 1e-4 Angstrom (assembly matrices rounded in deposited CIF).",
    "region_count": "Fixed full sequence-position set shared by states. Count symmetric residue pairs under cutoff; this is not a count of physical directed atom contacts. Report eligible clear subset separately from all computable nominal labels.",
    "BSA": "Deferred: not needed for basic contact labels; full atom completeness is a prerequisite, no missing-sidechain imputation or misleading whole-interface area.",
    "formal_test_authorized": False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def operations(expression):
    groups = re.findall(r"\(([^)]+)\)", expression) or [expression]
    parts = []
    for group in groups:
        opts = []
        for val in group.split(","):
            val = val.strip()
            if re.fullmatch(r"\d+-\d+", val):
                lo, hi = map(int, val.split("-")); opts.extend(str(n) for n in range(lo, hi + 1))
            else:
                opts.append(val)
        parts.append(opts)
    return list(itertools.product(*parts))


def scalar_transform(x, matrix, vector):
    return tuple(sum(float(matrix[i][j]) * float(x[j]) for j in range(3)) + float(vector[i]) for i in range(3))


def independent_operations(doc, assembly, label):
    """Independent scalar composition, rightmost operation acts first."""
    ids = column(doc, "_pdbx_struct_oper_list.id")
    table = {key: ([[float(column(doc, f"_pdbx_struct_oper_list.matrix[{i}][{j}]")[n]) for j in (1, 2, 3)] for i in (1, 2, 3)],
                   [float(column(doc, f"_pdbx_struct_oper_list.vector[{i}]")[n]) for i in (1, 2, 3)]) for n, key in enumerate(ids)}
    result = []
    for aid, expr, labels in zip(column(doc, "_pdbx_struct_assembly_gen.assembly_id"), column(doc, "_pdbx_struct_assembly_gen.oper_expression"), column(doc, "_pdbx_struct_assembly_gen.asym_id_list")):
        if aid != str(assembly) or label not in labels.split(","):
            continue
        for combo in operations(expr):
            # Transform origin and basis vectors by successive right-to-left operations.
            points = [(0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]
            for key in reversed(combo):
                points = [scalar_transform(p, *table[key]) for p in points]
            vector = points[0]
            matrix = [[points[j+1][i]-vector[i] for j in range(3)] for i in range(3)]
            array = np.array(matrix)
            require(np.max(np.abs(array.T @ array - np.eye(3))) < 1e-4 and abs(np.linalg.det(array)-1) < 1e-4, "improper assembly operation")
            if not any(np.max(np.abs(array-np.array(r[1]))) < 1e-9 and math.dist(vector, r[2]) < 1e-9 for r in result):
                result.append(("*".join(combo), matrix, vector))
    require(result, "no explicit biological assembly operation")
    return result


def expected_atoms(residue, last=False):
    require(residue in SIDECHAINS, "noncanonical residue")
    return set(("N CA C O " + SIDECHAINS[residue] + (" OXT" if last else "")).split())


def assess_atoms(records, expected):
    groups = defaultdict(list)
    for row in records:
        if row["element"] not in ("H", "D"):
            groups[row["name"]].append(row)
    reasons = []
    if expected - groups.keys(): reasons.append("missing_required_heavy_atom")
    if groups.keys() - expected: reasons.append("unexpected_heavy_atom")
    if any(len(items) != 1 for items in groups.values()): reasons.append("duplicate_atom")
    if any(r["alt"] not in (".", "?", "", "\x00") for items in groups.values() for r in items): reasons.append("alternative_conformation")
    if any(not math.isfinite(r["occupancy"]) or not 0. <= r["occupancy"] <= 1. or abs(r["occupancy"]-1.) > 1e-6 for items in groups.values() for r in items): reasons.append("partial_occupancy")
    if any(not all(math.isfinite(v) for v in r["xyz"]) for items in groups.values() for r in items): reasons.append("nonfinite_coordinate")
    return sorted(set(reasons)), {name: items[0] for name, items in groups.items() if len(items) == 1}


def raw_records(doc, auth):
    n = len(column(doc, "_atom_site.id")); fields = {}
    for short, key, default in [("auth", "auth_asym_id", "?"), ("label", "label_asym_id", "?"), ("pos", "label_seq_id", "?"),
             ("name", "label_atom_id", "?"), ("element", "type_symbol", "?"), ("alt", "label_alt_id", "."),
             ("occupancy", "occupancy", "1"), ("model", "pdbx_PDB_model_num", "1"), ("auth_seq", "auth_seq_id", "?"),
             ("ins", "pdbx_PDB_ins_code", "?"), ("mon", "label_comp_id", "?"), ("atom_site_id", "id", "?")]:
        fields[short] = column(doc, "_atom_site." + key, n, default)
    xyz = [column(doc, "_atom_site.Cartn_" + c, n) for c in "xyz"]
    records = defaultdict(list)
    for i in range(n):
        if fields["auth"][i] != auth or fields["model"][i] != "1" or not fields["pos"][i].isdigit(): continue
        row = {name: values[i] for name, values in fields.items()}
        row["xyz"] = tuple(float(axis[i]) for axis in xyz); row["occupancy"] = float(row["occupancy"])
        row["pos"] = int(row["pos"]); records[row["pos"]].append(row)
    return records


def build_state(path, assembly_id, protected_sequences):
    doc = MMCIF2Dict(str(path)); doc_models = set(column(doc, "_atom_site.pdbx_PDB_model_num"))
    require(doc_models == {"1"}, "multiple or unsupported models")
    auths = sorted({a for a, p in zip(column(doc, "_atom_site.auth_asym_id"), column(doc, "_atom_site.label_seq_id")) if p.isdigit()})
    # Exact sequence holdout check uses metadata only, before read_chain constructs coordinates.
    for auth in auths:
        entities = {e for a, e, p in zip(column(doc, "_atom_site.auth_asym_id"), column(doc, "_atom_site.label_entity_id"), column(doc, "_atom_site.label_seq_id")) if a == auth and p.isdigit()}
        require(len(entities) == 1, "ambiguous polymer entity")
        entity = next(iter(entities)); mons = defaultdict(set)
        for e, p, mon in zip(column(doc, "_entity_poly_seq.entity_id"), column(doc, "_entity_poly_seq.num"), column(doc, "_entity_poly_seq.mon_id")):
            if e == entity: mons[int(p)].add(mon)
        require(mons and sorted(mons) == list(range(1, max(mons)+1)), "incomplete polymer metadata")
        require(all(len(v) == 1 and next(iter(v)) in CANONICAL for v in mons.values()), "noncanonical or heterogeneous polymer")
        sequence = "".join(CANONICAL[next(iter(mons[p]))] for p in sorted(mons))
        require(hashlib.sha256(sequence.encode()).hexdigest() not in protected_sequences, "protected sequence")
    # Chemistry validation rejects modifications/covalent adducts and records disulfides.
    parsed = {auth: read_chain(path, {"kind": "auth", "chain": auth}) for auth in auths}
    require(all(hashlib.sha256(p["sequence"].encode()).hexdigest() not in protected_sequences for p in parsed.values()), "protected sequence")
    raw = {auth: raw_records(doc, auth) for auth in auths}
    structure = gemmi.read_structure(str(path)); structure.transform_to_assembly(str(assembly_id), gemmi.HowToNameCopiedChain.AddNumber, merge_dist=0.)
    output = {}; coord_error = 0.; atom_verifications = 0
    for chain in structure[0]:
        if not any(r.entity_type == gemmi.EntityType.Polymer for r in chain): continue
        origins = [a for a in auths if re.fullmatch(re.escape(a)+r"\d+", chain.name)]
        require(len(origins) == 1, "ambiguous assembly origin")
        auth = origins[0]; base = parsed[auth]
        lookup = {}
        for pos, rows in raw[auth].items():
            keys = {(r["auth_seq"], "" if r["ins"] in ("?", ".") else r["ins"]) for r in rows}
            require(len(keys) == 1, "ambiguous author residue mapping")
            key = next(iter(keys)); require(key not in lookup, "duplicate author residue mapping"); lookup[key] = pos
        gemmi_atoms = defaultdict(list)
        for residue in chain:
            pos = lookup.get((str(residue.seqid.num), residue.seqid.icode.strip()))
            if pos is None or residue.entity_type != gemmi.EntityType.Polymer: continue
            for atom in residue:
                gemmi_atoms[pos].append({"name": atom.name, "xyz": (atom.pos.x, atom.pos.y, atom.pos.z), "element": atom.element.name,
                                         "occupancy": float(atom.occ), "alt": atom.altloc})
        usable_ca = {}
        for pos, rows in raw[auth].items():
            ca = [r for r in rows if r["name"] == "CA"]
            if not assess_atoms(ca, {"CA"})[0]: usable_ca[pos] = ca[0]
        require(usable_ca, "no usable CA for operation identity")
        candidates = independent_operations(doc, assembly_id, base["metadata"]["label_chain"])
        matches = []
        for operation, matrix, vector in candidates:
            errs = []
            for pos, row in usable_ca.items():
                gca = [r for r in gemmi_atoms[pos] if r["name"] == "CA"]
                require(len(gca) == 1, "Gemmi CA ambiguity")
                errs.append(math.dist(gca[0]["xyz"], scalar_transform(row["xyz"], matrix, vector)))
            if max(errs) < 1e-4: matches.append((operation, matrix, vector))
        require(len(matches) == 1, "assembly matrix not uniquely verified")
        operation, matrix, vector = matches[0]
        residues = {}; mapping = {}
        for pos, mon in enumerate(base["chemical_sequence"], 1):
            rr = raw[auth].get(pos, []); gg = gemmi_atoms.get(pos, [])
            require(all(r["mon"] == mon for r in rr), "coordinate chemical mismatch")
            expect = expected_atoms(mon, pos == len(base["sequence"]))
            reasons, atommap = assess_atoms(rr, expect)
            greasons, gmap = assess_atoms(gg, expect)
            require(bool(reasons) == bool(greasons), "parser completeness disagreement")
            ca_raw = [r for r in rr if r["name"] == "CA"]; ca_gemmi = [r for r in gg if r["name"] == "CA"]
            careasons, camap = assess_atoms(ca_raw, {"CA"}); gcareasons, gcmap = assess_atoms(ca_gemmi, {"CA"})
            require(bool(careasons) == bool(gcareasons), "parser CA usability disagreement")
            item = {"residue_name": mon, "heavy_reasons": reasons, "CA_reasons": careasons, "expected_atoms": sorted(expect)}
            for metric, primary, independent, keep in [("CA", gcmap, camap, not careasons), ("heavy", gmap, atommap, not reasons)]:
                if not keep: continue
                names = sorted(primary); a = [primary[name]["xyz"] for name in names]
                b = [scalar_transform(independent[name]["xyz"], matrix, vector) for name in names]
                errs = [math.dist(x, y) for x, y in zip(a, b)]
                require(max(errs) < 1e-4, "raw-matrix vs Gemmi atom-coordinate mismatch")
                coord_error = max(coord_error, max(errs)); atom_verifications += len(names)
                item[metric] = {"names": names, "primary": a, "independent": b}
                mapping[str(pos)+"/"+metric] = {name: {"raw_atom_site_id": independent[name]["atom_site_id"], "auth_seq_id": independent[name]["auth_seq"], "insertion_code": independent[name]["ins"], "raw_xyz": independent[name]["xyz"], "assembly_xyz": primary[name]["xyz"]} for name in names}
            residues[pos] = item
        output[chain.name] = {"sequence": base["sequence"], "chemical_sequence": base["chemical_sequence"], "topology": base["metadata"]["disulfide_topology"],
                              "origin_auth": auth, "label_chain": base["metadata"]["label_chain"], "operation": {"id": operation, "matrix": matrix, "vector": vector}, "residues": residues, "mapping": mapping}
    return output, {"max_coordinate_error_angstrom": coord_error, "atom_coordinate_checks": atom_verifications}


def validate_pair(states):
    require(all(len(s) == 2 for s in states), "requires explicit two-polymer biological assembly")
    chains = [c for state in states for c in state.values()]
    require(len({c["sequence"] for c in chains}) == 1, "partner or target sequence mismatch")
    require(all(c["chemical_sequence"] == chains[0]["chemical_sequence"] for c in chains), "chemical sequence mismatch")
    require(all(c["topology"] == chains[0]["topology"] for c in chains), "disulfide topology mismatch")
    return len(chains[0]["sequence"])


def minimum_numpy(first, second):
    a, b = np.array(first), np.array(second)
    require(a.ndim == b.ndim == 2 and a.shape[1:] == b.shape[1:] == (3,) and len(a) and len(b), "empty or malformed coordinate set")
    require(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite coordinate")
    values = np.sqrt(np.sum((a[:, None, :] - b[None, :, :])**2, axis=2))
    where = np.unravel_index(int(values.argmin()), values.shape)
    return float(values[where]), [int(x) for x in where]


def minimum_scalar(first, second):
    # Separate scalar implementation, no NumPy or shared minimum helper.
    require(len(first) > 0 and len(second) > 0, "empty coordinate set")
    for points in (first, second):
        for point in points:
            require(len(point) == 3, "malformed coordinate set")
            require(all(math.isfinite(x) for x in point), "nonfinite coordinate")
    best = math.inf; witness = None
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            value = math.dist(a, b)
            if value < best: best, witness = value, [i, j]
    return best, witness


def classify_primary(a, b, protocol):
    require(all(math.isfinite(d) and d >= 0 for d in (a, b)), "invalid distance")
    require(all(math.isfinite(protocol[k]) for k in ("cutoff", "clear_contact_max", "clear_noncontact_min", "stable_delta_max", "max_stable_distance")), "invalid protocol")
    require(0 <= protocol["clear_contact_max"] < protocol["cutoff"] < protocol["clear_noncontact_min"] and protocol["stable_delta_max"] >= 0 and protocol["max_stable_distance"] >= protocol["clear_noncontact_min"], "invalid protocol")
    ac, bc = a < protocol["cutoff"], b < protocol["cutoff"]
    label = {(True, True): "retained", (False, False): "absent", (False, True): "gained", (True, False): "lost"}[(ac, bc)]
    clear = all(d <= protocol["clear_contact_max"] or d >= protocol["clear_noncontact_min"] for d in (a, b))
    status = "eligible" if clear else "quarantined_threshold_buffer"
    if clear and label in ("retained", "absent") and (abs(b-a) > protocol["stable_delta_max"] or max(a, b) > protocol["max_stable_distance"]):
        status = "provisional_outside_stable_control_policy"
    return label, status


def classify_independent(a, b, protocol):
    # Deliberately does not call primary classifier or a common decision helper.
    if not math.isfinite(a) or not math.isfinite(b) or a < 0 or b < 0:
        raise ValueError("invalid distance")
    for key in ("cutoff", "clear_contact_max", "clear_noncontact_min", "stable_delta_max", "max_stable_distance"):
        if not math.isfinite(protocol[key]): raise ValueError("invalid protocol")
    if protocol["clear_contact_max"] < 0 or protocol["clear_contact_max"] >= protocol["cutoff"] or protocol["cutoff"] >= protocol["clear_noncontact_min"] or protocol["stable_delta_max"] < 0 or protocol["max_stable_distance"] < protocol["clear_noncontact_min"]:
        raise ValueError("invalid protocol")
    if a >= protocol["cutoff"]:
        label = "gained" if b < protocol["cutoff"] else "absent"
    else:
        label = "retained" if b < protocol["cutoff"] else "lost"
    if (protocol["clear_contact_max"] < a < protocol["clear_noncontact_min"] or protocol["clear_contact_max"] < b < protocol["clear_noncontact_min"]):
        status = "quarantined_threshold_buffer"
    elif label == "gained" or label == "lost":
        status = "eligible"
    elif abs(a-b) <= protocol["stable_delta_max"] and a <= protocol["max_stable_distance"] and b <= protocol["max_stable_distance"]:
        status = "eligible"
    else:
        status = "provisional_outside_stable_control_policy"
    return label, status


def symmetric_measure(chains, i, j, metric, independent=False):
    function = minimum_scalar if independent else minimum_numpy
    key = "independent" if independent else "primary"
    components, witnesses = [], []
    for p, q in ((i, j), (j, i)):
        a = chains[0]["residues"][p][metric]; b = chains[1]["residues"][q][metric]
        value, indices = function(a[key], b[key]); components.append(value)
        witnesses.append({"positions": [p, q], "atoms": [a["names"][indices[0]], b["names"][indices[1]]]})
    index = min(range(2), key=lambda k: components[k])
    return components[index], components, witnesses


def transformed_chains(chains):
    # Exact proper cyclic rotation plus translation; same transform for whole complex.
    matrix = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]; vector = [19.125, -7.5, 33.75]
    result = []
    for chain in chains:
        residues = {}
        for pos, residue in chain["residues"].items():
            item = {}
            for metric in ("CA", "heavy"):
                if metric in residue:
                    item[metric] = {"names": residue[metric]["names"], "primary": [scalar_transform(x, matrix, vector) for x in residue[metric]["primary"]]}
            residues[pos] = item
        result.append({"residues": residues})
    return result


def inputs():
    paths = [BASE/"exports/questions.jsonl", BASE/"exports/accepted_candidates.tsv", BASE/"exports/exports.lock.json",
             BASE/"protocol.json", BASE/"additional_sources/symmetry_amendment.json",
             BASE/"curated_hiv_protease/assemblies/hiv_panel_01.json"]
    for pdb in ("1HHP", "1HSG"):
        p = BASE/"curated_hiv_protease/source_cache"/(pdb+".cif")
        paths.extend([p, p.with_suffix(".cif.source.json")])
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def prepare(out):
    require(not (out/"protocol.json").exists(), "protocol already exists; choose a new --out")
    frozen = dict(PROTOCOL, frozen_at_utc=stamp(), input_hashes=inputs())
    dump(out/"protocol.json", frozen)
    dump(out/"protocol.lock.json", {"protocol_sha256": sha256(out/"protocol.json")})
    print({"protocol_frozen": str(out/"protocol.json")})


def run(out):
    require(not (out/"results.lock.json").exists(), "completed output is immutable; choose new --out")
    require(sha256(out/"protocol.json") == load(out/"protocol.lock.json")["protocol_sha256"], "protocol changed")
    protocol = load(out/"protocol.json")
    require(protocol["input_hashes"] == inputs(), "protected source changed")
    for name, digest in load(BASE/"exports/exports.lock.json")["files"].items():
        require(sha256(BASE/"exports"/name) == digest, "week1 export changed")
    test_stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromName("tests.test_week2_interface")
    test_result = unittest.TextTestRunner(stream=test_stream, verbosity=2).run(suite)
    (out/"tests.log").write_text(test_stream.getvalue(), encoding="utf-8")
    test_summary = {"tests_run": test_result.testsRun, "failures": len(test_result.failures), "errors": len(test_result.errors), "skipped": len(test_result.skipped), "passed": test_result.wasSuccessful()}
    dump(out/"tests.json", test_summary); require(test_result.wasSuccessful(), "interface unit tests failed")
    split = validate_split(); protected_ids = {p.upper() for r in split if r["split"] == "test_candidate" for p in r["pdb_ids"]}
    protected_seq = {r["sequence_group_id"] for r in split if r["split"] == "test_candidate"}
    require(not {"1HHP", "1HSG"} & protected_ids, "protected PDB")
    splitdir = ROOT/"splits/family_holdout_v2"
    dump(out/"split_guard_hashes.json", {p.relative_to(ROOT).as_posix(): sha256(p) for p in splitdir.rglob("*") if p.is_file()})
    states, assembly_checks = [], []
    for pdb in ("1HHP", "1HSG"):
        path = BASE/"curated_hiv_protease/source_cache"/(pdb+".cif")
        require(sha256(path) == load(path.with_suffix(".cif.source.json"))["sha256"], "CIF provenance mismatch")
        state, check = build_state(path, "1", protected_seq); states.append(state); assembly_checks.append(check)
    length = validate_pair(states); chains = [list(s.values()) for s in states]
    transformed = [transformed_chains(s) for s in chains]
    dump(out/"assembly_atom_mapping.json", {pdb: state for pdb, state in zip(("1HHP", "1HSG"), states)})
    residues = []
    for pos in range(1, length+1):
        row = {"position": pos, "states": {}}
        for label, state in zip(("A", "B"), states):
            row["states"][label] = {name: {key: residue[key] for key in ("residue_name", "CA_reasons", "heavy_reasons", "expected_atoms")} for name, chain in state.items() for residue in [chain["residues"][pos]]}
        row["CA_eligible"] = all("CA" in c["residues"][pos] for s in chains for c in s)
        row["heavy_eligible"] = all("heavy" in c["residues"][pos] for s in chains for c in s)
        residues.append(row)
    write_jsonl(out/"residue_observability.jsonl", residues)
    summaries, metrics, errors = {}, {}, {}; control_counts = Counter()
    for metric in ("CA", "heavy"):
        rows = []; worst = 0.; worst_se3 = 0.; eligibility = {r["position"] for r in residues if r[metric+"_eligible"]}
        for i in range(1, length+1):
            for j in range(i, length+1):
                row = {"question_id": f"w2_interface_{metric}_{i:03d}_{j:03d}", "source_pair_id": "w1_interface_001", "metric": metric, "positions": [i, j]}
                if i not in eligibility or j not in eligibility:
                    row.update(status="quarantined_missing_or_ambiguous_residue", label=None, reasons="See residue_observability; full residue excluded, no common-atom shortcut")
                    rows.append(row); continue
                primary = [symmetric_measure(s, i, j, metric) for s in chains]
                independent = [symmetric_measure(s, i, j, metric, True) for s in chains]
                a, b = [x[0] for x in primary]; ai, bi = [x[0] for x in independent]
                label, status = classify_primary(a, b, protocol[metric]); verify = classify_independent(ai, bi, protocol[metric])
                err = max(abs(a-ai), abs(b-bi)); require(err < 1e-4 and (label, status) == verify, "independent geometry/label disagreement")
                worst = max(worst, err); control_counts[metric+"_independent_pair_recomputations"] += 1
                for n in (0, 1):
                    swap = symmetric_measure(list(reversed(chains[n])), i, j, metric)[0]
                    require(abs(swap-primary[n][0]) < 1e-8, "chain-swap invariance failure")
                    moved = symmetric_measure(transformed[n], i, j, metric)[0]
                    moved_error = abs(moved-primary[n][0]); require(moved_error < 1e-8, "whole-assembly SE3 failure")
                    worst_se3 = max(worst_se3, moved_error)
                    control_counts[metric+"_chain_swap_checks"] += 1; control_counts[metric+"_SE3_checks"] += 1
                reverse = classify_independent(bi, ai, protocol[metric]); expected_reverse = {"gained":"lost", "lost":"gained", "retained":"retained", "absent":"absent"}[label]
                require(reverse == (expected_reverse, status) and abs((bi-ai)+(a-b)) < 1e-4, "A/B reverse failure")
                control_counts[metric+"_AB_reversal_checks"] += 1
                row.update(status=status, label=label, distance_A_angstrom=a, distance_B_angstrom=b, delta_angstrom=b-a,
                           independent_distance_A_angstrom=ai, independent_distance_B_angstrom=bi, independent_label=verify[0], independent_status=verify[1],
                           directional_distances_A_angstrom=primary[0][1], directional_distances_B_angstrom=primary[1][1], witnesses_A=primary[0][2], witnesses_B=primary[1][2],
                           independent_error_angstrom=err, controls_passed=True)
                rows.append(row)
        write_jsonl(out/(metric.lower()+"_all_pairs.jsonl"), rows)
        write_jsonl(out/(metric.lower()+"_eligible_labels.jsonl"), [r for r in rows if r["status"] == "eligible"])
        computable = [r for r in rows if r["label"] is not None]
        summaries[metric] = {"full_sequence_residue_pairs": len(rows), "common_complete_positions": len(eligibility), "computable_pairs": len(computable),
            "status_counts": dict(Counter(r["status"] for r in rows)), "all_computable_label_counts": dict(Counter(r["label"] for r in computable)),
            "eligible_label_counts": dict(Counter(r["label"] for r in rows if r["status"] == "eligible")),
            "max_independent_error_angstrom": worst, "max_SE3_error_angstrom": worst_se3,
            "fixed_region_contact_count_A": sum(r["distance_A_angstrom"] < protocol[metric]["cutoff"] for r in computable),
            "fixed_region_contact_count_B": sum(r["distance_B_angstrom"] < protocol[metric]["cutoff"] for r in computable),
            "fixed_region_positions": sorted(eligibility), "full_sequence_position_coverage": len(eligibility) == length,
            "count_semantics": "Symmetric unordered residue-position contacts over the same observable positions; not physical directed contact multiplicity or BSA"}
        metrics[metric] = rows
    old_questions = read_jsonl(BASE/"exports/questions.jsonl"); rechecks = []
    for q in old_questions:
        row = next(r for r in metrics["CA"] if r["positions"] == q["unordered_sequence_positions"])
        err = max(abs(row["distance_"+s+"_angstrom"]-q["distance_"+s+"_angstrom"]) for s in ("A", "B"))
        require(err < 1e-4 and row["label"] == q["label"] and row["status"] == "eligible", "frozen week1 question mismatch")
        rechecks.append({"original_question_id": q["question_id"], "week2_question_id": row["question_id"], "label": row["label"], "max_error_angstrom": err, "passed": True})
    write_jsonl(out/"week1_question_recheck.jsonl", rechecks)
    summary = {"created_at_utc": stamp(), "protocol_sha256": sha256(out/"protocol.json"), "unique_structure_pairs": 1, "exact_sequence_groups": 1,
        "source_pair": "1HHP/1HSG", "assembly_ids": ["1", "1"], "assembly_chain_names": [list(s) for s in states],
        "sequence_length": length, "assembly_checks": assembly_checks, "metrics": summaries, "control_counts": dict(control_counts),
        "controls_total": sum(control_counts.values()), "control_failures": 0, "week1_questions_verified": len(rechecks),
        "tests": test_summary,
        "residue_pair_count_is_not_independent_sample_count": True, "full_BSA_labels": 0, "human_approved": False,
        "formal_test_authorized": False, "GPU_hours": 0, "model_API_calls": 0,
        "scope": "Single-family local development labels. All computable candidates independently recomputed. Incomplete residue pairs explicitly quarantined; no full-heavy-interface, affinity, biological-state or generalization claim."}
    dump(out/"summary.json", summary)
    ca, heavy = summaries["CA"], summaries["heavy"]
    report = f"""# 第2周：生物装配界面基本标签与独立验证

已对现有 1HHP/1HSG 一对同序列 HIV 蛋白酶的 biological assembly 1 完成真实计算。两个状态都保持整体复合物坐标，不把不对称单元替代装配、不分别拟合两条链。1HHP 的第二条蛋白链来自生物装配操作。所有输入哈希、原始 atom_site ID、作者编号、装配矩阵和原子证据均保存。

## 结果

| 轨道 | 全部无序位置对 | 可独立复算 | 符合清晰标签/稳定对照条件 | 阈值缓冲区隔离 | 原子不完整隔离 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 跨链 Cα | {ca['full_sequence_residue_pairs']} | {ca['computable_pairs']} | {ca['status_counts'].get('eligible',0)} | {ca['status_counts'].get('quarantined_threshold_buffer',0)} | {ca['status_counts'].get('quarantined_missing_or_ambiguous_residue',0)} |
| 跨链最小重原子 | {heavy['full_sequence_residue_pairs']} | {heavy['computable_pairs']} | {heavy['status_counts'].get('eligible',0)} | {heavy['status_counts'].get('quarantined_threshold_buffer',0)} | {heavy['status_counts'].get('quarantined_missing_or_ambiguous_residue',0)} |

其他已计算条目保留为 provisional_outside_stable_control_policy；它们有确定的名义几何标签，但不符合本协议稳定对照选择条件。完整逐对表保留它们，不把已算值误报为缺失或删除。

Cα 清晰子集标签分布：{ca['eligible_label_counts']}。重原子清晰子集标签分布：{heavy['eligible_label_counts']}。原9题全部复算一致；Cα 最大独立误差 {ca['max_independent_error_angstrom']:.3g} Å，重原子 {heavy['max_independent_error_angstrom']:.3g} Å。{sum(control_counts.values())} 项逐对独立复算、整体 SE(3)、两态链交换及 A/B 反转检查全部通过；{test_summary['tests_run']} 项边界/反例测试通过。

生成器使用 Gemmi biological assembly（merge_dist=0）和 NumPy；复算器独立读取原CIF，通过标量矩阵组合得到坐标，使用 math.dist，并用另一套分支单独判定标签。复算覆盖全部可计算候选，并非仅导出的9题。旋转平移施加于整个复合物；同源链在每态交换不改变对称任务答案。

## 定义与隔离

同源二聚体中的题目是无序位置 {{i,j}} 的两种跨链方向最小距离；保留两种方向和获胜原子证据。不是为等价链臆造唯一有向对应。Cα cutoff 为8 Å、缓冲区为7.5–8.5 Å，沿用第1周界面协议，**不同于核心链内Cα轨的7–9 Å**。重原子另用4.5 Å cutoff、4.0–5.0 Å缓冲区，二者不可混用。

重原子要求同一位置在两态两条链上都有全部规范残基重原子，且无备选构象、重复原子或非全占有率；C端还要求OXT。任一原子缺失就隔离该整个位置，不取共同剩余原子伪装完整残基。可用位置 {heavy['common_complete_positions']}/99。见 residue_observability.jsonl 中逐状态、逐链原因。

固定区域按相同可观察位置集合计算对称残基接触数：Cα A={ca['fixed_region_contact_count_A']}、B={ca['fixed_region_contact_count_B']}；重原子 A={heavy['fixed_region_contact_count_A']}、B={heavy['fixed_region_contact_count_B']}。这是对称无序残基对的名义接触数，含阈值附近项；不是物理有向接触倍数、结合能或埋藏面积。清晰稳定子集与这些原始统计分开保存。

**范围限制：只有1对、1个序列组，位置对数量不是独立蛋白样本数。** 所有结果为开发几何标签，未执行模型评测、未解除正式测试保护、没有真人签名。原子完整性不足的局部条目已明确隔离；本轮不输出BSA或全重原子界面结论。口袋体积与位点解释不由这些跨链距离推导。

## 文件与复现

- protocol.json：在本轮测量前冻结的协议与输入哈希。
- ca_all_pairs.jsonl / heavy_all_pairs.jsonl：全部位置对及排除/暂存状态。
- ca_eligible_labels.jsonl / heavy_eligible_labels.jsonl：按冻结协议保留的基本标签。
- assembly_atom_mapping.json：原始原子ID、独立矩阵及装配坐标；residue_observability.jsonl：缺失/歧义证据。
- week1_question_recheck.jsonl：原9题逐题复核；summary.json、tests.json、results.lock.json：统计和完整性证据。

复现到新目录：`python -m conformation_grounding.week2_interface prepare --out review/week2_interface_recheck`，随后 `python -m conformation_grounding.week2_interface run --out review/week2_interface_recheck`。已完成目录拒绝覆盖。
"""
    (out/"report.md").write_text(report, encoding="utf-8")
    dump(out/"results.lock.json", {"created_at_utc": stamp(), "script_sha256": sha256(__file__),
        "dependencies": {p: sha256(ROOT/p) for p in ("conformation_grounding/geometry.py", "conformation_grounding/probe_controls.py", "conformation_grounding/io.py", "tests/test_week2_interface.py")},
        "inputs": protocol["input_hashes"], "files": {p.relative_to(out).as_posix(): sha256(p) for p in out.rglob("*") if p.is_file() and p.name != "results.lock.json"}})
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("action", choices=("prepare", "run")); parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(); {"prepare": prepare, "run": run}[args.action](args.out)
