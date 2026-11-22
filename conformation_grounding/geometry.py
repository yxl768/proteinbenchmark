from __future__ import annotations

import math
import re
from collections import defaultdict

import gemmi
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

CANONICAL = dict(zip(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCQEGHILKMFPSTWYV"))


class Reject(ValueError):
    pass


def column(doc, key, size=None, default="?"):
    value = doc.get(key)
    if value is None:
        return [default] * (size or 0)
    return value if isinstance(value, list) else [value]


def resolve_auth_chain(path, doc, reference):
    auth_chains = set(column(doc, "_atom_site.auth_asym_id"))
    if reference["kind"] == "auth":
        chain = reference["chain"]
        if chain not in auth_chains:
            raise Reject("author_chain_not_found")
        return chain
    # ProMiSE explicitly uses Gemmi AddNumber when expanding assemblies.
    assembly = gemmi.read_structure(str(path))
    assembly.transform_to_assembly(str(reference["assembly"]), gemmi.HowToNameCopiedChain.AddNumber)
    target = reference["chain"]
    matches = [chain for chain in assembly[0] if chain.name == target]
    if len(matches) != 1:
        raise Reject("assembly_chain_not_unique_or_not_found")
    candidates = [name for name in auth_chains if re.fullmatch(re.escape(name) + r"\d+", target)]
    if len(candidates) != 1:
        raise Reject("assembly_to_author_chain_ambiguous")
    return candidates[0]


def read_chain(path, reference):
    doc = MMCIF2Dict(str(path))
    auth = resolve_auth_chain(path, doc, reference)
    size = len(column(doc, "_atom_site.id"))
    atom_auth = column(doc, "_atom_site.auth_asym_id", size)
    atom_labels = column(doc, "_atom_site.label_asym_id", size)
    atom_entity = column(doc, "_atom_site.label_entity_id", size)
    label_pos = column(doc, "_atom_site.label_seq_id", size)
    entities = {atom_entity[i] for i in range(size) if atom_auth[i] == auth and label_pos[i].isdigit()}
    labels = {atom_labels[i] for i in range(size) if atom_auth[i] == auth and label_pos[i].isdigit()}
    if len(entities) != 1 or len(labels) != 1:
        raise Reject("polymer_entity_or_label_chain_not_unique")
    entity, label = next(iter(entities)), next(iter(labels))
    residues = defaultdict(set)
    for ent, num, mon in zip(column(doc, "_entity_poly_seq.entity_id"),
                             column(doc, "_entity_poly_seq.num"), column(doc, "_entity_poly_seq.mon_id")):
        if ent == entity:
            residues[int(num)].add(mon)
    if not residues or sorted(residues) != list(range(1, max(residues) + 1)):
        raise Reject("incomplete_polymer_sequence_metadata")
    if any(len(value) != 1 for value in residues.values()):
        raise Reject("microheterogeneous_sequence")
    chemical_sequence = [next(iter(residues[i])) for i in range(1, len(residues) + 1)]
    if any(mon not in CANONICAL for mon in chemical_sequence):
        raise Reject("noncanonical_or_modified_polymer")
    sequence = "".join(CANONICAL[mon] for mon in chemical_sequence)
    # Do not normalize modifications to the same one-letter alphabet.
    for field in ("_pdbx_struct_mod_residue.auth_asym_id",):
        if auth in column(doc, field):
            raise Reject("annotated_polymer_modification")
    # Conservatively reject covalent adducts/crosslinks; compare disulfide topology.
    topology = []
    conn_type = column(doc, "_struct_conn.conn_type_id")
    for i, kind in enumerate(conn_type):
        first = column(doc, "_struct_conn.ptnr1_label_asym_id", len(conn_type))[i]
        second = column(doc, "_struct_conn.ptnr2_label_asym_id", len(conn_type))[i]
        if label not in (first, second):
            continue
        if kind.lower().startswith("covale"):
            raise Reject("covalent_adduct_or_crosslink")
        if kind.lower() == "disulf":
            p1 = column(doc, "_struct_conn.ptnr1_label_seq_id", len(conn_type))[i]
            p2 = column(doc, "_struct_conn.ptnr2_label_seq_id", len(conn_type))[i]
            if first != label or second != label:
                raise Reject("interchain_disulfide")
            topology.append(tuple(sorted((int(p1), int(p2)))))
    coords, mapping, alt_positions = {}, {}, set()
    atoms = column(doc, "_atom_site.label_atom_id", size)
    models = column(doc, "_atom_site.pdbx_PDB_model_num", size, "1")
    alts = column(doc, "_atom_site.label_alt_id", size, ".")
    occs = column(doc, "_atom_site.occupancy", size, "1")
    mons = column(doc, "_atom_site.label_comp_id", size)
    auth_nums = column(doc, "_atom_site.auth_seq_id", size)
    ins = column(doc, "_atom_site.pdbx_PDB_ins_code", size, "?")
    xyz = [column(doc, "_atom_site.Cartn_" + axis, size) for axis in "xyz"]
    bvalues = column(doc, "_atom_site.B_iso_or_equiv", size, "0")
    for i in range(size):
        if atom_auth[i] != auth or atoms[i] != "CA" or models[i] != "1" or not label_pos[i].isdigit():
            continue
        position = int(label_pos[i])
        if alts[i] not in (".", "?"):
            alt_positions.add(position)
        if float(occs[i]) <= 0:
            continue
        if mons[i] != chemical_sequence[position - 1]:
            raise Reject("coordinate_residue_disagrees_with_sequence")
        if position in coords:
            alt_positions.add(position)
            continue
        coords[position] = np.array([float(axis[i]) for axis in xyz], dtype=float)
        if not np.all(np.isfinite(coords[position])):
            raise Reject("nonfinite_coordinates")
        mapping[position] = {"label_seq_id": position, "auth_chain": auth,
                             "label_chain": label, "auth_seq_id": auth_nums[i],
                             "insertion_code": ins[i], "residue_name": mons[i],
                             "b_iso": float(bvalues[i]), "occupancy": float(occs[i])}
    # Remove every CA with altloc ambiguity from the common input and query pool.
    for position in alt_positions:
        coords.pop(position, None)
        mapping.pop(position, None)
    # Second parser: Gemmi parses the raw file independently of MMCIF2Dict.
    independent = {}
    structure = gemmi.read_structure(str(path))
    chain = structure[0].find_chain(auth)
    if chain is None:
        raise Reject("independent_parser_chain_not_found")
    lookup = {(entry["auth_seq_id"], "" if entry["insertion_code"] in (".", "?")
               else entry["insertion_code"]): position for position, entry in mapping.items()}
    for residue in chain:
        key = (str(residue.seqid.num), residue.seqid.icode.strip())
        if key not in lookup:
            continue
        ca = residue.find_atom("CA", "*")
        if ca:
            independent[lookup[key]] = (ca.pos.x, ca.pos.y, ca.pos.z)
    if set(independent) != set(coords):
        raise Reject("independent_parser_mapping_disagreement")
    if any(np.max(np.abs(coords[p] - np.array(independent[p]))) > 1e-6 for p in coords):
        raise Reject("independent_parser_coordinate_disagreement")
    metadata = {"auth_chain": auth, "label_chain": label, "entity_id": entity,
                "reference": reference, "altloc_ca_positions_excluded": sorted(alt_positions),
                "experimental_method": column(doc, "_exptl.method"),
                "resolution_angstrom": column(doc, "_refine.ls_d_res_high"),
                "release_date": column(doc, "_pdbx_audit_revision_history.revision_date"),
                "n_models": len(set(models)), "disulfide_topology": sorted(set(topology))}
    return {"sequence": sequence, "chemical_sequence": chemical_sequence,
            "coords": coords, "independent": independent, "mapping": mapping, "metadata": metadata}


def distance_numpy(coords, first, second):
    return float(np.linalg.norm(coords[first] - coords[second]))


def distance_independent(coords, first, second):
    a, b = coords[first], coords[second]
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def change_label(a, b):
    return {(True, True): "retained", (False, False): "absent",
            (False, True): "gained", (True, False): "lost"}[(a, b)]


def sample_questions(first, second, config, rng):
    common = sorted(set(first["coords"]) & set(second["coords"]))
    pools = {name: [] for name in ("gained", "lost", "retained", "absent")}
    matrix_a = np.stack([first["coords"][position] for position in common])
    matrix_b = np.stack([second["coords"][position] for position in common])
    # Row-wise avoids an O(N*N*3) tensor on long proteins.
    for offset, i in enumerate(common):
        da = np.linalg.norm(matrix_a[offset + 1:] - matrix_a[offset], axis=1)
        db = np.linalg.norm(matrix_b[offset + 1:] - matrix_b[offset], axis=1)
        for next_offset, (a, b) in enumerate(zip(da, db), offset + 1):
            j = common[next_offset]
            if j - i < config["minimum_sequence_separation"]:
                continue
            low, high = config["clear_contact_max_angstrom"], config["clear_noncontact_min_angstrom"]
            if not ((a <= low or a >= high) and (b <= low or b >= high)):
                continue
            category = change_label(a < config["contact_cutoff_angstrom"], b < config["contact_cutoff_angstrom"])
            if category in ("retained", "absent") and abs(b - a) > config["stable_delta_max_angstrom"]:
                continue
            if category == "absent" and max(a, b) > config["hard_negative_max_angstrom"]:
                continue
            pools[category].append((i, j, float(a), float(b)))
    if not (pools["gained"] or pools["lost"]):
        raise Reject("no_clear_contact_change")
    if not pools["retained"] or not pools["absent"]:
        raise Reject("missing_stable_control_category")
    selected = []
    for category, pool in pools.items():
        if pool:
            indices = rng.choice(len(pool), size=min(len(pool), config["questions_per_category"]), replace=False)
            for index in indices:
                i, j, a, b = pool[int(index)]
                verify_a = distance_independent(first["independent"], i, j)
                verify_b = distance_independent(second["independent"], i, j)
                if max(abs(a - verify_a), abs(b - verify_b)) > 1e-6:
                    raise Reject("independent_distance_disagreement")
                selected.append({"residues": [i, j], "distance_A_angstrom": a,
                                 "distance_B_angstrom": b, "change": category,
                                 "independent_error_max_angstrom": max(abs(a - verify_a), abs(b - verify_b))})
    return common, selected, {category: len(pool) for category, pool in pools.items()}
