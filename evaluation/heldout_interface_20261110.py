"""Freeze explicit multichain queries on independent, previously held-out complexes."""
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from conformation_grounding.cpu_paper_progress_20261031 import block_members
from conformation_grounding.io import ROOT, dump, read_jsonl, sha256, write_jsonl, load
from evaluation.interface_development_20261109 import (
    CASES, CORE, MANIFEST, TASKS, Ineligible, assembly_state, measure,
)

OUT = ROOT / "review/original_tasks_20261110/interface"
PLAN = ROOT / "experiments/original_tasks_20261110/interface_protocol.json"


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    idx = CORE / "admission_index.jsonl"
    assert sha256(idx) == load(CORE / "experiment.lock.json")["files"][idx.name]
    manifest = read_jsonl(MANIFEST)
    indexed = read_jsonl(idx)
    held = {r["pair_id"] for r in indexed if r["pool"] == "main_heldout"}
    dev = {r["pair_id"] for r in indexed if r["pool"] == "main_development"}
    old_questions = [r for r in read_jsonl(CASES) if r["task"] == "interface"]
    old_ids = {r["pair_id"] for r in old_questions}
    old_structures = [r for r in read_jsonl(TASKS / "pairs.jsonl") if r["pair_id"] in old_ids]
    blocked_pdb = {s["pdb_id"] for r in old_structures for s in r["states"].values()}
    blocked_seq = set()
    import gemmi
    for r in old_structures:
        for s in r["states"].values():
            for c in s["chains"]:
                blocked_seq.add("".join(gemmi.find_tabulated_residue(v).one_letter_code for v in c["chemical_sequence"]))
    groups = block_members(manifest)
    old_hom = {r["homology_component_id"] for r in old_questions}
    old_dep = {r["dependency_group_id"] for r in old_questions}
    blocked_groups = {groups[r["pair_id"]] for r in manifest if r["pair_id"] in dev or
                      r["homology_component_id"] in old_hom or r["dependency_group_id"] in old_dep}
    for r in manifest:
        if r["pair_id"] in dev:
            blocked_seq.add(r["sequence"])
            blocked_pdb.update(s["pdb_id"] for s in r["raw_states"].values())
    candidates = []
    eligible = defaultdict(list)
    assert len(held) == 223
    for m in manifest:
        pid = m["pair_id"]
        if pid not in held:
            continue
        group = groups[pid]
        ids = {s["pdb_id"] for s in m["raw_states"].values()}
        row = dict(pair_id=pid, group=group, pdb=sorted(ids), selected=False)
        candidates.append(row)
        try:
            if len(ids) != 2 or group in blocked_groups or ids & blocked_pdb or m["sequence"] in blocked_seq:
                raise Ineligible("previous_exposure_or_same_deposit")
            states = {s: assembly_state(source, m["sequence"]) for s, source in m["raw_states"].items()}
            common = sorted(set.intersection(*(set(c["ca"]) for st in states.values() for c in st["chains"])))
            if len(common) < max(20, .8 * len(m["sequence"])):
                raise Ineligible("insufficient_common_CA")
            row.update(status="eligible", common=len(common))
            eligible[group].append((m, row, states, common))
        except Ineligible as e:
            row.update(status="excluded", reason=str(e))
    cases, questions = [], []
    for group, members in sorted(eligible.items()):
        m, row, states, common = min(members, key=lambda x: digest(x[0]["pair_id"]))
        pid = row["pair_id"]
        row["selected"] = True
        checked = measure(states, m["raw_states"], common)
        arrays = {side: [np.array([c["ca"][i] for i in common]) for c in st["chains"]] for side, st in states.items()}
        distances = {}
        for side, (x, y) in arrays.items():
            cross = cdist(x, y)
            distances[side] = np.minimum(cross, cross.T)
        a, b = distances["A"], distances["B"]
        case = dict(pair_id=pid, group=group, source=m["raw_states"], sequence=m["sequence"],
                    assemblies={s:dict(id=v["assembly_id"], copies=[{k:w for k,w in c.items() if k!="ca"} for c in v["chains"]])
                                for s,v in states.items()}, map_counts=checked["contact_map"], queries=[])
        for label, mask in [("gained",(a>=9)&(b<=7)),("lost",(a<=7)&(b>=9)),
                            ("retained",(a<=7)&(b<=7)),("absent",(a>=9)&(b>=9)&(np.minimum(a,b)<=15))]:
            ij = np.argwhere(np.triu(mask))
            if len(ij) == 0:
                continue
            i,j = min(ij, key=lambda p: digest(f"{pid}|{common[p[0]]}|{common[p[1]]}"))
            positions = [common[i],common[j]]
            measured = {}
            coordinates = {}
            for side, (x,y) in arrays.items():
                one, two = (float(np.linalg.norm(x[i]-y[j])), float(np.linalg.norm(x[j]-y[i])))
                measured[side] = min(one,two)
                assert abs(measured[side] - distances[side][i,j]) < 1e-8
                # One common translation for the assembly, preserving its relative pose.
                shift = (x[i]+y[j]+x[j]+y[i])/4
                coordinates[side] = {chain:{str(common[k]):np.round(pts[k]-shift,4).tolist() for k in (i,j)}
                                     for chain,pts in zip(("X","Y"),(x,y))}
            assert (tuple(positions) in {tuple(v) for v in checked.get("gained",[])}) == (label=="gained")
            assert (tuple(positions) in {tuple(v) for v in checked.get("lost",[])}) == (label=="lost")
            qid = "I"+digest(f"{pid}|{positions}")[:14]
            case["queries"].append(qid)
            questions.append(dict(question_id=qid, pair_id=pid, group=group, task="interface", positions=positions,
                                  sequence=m["sequence"], atoms=coordinates, distances=measured, change=label))
        cases.append(case)
    write_jsonl(OUT/"candidates.jsonl",candidates)
    write_jsonl(OUT/"cases.jsonl",cases)
    write_jsonl(OUT/"questions_private.jsonl",questions)
    dump(OUT/"summary.json",dict(screened=len(candidates),eligible=sum(map(len,eligible.values())),groups=len(cases),
         questions=len(questions),transitions=dict(Counter(q["change"] for q in questions)),plan_sha256=sha256(PLAN),
         questions_sha256=sha256(OUT/"questions_private.jsonl"),manifest_sha256=sha256(MANIFEST)))
    print(load(OUT/"summary.json"))


if __name__ == "__main__":
    main()
