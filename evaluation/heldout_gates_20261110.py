"""Recompute independently annotated site distances from both deposited conformers."""
import math
from collections import Counter

import gemmi
import numpy as np

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, read_jsonl, write_jsonl, load, dump, sha256
from evaluation.heldout_interface_20261110 import digest, block_members, MANIFEST, CORE, CASES, TASKS

PLAN = ROOT / "experiments/original_tasks_20261110/gate_protocol.json"
OUT = ROOT / "review/original_tasks_20261110/gate"


def points(m, f, definition, side):
    _, left, right = definition
    s = m["raw_states"][side]
    path = MANIFEST.parent.parent / s["path"]
    assert sha256(path) == s["sha256"]
    st = gemmi.read_structure(str(path))
    geo.require(len(st)==1,"multiple_models")
    label = s["label_chain"]
    seq = next(e.full_sequence for e in st.entities if label in e.subchains)
    assert "".join(gemmi.find_tabulated_residue(v).one_letter_code for v in seq)==m["sequence"]
    other = geo.read_cif(path)
    lookup = {i:[] for i in set(left+right)}
    for chain in st[0]:
        for res in chain:
            if res.subchain != label or res.label_seq is None or res.seqid.num not in lookup or res.seqid.icode.strip():
                continue
            lookup[res.seqid.num].append(res)
    mapped, ca = {}, {}
    for i, residues in lookup.items():
        geo.require(len(residues)==1,"unresolved_or_duplicate_author_position_"+str(i))
        r = residues[0]
        candidates = [a for a in r if a.name=="CA"]
        geo.require(len(candidates)==1 and candidates[0].altloc=="\0" and abs(candidates[0].occ-1)<1e-6,
                    "missing_alt_or_partial_CA_"+str(i))
        geo.require(r.name==seq[r.label_seq-1] and r.name==f["anchors"].get(str(i),r.name),"residue_identity")
        b = geo.atom(other,label,r.label_seq,"CA")
        assert b["auth_seq_id"]==str(i) and math.dist(b["xyz"],list(candidates[0].pos))<1e-8
        mapped[i]=r.label_seq
        ca[i]=np.array(list(candidates[0].pos))
    x,y = [np.mean([ca[i] for i in group],axis=0) for group in (left,right)]
    dist = float(np.linalg.norm(x-y))
    scalar = [[sum(geo.atom(other,label,mapped[i],"CA")["xyz"][k] for i in group)/len(group)
               for k in range(3)] for group in (left,right)]
    assert abs(math.dist(*scalar)-dist)<1e-8
    centered = {str(mapped[i]):np.round(v-(x+y)/2,4).tolist() for i,v in ca.items()}
    return [[mapped[i] for i in g] for g in (left,right)], centered,dist


def main():
    ms=read_jsonl(MANIFEST)
    index=read_jsonl(CORE/"admission_index.jsonl")
    held = {r["pair_id"] for r in index if r["pool"]=="main_heldout"}
    dev = {r["pair_id"] for r in index if r["pool"]=="main_development"}
    aux = [r for r in read_jsonl(CASES) if r["task"]!="interface"]
    known_hom={r["homology_component_id"] for r in aux}
    known_dep={r["dependency_group_id"] for r in aux}
    groups=block_members(ms)
    excluded={groups[m["pair_id"]] for m in ms if m["pair_id"] in dev or m["homology_component_id"] in known_hom or m["dependency_group_id"] in known_dep}
    known_pdb={s["pdb_id"] for m in ms if m["pair_id"] in dev for s in m["raw_states"].values()}
    ids={q["pair_id"] for q in aux}
    known_pdb.update(s["pdb_id"] for m in read_jsonl(TASKS/"pairs.jsonl") if m["pair_id"] in ids for s in m["states"].values())
    prior_seq={m["sequence"] for m in ms if m["pair_id"] in dev or groups[m["pair_id"]] in excluded}
    cases, questions = [], []
    for f in load(PLAN)["families"]:
        m, = [r for r in ms if r["pair_id"] in held and [r["raw_states"][s]["pdb_id"] for s in ("A","B")]==f["pdb"]]
        pid=m["pair_id"]
        for definition in f["defs"]:
            row=dict(family=f["name"],definition=definition[0],pair_id=pid,pdb=f["pdb"],source=m["raw_states"],group=groups[pid])
            cases.append(row)
            try:
                geo.require(groups[pid] not in excluded and not (set(f["pdb"]) & known_pdb) and m["sequence"] not in prior_seq,"development_or_prior_gate_overlap")
                a,b = [points(m,f,definition,s) for s in ("A","B")]
                geo.require(a[0]==b[0],"different_sequence_mapping")
                d=b[2]-a[2]
                label="increased" if d>.5 else "decreased" if d<-.5 else "stable"
                qid="G"+digest(pid+"|"+definition[0])[:14]
                questions.append(dict(question_id=qid,task="gate",pair_id=pid,group=groups[pid],positions=a[0],
                   sequence=m["sequence"],atoms={"A":a[1],"B":b[1]},distances={"A":a[2],"B":b[2]},change=label))
                row.update(status="admitted",question_id=qid,distances_Angstrom={"A":a[2],"B":b[2]},delta=d)
            except ValueError as e:
                row.update(status="excluded",reason=str(e))
    write_jsonl(OUT/"candidates.jsonl",cases)
    write_jsonl(OUT/"questions_private.jsonl",questions)
    dump(OUT/"summary.json",dict(candidates=len(cases),questions=len(questions),groups=len({q["group"] for q in questions}),
         labels=dict(Counter(q["change"] for q in questions)),exclusions=dict(Counter(r["reason"] for r in cases if "reason" in r)),
         protocol_sha256=sha256(PLAN),questions_sha256=sha256(OUT/"questions_private.jsonl")))
    print(load(OUT/"summary.json"))


if __name__=="__main__":
    main()
