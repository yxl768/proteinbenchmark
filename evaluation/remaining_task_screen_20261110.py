"""Enumerate natural stable site distances and composition-matched heterodimers."""
import hashlib
import math
from collections import Counter, defaultdict

import gemmi
import numpy as np
from scipy.spatial.distance import cdist

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.cpu_paper_progress_20261031 import block_members
from evaluation.heldout_gates_20261110 import points
from evaluation.interface_development_20261109 import MANIFEST, RELEASE, CORE

EXP=ROOT/"experiments/remaining_tasks_20261110"
OUT=ROOT/"review/remaining_tasks_20261110"


def digest(x):return hashlib.sha256(x.encode()).hexdigest()


def stable_gates():
    ms=read_jsonl(MANIFEST);blocks=block_members(ms)
    index=read_jsonl(CORE/"admission_index.jsonl")
    held={r["pair_id"] for r in index if r["pool"]=="main_heldout"}
    dev={r["pair_id"] for r in index if r["pool"]=="main_development"}
    excluded={blocks[r["pair_id"]] for r in ms if r["pair_id"] in dev}
    prior=load(ROOT/"experiments/original_tasks_20261110/gate_protocol.json")
    rows=[];eligible=defaultdict(list)
    for family in prior["families"]:
        original,=[r for r in ms if [r["raw_states"][s]["pdb_id"] for s in ("A","B")]==family["pdb"] and r["pair_id"] in held]
        for m in ms:
            if m["pair_id"] not in held or m["sequence"]!=original["sequence"]:continue
            pid=m["pair_id"]
            for definition in family["defs"]:
                row=dict(family=family["name"],definition=definition[0],pair_id=pid,group=blocks[pid],source=m["raw_states"])
                rows.append(row)
                try:
                    geo.require(blocks[pid] not in excluded,"development_overlap")
                    geo.require(len({s["pdb_id"] for s in m["raw_states"].values()})==2,"same_deposit")
                    a,b=[points(m,family,definition,s) for s in ("A","B")]
                    geo.require(a[0]==b[0],"mapping_differs")
                    delta=b[2]-a[2]
                    row.update(status="measured",delta_A=delta,distances={"A":a[2],"B":b[2]},stable=abs(delta)<=.5)
                    if abs(delta)>.25:continue
                    q=dict(question_id="S"+digest(pid+"|"+definition[0])[:14],task="gate",pair_id=pid,group=blocks[pid],
                           positions=a[0],atoms={"A":a[1],"B":b[1]},distances=row["distances"],change="stable",sequence=m["sequence"])
                    eligible[family["name"],definition[0]].append((digest(pid),q,row))
                except ValueError as e:row.update(status="excluded",reason=str(e))
    selected=[]
    for vals in eligible.values():
        _,q,row=min(vals,key=lambda x:x[0]);selected.append(q);row["selected"]=True
    write_jsonl(OUT/"stable_gate/candidates.jsonl",rows)
    write_jsonl(OUT/"stable_gate/questions_private.jsonl",selected)
    summary=dict(screened_definitions=len(rows),natural_stable_questions=len(selected),groups=len({q["group"] for q in selected}),
                 all_measured_stable=sum(r.get("stable",False) for r in rows),reasons=dict(Counter(r.get("reason",r["status"]) for r in rows)))
    dump(OUT/"stable_gate/summary.json",summary);print("STABLE_GATE",summary,flush=True)


def hetero_state(source):
    p=RELEASE/source["path"];assert sha256(p)==source["sha256"]
    st=gemmi.read_structure(str(p));geo.require(len(st)==1,"multiple_models")
    seqs={lab:list(e.full_sequence) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer for lab in e.subchains}
    candidates=[]
    for assembly in st.assemblies:
        copies=[(label,op) for g in assembly.generators for label in g.subchains if label in seqs for op in g.operators]
        if len(copies)!=2 or source["label_chain"] not in {c for c,_ in copies}:continue
        if seqs[copies[0][0]]==seqs[copies[1][0]]:continue
        if not all(set(seqs[c])<=set(geo.SIDE) and len(seqs[c])>=20 for c,_ in copies):continue
        candidates.append((assembly.name,copies))
    geo.require(len(candidates)==1,"no_unique_heterodimer_"+str(len(candidates)))
    name,copies=candidates[0];chains=[]
    for label,op in copies:
        sequence="".join(gemmi.find_tabulated_residue(x).one_letter_code for x in seqs[label])
        residues=defaultdict(list)
        for ch in st[0]:
            for r in ch:
                if r.subchain==label and r.label_seq is not None:residues[r.label_seq].append(r)
        ca={};backbone={}
        for pos,rs in residues.items():
            if len(rs)!=1:continue
            r=rs[0]
            if not 1<=pos<=len(sequence) or r.name!=seqs[label][pos-1]:continue
            atoms={}
            for n in ("N","CA","C","O"):
                entries=[a for a in r if a.name==n]
                if len(entries)==1 and entries[0].altloc=="\0" and abs(entries[0].occ-1)<1e-6:
                    v=op.transform.apply(entries[0].pos);atoms[n]=[v.x,v.y,v.z]
            if "CA" in atoms:ca[pos]=atoms["CA"]
            if len(atoms)==4:backbone[pos]=atoms
        chains.append(dict(label_chain=label,operation_id=op.name,sequence=sequence,sequence_sha256=digest(sequence),ca=ca,backbone=backbone))
    chains.sort(key=lambda c:c["sequence_sha256"])
    return dict(assembly_id=name,chains=chains)


def heterodimers():
    ms=read_jsonl(MANIFEST);blocks=block_members(ms)
    index=read_jsonl(CORE/"admission_index.jsonl")
    pool={r["pair_id"]:r["pool"] for r in index};rows=[];cases=[];cache={}
    for m in ms:
        pid=m["pair_id"]
        if pid not in pool or pool[pid] not in ("main_development","main_heldout"):continue
        row=dict(pair_id=pid,pool=pool[pid],group=blocks[pid],source=m["raw_states"]);rows.append(row)
        try:
            geo.require(len({s["pdb_id"] for s in m["raw_states"].values()})==2,"same_deposit")
            states={}
            for side,s in m["raw_states"].items():
                key=(s["sha256"],s["label_chain"])
                if key not in cache:
                    try:cache[key]=hetero_state(s)
                    except ValueError as e:cache[key]=str(e)
                geo.require(isinstance(cache[key],dict),str(cache[key]))
                states[side]=cache[key]
            a,b=[states[s]["chains"] for s in ("A","B")]
            geo.require([c["sequence"] for c in a]==[c["sequence"] for c in b],"partner_composition_or_sequence_differs")
            common=[sorted(set(a[k]["ca"])&set(b[k]["ca"])) for k in (0,1)]
            geo.require(all(len(c)>=max(20,.8*len(a[k]["sequence"])) for k,c in enumerate(common)),"insufficient_common_CA")
            dist={s:cdist(*[np.array([c["ca"][i] for i in positions]) for c,positions in zip(st["chains"],common)]) for s,st in states.items()}
            da,db=dist["A"],dist["B"];qs=[]
            for label,mask in (("gained",(da>=9)&(db<=7)),("lost",(da<=7)&(db>=9)),
                               ("retained",(da<=7)&(db<=7)),("absent",(da>=9)&(db>=9)&(np.minimum(da,db)<=15))):
                ijs=np.argwhere(mask)
                if not len(ijs):continue
                # Two predetermined hash-ranked questions per transition, before any model run.
                for i,j in sorted(ijs,key=lambda v:digest(f"{pid}|{common[0][v[0]]}|{common[1][v[1]]}"))[:2]:
                    pos=[common[0][i],common[1][j]];atom={};ds={}
                    for s,st in states.items():
                        cif=geo.read_cif(RELEASE/m["raw_states"][s]["path"])
                        xyz=[geo.transformed(cif,c,geo.atom(cif,c["label_chain"],p,"CA")["xyz"],st["assembly_id"]) for c,p in zip(st["chains"],pos)]
                        d=math.dist(*xyz);assert abs(d-dist[s][i,j])<1e-8
                        shift=np.mean(xyz,axis=0)
                        atom[s]={chain:{str(p):np.round(np.asarray(x)-shift,4).tolist()} for chain,p,x in zip(("X","Y"),pos,xyz)}
                        ds[s]=d
                    qs.append(dict(question_id="H"+digest(pid+"|"+str(pos))[:14],task="heterointerface",pair_id=pid,
                                   group=blocks[pid],positions=pos,atoms=atom,distances=ds,change=label,
                                   sequences={k:c["sequence"] for k,c in zip(("X","Y"),a)}))
            geo.require(bool(qs),"no_eligible_queries")
            row.update(status="eligible",questions=len(qs),composition=[c["sequence_sha256"] for c in a])
            cases.append(dict(**row,states=states,queries=qs))
            print("HETERO",pid,pool[pid],len(qs),flush=True)
        except ValueError as e:row.update(status="excluded",reason=str(e))
    # Join original blocks and any shared partner sequence before selecting independent cases.
    parent={c["pair_id"]:c["pair_id"] for c in cases}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    seen={}
    for c in cases:
        for key in ["block:"+c["group"],*["sequence:"+s for s in c["composition"]]]:
            if key in seen:parent[find(c["pair_id"])]=find(seen[key])
            seen[key]=c["pair_id"]
    connected=defaultdict(list)
    for c in cases:connected[find(c["pair_id"])].append(c)
    selected=[];questions=[]
    for members in connected.values():
        gid="hetero_"+digest("|".join(sorted(c["pair_id"] for c in members)))[:16]
        split="main_development" if any(c["pool"]=="main_development" for c in members) else "main_heldout"
        available=[c for c in members if c["pool"]==split]
        chosen=min(available,key=lambda c:digest(c["pair_id"]))
        chosen["group"]=gid;chosen["selected"]=True
        for q in chosen["queries"]:q["group"]=gid;q["pool"]=split
        selected.append(chosen);questions.extend(chosen["queries"])
        for c in members:
            if c["pool"]!=split:c["excluded_from_heldout"]="partner_or_original_group_overlap_with_development"
    write_jsonl(OUT/"heterointerface/candidates.jsonl",rows)
    write_jsonl(OUT/"heterointerface/eligible_cases.jsonl",cases)
    write_jsonl(OUT/"heterointerface/selected_cases.jsonl",selected)
    write_jsonl(OUT/"heterointerface/questions_private.jsonl",questions)
    summary=dict(screened=len(rows),eligible_pairs=len(cases),selected_pairs=len(selected),
                 groups_by_pool=dict(Counter(c["pool"] for c in selected)),questions_by_pool=dict(Counter(q["pool"] for q in questions)),
                 labels=dict(Counter(q["change"] for q in questions)),reasons=dict(Counter(r.get("reason",r["status"]) for r in rows)))
    dump(OUT/"heterointerface/summary.json",summary);print("HETERO_SUMMARY",summary,flush=True)


if __name__=="__main__":
    spec=dict(scope="Additional natural stable gate samples and composition-matched heterodimers, distinct from previous frozen runs.",
      stable_gates="Enumerate exact full sequences of all five previously named site families within the frozen heldout pool. Retain every measurement/rejection. Select one hash-ranked natural pair per family and named definition with |delta|<=0.25 A; same deposit and development overlap excluded. Shared families remain one group.",
      heterodimers="Enumerate frozen development and heldout contact pairs. Require a unique two-protein biological assembly with distinct complete chemical sequences and identical partner composition between conformations. At least 80% common CA coverage on each partner. Independent scalar/CIF replay. Hash-rank up to two questions per transition with 1 A margins; do not symmetrize unlike-chain positions. Join shared partner sequences and original groups; exclude heldout components touching development.",
      no_new_model_outputs=True,original_results_unchanged=True)
    path=EXP/"discovery_protocol.json"
    if path.exists():assert load(path)==spec
    else:dump(path,spec)
    stable_gates();heterodimers()
