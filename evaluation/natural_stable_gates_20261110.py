"""Retrieve exact-sequence experimental structures, then test fixed named gate definitions."""
import json
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
from urllib.parse import urlencode

import gemmi
import numpy as np

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,fetch
from evaluation.heldout_gates_20261110 import points
from evaluation.remaining_task_screen_20261110 import digest,OUT,EXP
from evaluation.interface_development_20261109 import MANIFEST,RELEASE

RAW=ROOT/"resources/remaining_tasks_20261110"


def lookup(family,m):
    payload=dict(query=dict(type="terminal",service="sequence",parameters=dict(evalue_cutoff=.1,
        identity_cutoff=1.,sequence_type="protein",value=m["sequence"])),return_type="polymer_entity",request_options=dict(return_all_hits=True))
    p=RAW/(digest(family["name"])[:12]+"_search.json")
    fetch("https://search.rcsb.org/rcsbsearch/v2/query?"+urlencode({"json":json.dumps(payload)}),p)
    result=load(p) if p.stat().st_size else {}
    ids=sorted({r["identifier"] for r in result.get("result_set",[])},key=digest)[:24]
    return dict(family=family["name"],sequence=m["sequence"],entity_ids=ids,search_sha256=sha256(p))


def ca_table(path,label):
    data=geo.read_cif(path);st=gemmi.read_structure(str(path));ca={}
    for ch in st[0]:
        for r in ch:
            if r.subchain!=label or r.label_seq is None:continue
            try:ca[r.label_seq]=np.array(geo.atom(data,label,r.label_seq,"CA")["xyz"])
            except ValueError:continue
    return data,ca


def main():
    spec=dict(selection="RCSB exact-identity sequence search for five previously fixed named gate families; first 24 polymer entities by SHA-256 identifier ordering, frozen before geometry. Exact complete chemical sequence checked again locally. First label-asym chain of each matching entity; distinct deposited structures only.",
       naturality="Single-model experimental structures. At least 80% common CA coverage, properly aligned global CA RMSD >=0.25 A; no manufactured duplicates or rigid-only controls. Compare to the frozen A reference of each family. Require |gate delta|<=0.25 A, inside the original stable threshold 0.5 A. One hash-selected example per family/definition; shared family counted once.",
       interpretation="Additional natural stable cases in already-observed holdout families, not new independent families or a replacement of the previous frozen 7 questions.")
    p=EXP/"natural_stable_protocol.json"
    if p.exists():assert load(p)==spec
    else:dump(p,spec)
    families=load(ROOT/"experiments/original_tasks_20261110/gate_protocol.json")["families"]
    ms=read_jsonl(MANIFEST);refs={}
    for f in families:
        refs[f["name"]]=next(m for m in ms if [m["raw_states"][s]["pdb_id"] for s in ("A","B")]==f["pdb"])
    snapshot=EXP/"natural_stable_source_snapshot.json"
    if snapshot.exists():sources=load(snapshot)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:sources=list(pool.map(lambda f:lookup(f,refs[f["name"]]),families))
        dump(snapshot,sources)
    ids=sorted({x.split('_')[0] for s in sources for x in s["entity_ids"]})
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda pdb:fetch("https://files.rcsb.org/download/"+pdb+".cif",RAW/(pdb+".cif")),ids))
    rows=[];good=defaultdict(list)
    for source,f in zip(sources,families):
        assert source["family"]==f["name"];m=refs[f["name"]]
        refpath=RELEASE/m["raw_states"]["A"]["path"]
        _,refca=ca_table(refpath,m["raw_states"]["A"]["label_chain"])
        for entity_id in source["entity_ids"]:
            pdb,eid=entity_id.split('_');path=RAW/(pdb+".cif")
            row=dict(family=f["name"],entity=entity_id,reference=m["raw_states"]["A"]["pdb_id"],source_path=path.relative_to(ROOT).as_posix(),sha256=sha256(path))
            rows.append(row)
            try:
                geo.require(pdb not in f["pdb"],"already_measured_deposit")
                st=gemmi.read_structure(str(path));geo.require(len(st)==1,"multiple_models")
                entity,=[e for e in st.entities if e.name==eid and e.entity_type==gemmi.EntityType.Polymer]
                seq="".join(gemmi.find_tabulated_residue(v).one_letter_code for v in entity.full_sequence)
                geo.require(seq==m["sequence"] and set(entity.full_sequence)<=set(geo.SIDE),"complete_chemical_sequence_differs")
                label=sorted(entity.subchains)[0];_,ca=ca_table(path,label)
                common=sorted(refca.keys()&ca.keys());geo.require(len(common)>=.8*len(seq),"low_common_CA_coverage")
                x=np.array([refca[i] for i in common]);y=np.array([ca[i] for i in common]);x-=x.mean(0);y-=y.mean(0)
                u,_,vh=np.linalg.svd(y.T@x);rot=u@vh
                if np.linalg.det(rot)<0:u[:,-1]*=-1;rot=u@vh
                rmsd=float(np.sqrt(np.mean(np.sum((y@rot-x)**2,axis=1))))
                geo.require(rmsd>=.25,"global_change_below_0.25_A")
                row.update(status="measured",label_chain=label,global_CA_rmsd=rmsd,measurements=[])
                for definition in f["defs"]:
                    try:
                        pos,a,da=points(m,f,definition,"A")
                        geo.require(all(i in ca for g in pos for i in g),"named_gate_CA_unresolved")
                        centers=[np.mean([ca[i] for i in g],axis=0) for g in pos];db=float(np.linalg.norm(centers[0]-centers[1]))
                        shift=np.mean(centers,axis=0);b={str(i):np.round(ca[i]-shift,4).tolist() for g in pos for i in g}
                        delta=db-da;row["measurements"].append(dict(definition=definition[0],delta=delta))
                        if abs(delta)>.25:continue
                        ident=f["name"]+"|"+entity_id+"|"+definition[0]
                        q=dict(question_id="NS"+digest(ident)[:14],task="gate",pair_id="natural_stable/"+entity_id,
                            group="existing_gate_family/"+f["name"],positions=pos,sequence=seq,atoms={"A":a,"B":b},
                            distances={"A":da,"B":db},change="stable",definition=definition[0],global_CA_rmsd=rmsd,
                            source_A=m["raw_states"]["A"],source_B=dict(path=row["source_path"],sha256=row["sha256"],label_chain=label,pdb_id=pdb))
                        good[f["name"],definition[0]].append((digest(entity_id),q))
                    except ValueError as exc:row["measurements"].append(dict(definition=definition[0],reason=str(exc)))
            except (ValueError,StopIteration) as exc:row.update(status="excluded",reason=str(exc))
    selected=[min(vals,key=lambda x:x[0])[1] for vals in good.values()]
    write_jsonl(OUT/"natural_stable/candidates.jsonl",rows);write_jsonl(OUT/"natural_stable/questions_private.jsonl",selected)
    summary=dict(candidate_entities=len(rows),downloaded_deposits=len(ids),natural_stable_questions=len(selected),families=len({q["group"] for q in selected}),
                 measured_entities=sum(r["status"]=="measured" for r in rows),reasons=dict(Counter(r.get("reason",r["status"]) for r in rows)))
    dump(OUT/"natural_stable/summary.json",summary);print("NATURAL_STABLE",summary,flush=True)


if __name__=="__main__":main()
