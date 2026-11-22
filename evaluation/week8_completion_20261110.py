"""Freeze additional task-specific readouts, then score only actual recorded model outputs."""
import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.run import extract_json

EXP=ROOT/"experiments/week8_completion_20261110"
OUT=ROOT/"review/week8_completion_20261110"
OLD=ROOT/"review/original_tasks_20261110"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


POCKET_RULE = (
    'Compare the relative openness of the SAME fixed site in two conformations of one protein. '
    'You receive measured geometry, not atomic coordinates. No affinity or binding claim is requested. '
    'For A_more_open require gate_A-gate_B>0.5 angstrom, volume_A_lower-volume_B_upper>=50 cubic angstrom, '
    '(volume_A_lower-volume_B_upper)/max(volume_A_lower,volume_B_upper)>=0.20, '
    'reachable_A_lower>reachable_B_upper, and direction_robust=true. Reverse A and B for B_more_open. '
    'An explicit identical_same_geometry=true is stable. If geometry is missing or the bounds do not '
    'establish either direction, answer insufficient_information. '
    'Return JSON only: {"answer":"A_more_open|B_more_open|stable|insufficient_information",'
    '"gate_A":number or null,"gate_B":number or null,"guaranteed_volume_gap":number or null}. '
    'guaranteed_volume_gap is the lower bound for the more-open state minus the upper bound for the other '
    'state, zero for identical geometry, and null for insufficient information. Data: '
)


def pocket_answer(data):
    if data.get("identical_same_geometry"):
        return dict(answer="stable",gate_A=data["A"]["gate"],gate_B=data["B"]["gate"],guaranteed_volume_gap=0.)
    if not all(s in data and isinstance(data[s],dict) for s in ("A","B")):
        return dict(answer="insufficient_information",gate_A=None,gate_B=None,guaranteed_volume_gap=None)
    for a,b in (("A","B"),("B","A")):
        x,y=data[a],data[b]
        delta=x["volume_lower"]-y["volume_upper"]
        if (x["gate"]-y["gate"]>.5 and delta>=50 and delta/max(x["volume_lower"],y["volume_upper"],1e-9)>=.2
                and x["reachable_lower"]>y["reachable_upper"] and data.get("direction_robust") is True):
            return dict(answer=a+"_more_open",gate_A=data["A"]["gate"],gate_B=data["B"]["gate"],guaranteed_volume_gap=delta)
    return dict(answer="insufficient_information",gate_A=None,gate_B=None,guaranteed_volume_gap=None)


def prepare():
    old_requests={r["question_id"]:r for r in read_jsonl(ROOT/"experiments/original_tasks_20261110/requests.jsonl") if r["role"]=="dual"}
    reqs=[];truth=[]
    def add(qid,task,condition,prompt,target,group):
        rid=digest("week8/"+qid+"/"+condition)[:32]
        reqs.append(dict(request_id=rid,question_id=qid,task=task,condition=condition,prompt=prompt,prompt_sha256=digest(prompt)))
        truth.append(dict(request_id=rid,question_id=qid,task=task,condition=condition,group=group,expected=target))
    for task in ("gate","interface"):
        for q in read_jsonl(OLD/task/"questions_private.jsonl"):
            target={"change":q["change"],"distance_A":q["distances"]["A"],"distance_B":q["distances"]["B"]}
            add(q["question_id"],task,"coordinates",old_requests[q["question_id"]]["prompt"],target,q["group"])
            definition=("Contact means distance <8.0 angstrom. A-to-B labels are gained (false to true), "
                        "lost (true to false), retained (true to true), absent (false to false). " if task=="interface" else
                        "For distance_B-distance_A use increased above +0.5 angstrom, decreased below -0.5 angstrom, otherwise stable. ")
            prompt=('Answer JSON only: {"distance_A":number,"distance_B":number,"change":string}. '
                    +definition+"Measured geometry from the same anonymous positions in both conformations: "
                    +json.dumps({"distance_A":round(q["distances"]["A"],6),"distance_B":round(q["distances"]["B"],6)},separators=(",",":")))
            add(q["question_id"],task,"facts",prompt,target,q["group"])
    conds=read_jsonl(OLD/"pocket/completion_bound_conditions.jsonl")
    originals={r["id"]:r for r in read_jsonl(OLD/"pocket/cases.jsonl")}
    for case in read_jsonl(OLD/"pocket/completion_bound_cases.jsonl"):
        if case["relative_label"]!="T_more_open":
            continue
        c,=[r for r in conds if r["id"]==case["id"] and r["alignment"]=="domain" and r["spacing"]==.5 and r["probe"]==1.4]
        n=len(originals[case["id"]]["ligand_atoms"]); vmax=math.ceil(4*math.pi*6**3/3+1)
        gates=case["certificate"]["opposite_side_gates_A"]
        r=dict(gate=round(gates["R"],6),volume_lower=0.,volume_upper=c["closed_upper"]["connected_A3"],
               reachable_lower=0,reachable_upper=len(c["closed_upper"]["endpoints"]))
        t=dict(gate=round(gates["T"],6),volume_lower=c["open_lower"]["connected_A3"],volume_upper=vmax,
               reachable_lower=len(c["open_lower"]["endpoints"]),reachable_upper=n)
        qid="P"+digest(case["id"])[:14]
        import gemmi
        source=ROOT/Path(originals[case["id"]]["provenance"]["T"]["path"].replace("\\","/"))
        structure=gemmi.read_structure(str(source))
        entity,=[e for e in structure.entities if e.entity_type==gemmi.EntityType.Polymer]
        sequence="".join(gemmi.find_tabulated_residue(x).one_letter_code for x in entity.full_sequence)
        assert len(sequence)==238 and sequence.isupper()
        # Pair-hash fixes presentation order before model inference, without leaking identity.
        a,b=(r,t) if int(digest(case["id"])[0],16)%2 else (t,r)
        actual=dict(A=a,B=b,direction_robust=True,identical_same_geometry=False)
        inputs=dict(facts=actual,swapped=dict(actual,A=b,B=a),
                    identical_R=dict(A=r,B=r,identical_same_geometry=True),
                    identical_T=dict(A=t,B=t,identical_same_geometry=True),
                    missing=dict(geometry_available=False),
                    sequence=dict(sequence_A=sequence,sequence_B=sequence))
        for name,data in inputs.items():
            add(qid,"pocket",name,POCKET_RULE+json.dumps(data,separators=(",",":")),pocket_answer(data),"LAO_shared_2LAO")
    assert len(reqs)==156 and len({r["request_id"] for r in reqs})==156
    write_jsonl(EXP/"requests.jsonl",reqs);write_jsonl(EXP/"targets_private.jsonl",truth)
    lock=dict(requests_sha256=sha256(EXP/"requests.jsonl"),targets_sha256=sha256(EXP/"targets_private.jsonl"),
              protocol_sha256=sha256(EXP/"protocol.json"),runner_sha256=sha256(ROOT/"cluster/week8_cpu_20261110.py"),
              counts=dict(Counter(r["task"] for r in reqs)),base_revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
              source_hashes={task:sha256(OLD/task/"questions_private.jsonl") for task in ("gate","interface")})
    dump(EXP/"packet.lock.json",lock)
    with ZipFile(ROOT/"deliverables/week8_completion_20261110.zip","w",ZIP_DEFLATED) as z:
        for p,n in [(EXP/"requests.jsonl","requests.jsonl"),(EXP/"packet.lock.json","packet.lock.json"),
                    (ROOT/"cluster/week8_cpu_20261110.py","runner.py"),
                    (ROOT/"deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json","base.lock.json")]:
            z.write(p,n)
    print(json.dumps(lock["counts"]),flush=True)


if __name__=="__main__":
    prepare()
