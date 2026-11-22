"""Score the frozen CPU packet from recorded generations; no model-as-judge labels."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.paper_evaluate import finite_number
from conformation_grounding.run import extract_json
from evaluation.week8_completion_20261110 import EXP, OUT, OLD


def near(x, y, tolerance=.5):
    return finite_number(x) and abs(x-y) <= tolerance


def implied(task, a, b):
    if not all(finite_number(x) for x in (a,b)):
        return None
    if task == "interface":
        return {(False,True):"gained",(True,False):"lost",(True,True):"retained",(False,False):"absent"}[a<8,b<8]
    return "increased" if b-a>.5 else "decreased" if b-a<-.5 else "stable"


def describe(rows, field):
    groups=defaultdict(list)
    for r in rows:
        groups[r["group"]].append(float(r[field]))
    values=np.array([np.mean(groups[k]) for k in sorted(groups)])
    ci=None
    if len(values)>1:
        rng=np.random.default_rng(20261110)
        boot=values[rng.integers(0,len(values),(5000,len(values)))].mean(axis=1)
        ci=np.quantile(boot,[.025,.975]).tolist()
    return dict(success=sum(bool(r[field]) for r in rows),denominator=len(rows),
                micro=sum(bool(r[field]) for r in rows)/len(rows),group_macro=float(values.mean()),
                groups=len(values),group_bootstrap_ci95=ci)


def score_row(req, target, response):
    parsed={};error="missing_response" if response is None else None
    if response is not None:
        try:
            parsed=extract_json(response["raw_response"])
        except (ValueError,TypeError) as exc:
            error=str(exc)
    true=target["expected"];task=req["task"]
    if task in ("gate","interface"):
        valid=set(parsed)=={"distance_A","distance_B","change"} and all(
            finite_number(parsed.get("distance_"+s)) for s in ("A","B")) and parsed.get("change") in (
            {"gained","lost","retained","absent"} if task=="interface" else {"increased","decreased","stable"})
        label=parsed.get("change")==true["change"]
        numeric=all(near(parsed.get(k),true[k]) for k in ("distance_A","distance_B"))
        consistent=valid and implied(task,parsed.get("distance_A"),parsed.get("distance_B"))==parsed["change"]
    else:
        keys={"answer","gate_A","gate_B","guaranteed_volume_gap"}
        abstain=true["answer"]=="insufficient_information"
        valid=set(parsed)==keys and parsed.get("answer") in {
            "A_more_open","B_more_open","stable","insufficient_information"} and all(
            parsed.get(k) is None or finite_number(parsed.get(k)) for k in keys-{"answer"})
        label=parsed.get("answer")==true["answer"]
        numeric=all(k in parsed and (parsed[k] is None if abstain else near(parsed[k],true[k],
                       .5 if k.startswith("gate_") else 1e-3)) for k in keys-{"answer"})
        # Full bound/endpoint consistency is determined by the fixed input oracle;
        # these three reported numbers alone do not re-establish all inequalities.
        consistent=valid and label and numeric
    return {k:req[k] for k in ("request_id","question_id","task","condition")}|dict(
        group=target["group"],expected=true,parsed=parsed,label_correct=bool(label),
        numeric_evidence_correct=bool(numeric),label_with_evidence=bool(label and numeric and valid),
        self_consistent=bool(consistent),strict_schema_valid=bool(valid),
        missing=response is None,parse_failure=error is not None,parse_error=error,
        at_token_limit=response is not None and response["output_tokens"]==256)


def main(archive, expected_sha, output=OUT/"scored", allow_partial=False):
    actual_sha=sha256(archive)
    assert actual_sha==expected_sha,"Transferred archive hash differs from independent terminal receipt"
    lock=load(EXP/"packet.lock.json")
    for file,key in (("requests.jsonl","requests_sha256"),("targets_private.jsonl","targets_sha256"),
                     ("protocol.json","protocol_sha256")):
        assert sha256(EXP/file)==lock[key]
    assert sha256(ROOT/"cluster/week8_cpu_20261110.py")==lock["runner_sha256"]
    for task,h in lock["source_hashes"].items():
        assert sha256(OLD/task/"questions_private.jsonl")==h
    requests=read_jsonl(EXP/"requests.jsonl");targets=read_jsonl(EXP/"targets_private.jsonl")
    reqmap={r["request_id"]:r for r in requests};truth={r["request_id"]:r for r in targets}
    assert len(requests)==len(reqmap)==len(truth)==156 and reqmap.keys()==truth.keys()
    original={r["question_id"]:r for r in read_jsonl(ROOT/"experiments/original_tasks_20261110/requests.jsonl") if r["role"]=="dual"}
    for r in requests:
        assert hashlib.sha256(r["prompt"].encode()).hexdigest()==r["prompt_sha256"]
        assert all(r[k]==truth[r["request_id"]][k] for k in ("question_id","task","condition"))
        if r["condition"]=="coordinates":
            assert r["prompt"]==original[r["question_id"]]["prompt"]
    records={};runtime=None;completion=None;submission=None
    with ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        assert json.loads(z.read("packet.lock.json"))==lock
        for name in z.namelist():
            if name.startswith("results/responses/") and name.endswith(".json"):
                r=json.loads(z.read(name));rid=r["request_id"]
                assert rid in reqmap and rid not in records and Path(name).stem==rid
                assert all(r[k]==reqmap[rid][k] for k in ("task","condition","question_id","prompt_sha256"))
                assert r["runner_sha256"]==lock["runner_sha256"] and r["output_tokens"]==len(r["output_ids"])<=256
                assert 0<r["input_tokens"]<=4096 and len(r["input_ids_sha256"])==64
                records[rid]=r
            elif name=="results/runtime.json": runtime=json.loads(z.read(name))
            elif name=="results/completion.json": completion=json.loads(z.read(name))
            elif name=="submission.json": submission=json.loads(z.read(name))
    assert runtime is not None and runtime["runner_sha256"]==lock["runner_sha256"]
    assert runtime["requests_sha256"]==lock["requests_sha256"] and runtime["base_revision"]==lock["base_revision"]
    assert runtime["device"]=="cpu" and runtime["dtype"]=="float32" and runtime["max_new_tokens"]==256
    assert submission and all(r["job"]==runtime["job"]==submission["job"] for r in records.values())
    complete=len(records)==len(requests) and completion is not None
    if complete:
        assert completion["actual_files"]==completion["requests"]==156 and completion["job"]==runtime["job"]
    if not allow_partial:
        assert complete,"Full frozen packet is incomplete; do not report as completed"
    rows=[score_row(r,truth[r["request_id"]],records.get(r["request_id"])) for r in requests]
    write_jsonl(output/"per_request.jsonl",rows)
    experiments={};deltas={}
    fields=("label_correct","numeric_evidence_correct","label_with_evidence","self_consistent","strict_schema_valid","missing","parse_failure","at_token_limit")
    for task in ("gate","interface","pocket"):
        tr=[r for r in rows if r["task"]==task];experiments[task]={}
        for cond in sorted({r["condition"] for r in tr}):
            experiments[task][cond]={f:describe([r for r in tr if r["condition"]==cond],f) for f in fields}
        if task=="pocket":continue
        paired=defaultdict(dict)
        for r in tr:paired[r["question_id"]][r["condition"]]=r
        groups=defaultdict(list);cells=Counter()
        for qid,p in paired.items():
            a,b=p["coordinates"],p["facts"]
            assert a["group"]==b["group"] and a["expected"]==b["expected"]
            cells[str(int(a["label_correct"]))+str(int(b["label_correct"]))]+=1
            groups[a["group"]].append(float(b["label_correct"])-float(a["label_correct"]))
        vals=np.array([np.mean(groups[k]) for k in sorted(groups)])
        rng=np.random.default_rng(20261110)
        boot=vals[rng.integers(0,len(vals),(5000,len(vals)))].mean(axis=1)
        deltas[task]=dict(questions=len(paired),groups=len(groups),facts_minus_coordinates_group_macro=float(vals.mean()),
                         paired_block_ci95=np.quantile(boot,[.025,.975]).tolist(),
                         coordinates_only=cells["10"],facts_only=cells["01"],both=cells["11"],neither=cells["00"],
                         valid_complete_comparison=complete)
    pocket_pairs=defaultdict(dict)
    for r in rows:
        if r["task"]=="pocket":pocket_pairs[r["question_id"]][r["condition"]]=r
    invert={"A_more_open":"B_more_open","B_more_open":"A_more_open","stable":"stable","insufficient_information":"insufficient_information"}
    swap=[]
    for qid,p in pocket_pairs.items():
        a=p["facts"]["parsed"].get("answer");b=p["swapped"]["parsed"].get("answer")
        swap.append(dict(question_id=qid,group="LAO_shared_2LAO",consistent=a in invert and b==invert[a],
                         both_correct=p["facts"]["label_correct"] and p["swapped"]["label_correct"]))
    report=dict(archive_sha256=actual_sha,actual_generations=len(records),expected_generations=156,
        complete=complete,missing=len(requests)-len(records),runtime=runtime,completion=completion,
        experiments=experiments,matched_comparisons=deltas,
        pocket_swap={f:describe(swap,f) for f in ("consistent","both_correct")},
        limitations=["CPU FP32 matched comparison, separate from historical GPU BF16 results.",
          "Gate has four groups; its bootstrap is exploratory.",
          "Pocket input supplies geometry facts; three related pairs form only one group and have no CI.",
          "Scoring saved outputs is not rerunning the language model or completing E6 training."])
    dump(output/"summary.json",report)
    for task,conds in experiments.items():
        print(task,{c:f"{v['label_correct']['success']}/{v['label_correct']['denominator']}" for c,v in conds.items()})
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path);p.add_argument("--sha256",required=True)
    p.add_argument("--output",type=Path,default=OUT/"scored");p.add_argument("--allow-partial",action="store_true")
    a=p.parse_args();main(a.archive,a.sha256,a.output,a.allow_partial)
