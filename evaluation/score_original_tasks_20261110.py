"""Score actual, archived generations against the frozen contact scorer and auxiliary coordinate truth."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from conformation_grounding.evaluate import score
from conformation_grounding.io import ROOT, dump, load, read_jsonl, write_jsonl, sha256
from conformation_grounding.paper_evaluate import finite_number, group_statistics
from conformation_grounding.run import extract_json
from evaluation.original_task_packet_20261110 import DIR, RESULT

CONTACT_TRUTH=ROOT/"experiments/paper_core_v2_20261026/contact_targets_evaluator_only.jsonl"
OLD=ROOT/"review/formal_heldout_scored_20261029/runs/qwen35_9b_heldout_coordinates_20261027/responses.jsonl"
INVERT={"gained":"lost","lost":"gained","absent":"absent","retained":"retained",
        "increased":"decreased","decreased":"increased","stable":"stable"}


def parse(r):
    try:
        return extract_json(r["raw_response"])
    except (TypeError,ValueError):
        return {}


def summary(qs,metrics):
    return dict(questions=len(qs),groups=len({q["homology_component_id"] for q in qs}),metrics={
        k:{"success":sum(bool(r[k]) for r in qs),**group_statistics(qs,k)} for k in metrics})


def contact_questions(inputs,responses,targets):
    by_q=collections.defaultdict(dict)
    for r in inputs:
        rid=r["request_id"]
        t=targets[rid]
        assert t["prompt_sha256"]==r["prompt_sha256"]==responses[rid]["prompt_sha256"]
        by_q[t["question_id"]][t["state"]]=(t,score(parse(responses[rid]),t,.5))
    paired=[]
    for qid,states in by_q.items():
        assert set(states)=={"A","B"}
        t=states["A"][0]
        paired.append(dict(question_id=qid,pair_id=t["pair_id"],homology_component_id=t["homology_component_id"],
            dependency_group_id=t["dependency_group_id"],correct=all(v[1]["correct"] for v in states.values()),
            evidence=all(v[1]["evidence_correct"] for v in states.values()),
            changed=t["answer"]!=states["B"][0]["answer"],
            technical_failure=any(v[1]["technical_failure"] for v in states.values())))
    return paired


def close(value,true):
    return finite_number(value) and abs(value-true)<=.5


def auxiliary_questions(truth,inputs,responses):
    grouped=collections.defaultdict(dict)
    for r in inputs:
        grouped[r["question_id"]][r["role"]]=parse(responses[r["request_id"]])
    paired=[]
    for q in truth:
        p=grouped[q["question_id"]]
        assert set(p)=={"A","B","dual","swapped","sequence"}
        d=q["distances"];label=q["change"]
        distances=[close(p[s].get("distance"),d[s]) for s in ("A","B")]
        if q["task"]=="interface":
            correct=all(p[s].get("contact") is bool(d[s]<8) for s in ("A","B"))
        else:
            correct=all(distances)
        both=all(close(p["dual"].get("distance_"+s),d[s]) for s in ("A","B"))
        direct=p["dual"].get("change")
        reverse=p["swapped"].get("change")
        row=dict(question_id=q["question_id"],pair_id=q["pair_id"],homology_component_id=q["group"],
            dependency_group_id=q["group"],reference_change=label,correct=correct,
            numeric_pair=all(distances),dual_label=direct==label,dual_with_evidence=direct==label and both,
            pair_and_change=correct and direct==label,swap_both_correct=direct==label and reverse==INVERT[label],
            swap_consistent=direct in INVERT and reverse==INVERT[direct],sequence_abstention=p["sequence"]=={"status":"insufficient_information"},
            parse_failure_requests=sum(not bool(v) for v in p.values()))
        paired.append(row)
    return paired


def paired_difference(base,adapted):
    lookup={r["question_id"]:r for r in base}
    cells=collections.Counter()
    groups=collections.defaultdict(list)
    for a in adapted:
        b=lookup[a["question_id"]]
        cells[f"{int(b['correct'])}{int(a['correct'])}"]+=1
        groups[(b["homology_component_id"],b["dependency_group_id"])].append(int(a["correct"])-int(b["correct"]))
    # Diagnostic set contains exactly one protein and two questions per original independent block.
    assert len(groups)==32 and all(len(v)==2 for v in groups.values())
    vals=np.array([np.mean(groups[k]) for k in sorted(groups)])
    rng=np.random.default_rng(20261026)
    boot=vals[rng.integers(0,len(vals),(2000,len(vals)))].mean(axis=1)
    from scipy.stats import binomtest
    n=cells["01"]+cells["10"]
    return dict(base_only=cells["10"],adapter_only=cells["01"],both_correct=cells["11"],both_wrong=cells["00"],
                macro_delta=float(vals.mean()),paired_block_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),
                exact_question_level_mcnemar_p=float(binomtest(cells["01"],n).pvalue) if n else 1.,
                inference_unit="paired whole-block bootstrap; question-level McNemar is descriptive")


def main(archive):
    lock=load(DIR/"packet.lock.json");requests=read_jsonl(DIR/"requests.jsonl")
    assert sha256(DIR/"requests.jsonl")==lock["requests_sha256"]
    lookup={r["request_id"]:r for r in requests}
    records=collections.defaultdict(dict)
    runtimes=[];completed=[]
    with ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(".json") and "/responses/" in "/"+name:
                r=json.loads(z.read(name))
                assert r["arm"] in ("base","fold2reason") and r["request_id"] not in records[r["arm"]]
                req=lookup[r["request_id"]]
                assert all(r[k]==req[k] for k in ("task","role","question_id","prompt_sha256"))
                assert r["runner_sha256"]==lock["runner_sha256"] and r["output_tokens"]==len(r["output_ids"])<=512
                records[r["arm"]][r["request_id"]]=r
            elif Path(name).name.startswith("runtime_") and name.endswith(".json"):
                runtimes.append(json.loads(z.read(name)))
            elif Path(name).name.startswith("completed_") and name.endswith(".json"):
                completed.append(json.loads(z.read(name)))
    assert runtimes and completed and all(r["runner_sha256"]==lock["runner_sha256"] for r in runtimes)
    selected=[r for r in requests if r["task"]=="contact"];ids={r["request_id"] for r in selected}
    assert set(records["fold2reason"])==ids and set(records["base"])==set(lookup)
    assert all(records["fold2reason"][rid]["input_ids_sha256"]==records["base"][rid]["input_ids_sha256"] for rid in ids)
    targets={r["request_id"]:r for r in read_jsonl(CONTACT_TRUTH) if r["request_id"] in ids}
    archived={r["request_id"]:r for r in read_jsonl(OLD) if r["request_id"] in ids}
    out=RESULT/"scored";metrics={};contact={}
    for arm,rr in (("base",records["base"]),("fold2reason",records["fold2reason"]),("archived_base",archived)):
        q=contact_questions(selected,rr,targets);contact[arm]=q
        write_jsonl(out/f"contact_{arm}.jsonl",q)
        metrics[arm]=summary(q,("correct","evidence","technical_failure"))
    metrics["matched_effect"]=paired_difference(contact["base"],contact["fold2reason"])
    for task in ("gate","interface"):
        ins=[r for r in requests if r["task"]==task]
        private=RESULT/task/"questions_private.jsonl"
        assert sha256(private)==lock["sources"][task+"_private"]
        q=auxiliary_questions(read_jsonl(private),ins,records["base"])
        write_jsonl(out/(task+".jsonl"),q)
        metrics[task]=summary(q,("correct","numeric_pair","dual_label","dual_with_evidence","pair_and_change",
                                   "swap_both_correct","swap_consistent","sequence_abstention"))
        metrics[task]["parse_failure_requests"]=sum(r["parse_failure_requests"] for r in q)
    dump(out/"summary.json",dict(archive=str(archive),archive_sha256=sha256(archive),actual_generations=sum(map(len,records.values())),
        checkpoint_runs=runtimes,completion=completed,experiments=metrics))
    for k in ("base","fold2reason","gate","interface"):
        print(k,metrics[k]["metrics"]["correct"]["success"],"/",metrics[k]["questions"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    main(parser.parse_args().archive)
