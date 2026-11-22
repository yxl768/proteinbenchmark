"""Make truth-free, hash-addressed inputs for the new scientific QA and exact Fold2Reason transfer."""
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from conformation_grounding.io import ROOT, dump, load, read_jsonl, write_jsonl, sha256
from evaluation.heldout_interface_20261110 import digest

DIR = ROOT/"experiments/original_tasks_20261110"
RESULT = ROOT/"review/original_tasks_20261110"
PACK = ROOT/"deliverables/original_tasks_20261110.zip"


def model_prompt(q, role):
    multi = q["task"] == "interface"
    pos = q["positions"]
    if multi:
        i, j = pos
        rule = (f"In this homodimer measure the smaller of the two distances CA(X,{i}) to CA(Y,{j}) "
                f"and CA(X,{j}) to CA(Y,{i}). A contact is a distance below 8.0 angstrom.")
    else:
        rule = (f"Measure the Euclidean distance between the arithmetic C-alpha centroids of sequence positions "
                f"{pos[0]} and {pos[1]}. For B minus A use increased above +0.5 angstrom, decreased below "
                "-0.5 angstrom, otherwise stable.")
    prompt = "Answer with one JSON object. Coordinates are in angstrom. "+rule+" "
    if role=="sequence":
        return (prompt+"Only the amino acid sequence is available: "+q["sequence"]+
                '. If the requested state-specific geometry cannot be determined, return {"status":"insufficient_information"}. '
                "What is the distance in this conformation?")
    if role in ("A","B"):
        prompt += ('Return {"distance": number, "contact": true or false}. ' if multi else
                   'Return {"distance": number}. ')
        # No A/B cue on single-state trials.
        return prompt+"C-alpha coordinates: "+json.dumps(q["atoms"][role],separators=(",",":"))
    choices = "gained, lost, retained or absent" if multi else "increased, decreased or stable"
    prompt += ('Return {"distance_A": number, "distance_B": number, "change": string}. '
               f"Classify the A-to-B change as {choices}. ")
    first, second=("A","B") if role=="dual" else ("B","A")
    return prompt+"C-alpha coordinates: "+json.dumps({"A":q["atoms"][first],"B":q["atoms"][second]},separators=(",",":"))


def main():
    records = []
    prior=ROOT/"deliverables/strong_evaluation_20261027/requests.jsonl"
    frozen=load(ROOT/"experiments/paper_core_v2_20261026/cohorts.json")["main_heldout"]["diagnostic_question_ids"]
    for r in read_jsonl(prior):
        if r["pool"]=="main_heldout" and r["condition"]=="coordinates":
            assert r["question_id"] in frozen and r["prompt_sha256"]==digest(r["prompt"])
            records.append({k:r[k] for k in ("question_id","request_id","prompt","prompt_sha256")}|
                           dict(task="contact",role=r["state"]))
    assert len(records)==128 and {r["question_id"] for r in records}==set(frozen)
    for task in ("gate","interface"):
        for q in read_jsonl(RESULT/task/"questions_private.jsonl"):
            for role in ("A","B","dual","swapped","sequence"):
                prompt=model_prompt(q,role)
                records.append(dict(question_id=q["question_id"],request_id=digest(q["question_id"]+"|"+role)[:32],
                                    task=task,role=role,prompt=prompt,prompt_sha256=digest(prompt)))
    assert len({r["request_id"] for r in records})==len(records)
    path=DIR/"requests.jsonl"
    write_jsonl(path,records)
    sources={f"{task}_private":sha256(RESULT/task/"questions_private.jsonl") for task in ("gate","interface")}
    sources.update({p.name:sha256(p) for p in [prior,DIR/"interface_protocol.json",DIR/"gate_protocol.json"]})
    script=ROOT/"cluster/original_tasks_20261110.py"
    lock=dict(requests_sha256=sha256(path),runner_sha256=sha256(script),sources=sources,
         readout="greedy original processor template; two same-runtime base/Fold2Reason arms on the frozen contact set; base on the new tasks",
         batch_size=8,max_input_tokens=4096,max_new_tokens=512,thinking=False,do_sample=False,
         base_revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
         adapter_revision="9d97717228e86e778264ec1da2aa4ae7f27b44c0",seed=20260729,
         counts=dict(Counter(r["task"] for r in records)))
    dump(DIR/"packet.lock.json",lock)
    with ZipFile(PACK,"w",ZIP_DEFLATED) as z:
        for p,n in [(path,path.name),(DIR/"packet.lock.json","packet.lock.json"),(script,"runner.py"),
                    (ROOT/"deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json","base.lock.json")]:
            z.write(p,n)
    print(lock["counts"],sha256(PACK))


if __name__=="__main__":
    main()
