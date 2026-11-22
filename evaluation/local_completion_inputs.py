"""Join provenanced answers and tool observations to the frozen question IDs for local replay."""
from collections import defaultdict
import hashlib
import math
from pathlib import Path

import numpy as np

from conformation_grounding.evaluate import score
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.run import extract_json
from evaluation.heldout_representations_20261106 import pair_key
from evaluation.offline_representation import PLAN, require, verify_files

OUT = ROOT/"experiments/local_completion_20261108"
REVIEW = ROOT/"review/local_completion_20261108"
REP = ROOT/"experiments/heldout_representations_20261106/scored"
NINE = ROOT/"review/formal_heldout_scored_20261029/runs/qwen35_9b_heldout_coordinates_20261027"
GEOM = ROOT/"runs/paper_core_v2/geometry_heldout_all_20261108"
METHODS = ("esm3", "dplm2_tokenizer", "dplm2_multimodal")


def bound_run(path):
    receipt = load(path/"completion.json")
    require(receipt["completed"] and receipt["responses_sha256"] == sha256(path/"responses.jsonl"), "Invalid run receipt")
    rows = {r["request_id"]: r for r in read_jsonl(path/"responses.jsonl")}
    require(len(rows) == receipt["attempt_records"] == receipt["selected_requests"], "Incomplete response set")
    return rows


def questions():
    verify_files(REP)
    qa, tools = bound_run(NINE), bound_run(GEOM)
    states = read_jsonl(REP/"evaluation_rows_private.jsonl")
    heldout = [r for r in read_jsonl(PLAN/"contact_targets_evaluator_only.jsonl") if r["pool"] == "main_heldout"]
    targets = {r["request_id"]:r for r in heldout}
    require(set(targets)==set(tools) and {r["request_id"] for r in states}==set(qa), "Unequal cohorts")
    grouped = {}
    with np.load(REP/"predictions.npz") as predictions, np.load(REP/"support.npz") as masks:
        for i, r in enumerate(states):
            rid = r["request_id"]
            q = grouped.setdefault(r["question_id"], {k:r[k] for k in ("question_id","pair_id","block_id","positions")})
            g = targets[rid]
            require(r["prompt_sha256"] == g["prompt_sha256"] == qa[rid]["prompt_sha256"], "Input mismatch")
            d = math.dist(*r["query_coordinates"])
            require(abs(g["distance_angstrom"]-d)<1e-8 and r["target"] == int(d<8), "Endpoint mismatch")
            raw = qa[rid]
            parsed = extract_json(raw["raw_response"]) if not raw["error"] else None
            require(parsed==raw["prediction"], "Model response parsing differs")
            valid = score(parsed,g,.5)
            pred = -1 if valid["technical_failure"] or valid["abstain"] else int(parsed["answer"]=="contact")
            record = {"request_id":rid, "coordinates":r["query_coordinates"], "predictions":{"9B":pred}}
            for method in METHODS:
                v = int(predictions[method+"_h0_s7"][i])
                require((v in (0,1)) == bool(masks[method][i]), "Unsupported row mask mismatch")
                record["predictions"][method] = v
            require(r["state"] not in q, "Duplicate QA state")
            q[r["state"]] = record
    control = defaultdict(dict)
    for t in heldout:
        r = tools[t["request_id"]]
        require(r["prompt_sha256"]==t["prompt_sha256"] and not r["error"], "Incorrect tool binding")
        pred = r["prediction"]
        verdict = score(pred,t,.5)
        require(verdict["correct"] and (verdict["abstain"] or verdict["evidence_correct"]), "Tool regression")
        point = {"abstain":pred["abstain"]}
        if t["protocol"]=="single":
            point.update(labels=[pred["answer"]], distances=[pred["evidence"]["distance_angstrom"]])
        else:
            point.update(labels=[pred["answer_A"],pred["answer_B"]], change=pred["change"],
                distances=[pred["evidence"][k] for k in ("distance_A_angstrom","distance_B_angstrom","delta_distance_angstrom")])
        entry = control[t["question_id"]].setdefault(t["condition"],{})
        require(t["state"] not in entry, "Duplicate tool state")
        entry[t["state"]] = point
    require(len(grouped)==len(control)==2006, "Unexpected number of questions")
    write_jsonl(OUT/"qa_and_probes_private.jsonl", [grouped[k] for k in sorted(grouped)])
    write_jsonl(OUT/"geometry_observations.jsonl", ({"question_id":k,"conditions":control[k]} for k in sorted(control)))
    dump(OUT/"response_sources.json", {"qa_run":sha256(NINE/"completion.json"), "native_rep_scores":sha256(REP/"results.lock.json"),
         "tool_run":sha256(GEOM/"completion.json"), "tool_scoring":sha256(REVIEW/"geometry/metrics.json"),
         "frozen_targets":sha256(PLAN/"contact_targets_evaluator_only.jsonl")})


def original_reconstruction():
    previous = ROOT/"experiments/local_followup_20261107/esm3_reconstruction"
    verify_files(previous,"encoding.lock.json")
    reference = {r["question_id"]:r for r in read_jsonl(previous/"scored/questions_private.jsonl") if r["eligible"]}
    visible = {r["question_id"]:r for r in read_jsonl(OUT/"qa_and_probes_private.jsonl")}
    by_pair = defaultdict(list)
    for qid in sorted(reference):
        by_pair[visible[qid]["pair_id"]].append(visible[qid])
    originals = []
    for pid, rows in sorted(by_pair.items()):
        with np.load(previous/"pairs"/(pair_key(pid)+".npz")) as array:
            for r in rows:
                entry = {k:r[k] for k in ("question_id","pair_id","block_id")}
                for s in ("A","B"):
                    xyz = array["decoded_"+s][np.asarray(r["positions"])-1,1].astype(float).tolist()
                    require(abs(math.dist(*xyz)-reference[r["question_id"]]["states"][s]["decoded"])<1e-10,
                            "Original ESM3 round trip differs from stored distance")
                    entry[s]=xyz
                originals.append(entry)
    require(len(originals)==146,"Original reconstruction coverage changed")
    write_jsonl(OUT/"original_decoded_private.jsonl", sorted(originals,key=lambda r:r["question_id"]))


def blind_review():
    cases = read_jsonl(ROOT/"experiments/local_followup_20261107/matched_qa/disagreements_for_review_private.jsonl")
    require(len(cases)==6, "Expected the six recorded disagreements")
    lines = ["# 六道模型分歧题的人工复核表", "",
             "判定标准为两枚 Cα 原子相距严格小于 8 Å。先仅根据两行坐标独立记录 A、B 的标签，再核对匿名回答。原子编号与坐标均取自实际输入。每题单独分配甲和乙的模型身份。", ""]
    key = {}
    ordering = sorted(cases, key=lambda r: hashlib.sha256(("blind20261108/"+r["question_id"]).encode()).digest())
    for n, case in enumerate(ordering, 1):
        case_id = f"R{n:02d}"
        names = ("9B","27B") if n%2 else ("27B","9B")
        lines.extend([f"## {case_id}", "", "| 构象 | 查询残基 | 第一枚 Cα（Å） | 第二枚 Cα（Å） | 独立判定 |",
                      "|---|---|---|---|---|"])
        for s in ("A","B"):
            d = case["states"][s]
            atoms = [a.split(":")[1] for a in d["query_atoms"]]
            xyz = ["("+", ".join(str(c) for c in p)+")" for p in d["query_coordinates"]]
            lines.append(f"| {s} | {'、'.join(atoms)} | {xyz[0]} | {xyz[1]} | 　 |")
        lines.extend(["", "<details><summary>记录独立判定后，展开两份回答</summary>", "",
                      "| 构象 | 甲的分类和所报距离 | 乙的分类和所报距离 |","|---|---|---|"])
        for s in ("A","B"):
            raw = case["states"][s]["raw_responses"]
            answers = [extract_json(raw[name]) for name in names]
            text = [f'{a["answer"]}，{a["evidence"]["distance_angstrom"]} Å' for a in answers]
            lines.append(f"| {s} | {text[0]} | {text[1]} |")
        lines.extend(["", "</details>", "", "复核人 __________　日期 __________　判定依据或异议 ____________________", ""])
        key[case_id] = {"question_id":case["question_id"], "assignments":{"甲":names[0],"乙":names[1]},
                        "gold":{s:case["states"][s]["target"] for s in ("A","B")},"human_review":None}
    REVIEW.mkdir(exist_ok=True,parents=True)
    form = REVIEW/"human_review_blind.md"
    answer_key = REVIEW/"human_review_key_private.json"
    if not form.exists():
        form.write_text("\n".join(lines),encoding="utf-8")
    if not answer_key.exists():
        dump(answer_key, key)


if __name__=="__main__":
    questions()
    original_reconstruction()
    blind_review()
