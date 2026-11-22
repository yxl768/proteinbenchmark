"""Verify six AI adjudications against the deposits and audit Qwen labels against their own numeric evidence."""
from collections import Counter, defaultdict
import math

from conformation_grounding.cpu_paper_progress_20261031 import FORMAL, NAME
from conformation_grounding.evaluate import score
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.paper_protocol import verify_plan
from conformation_grounding.run import extract_json
from evaluation.heldout_matched_followup import DEFAULT as MATCHED, RECOVERED, REPS, read_run
from evaluation.local_boundary_verify import job as read_deposited_ca
from evaluation.local_completion_replay import aggregate
from evaluation.offline_representation import PLAN, RELEASE, require, verify_files


PREV = ROOT / "review/local_completion_20261108"
DATA = ROOT / "experiments/ai_followup_20261109"
OUT = ROOT / "review/ai_followup_20261109"
MODELS = ("9B", "27B")


def label(d):
    return "contact" if d < 8 else "no_contact"


def state_score(source, target, tolerance):
    try:
        prediction = extract_json(source["raw_response"])
    except (ValueError, TypeError):
        prediction = None
    require(prediction == source["prediction"], "Archived parsed answer differs from raw text")
    frozen = score(prediction, target, tolerance)
    answer = distance = implied = None
    atoms_ok = False
    if prediction is not None and not frozen["technical_failure"] and not frozen["abstain"]:
        answer = prediction["answer"]
        evidence = prediction.get("evidence")
        if isinstance(evidence, dict):
            atoms = evidence.get("atom_pair")
            atoms_ok = isinstance(atoms, list) and len(atoms) == 2 and sorted(atoms) == sorted(target["atom_pair"])
            value = evidence.get("distance_angstrom")
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                distance = value
                if atoms_ok:
                    implied = label(value)
    return dict(answer=answer, distance=distance, atoms_match=atoms_ok, implied=implied,
                explicit_correct=frozen["correct"], evidence_correct=frozen["evidence_correct"],
                implied_correct=implied == target["answer"], abstain=frozen["abstain"], format_failure=frozen["technical_failure"],
                contradiction=answer != implied if implied is not None and answer is not None else None,
                distance_error=abs(distance-target["distance_angstrom"]) if distance is not None else None)


def adjudicate(targets, raw, routing, tolerance):
    seal = load(OUT/"commit_before_reveal.json")
    require(sha256(DATA/"anonymous_judgments.json") == seal["judgments_sha256"] and
            sha256(PREV/"human_review_blind.md") == seal["form_sha256"], "Anonymous review seal mismatch")
    decisions = load(DATA/"anonymous_judgments.json")["decisions"]
    reveal = load(PREV/"human_review_key_private.json")
    cases = {r["question_id"]:r for r in read_jsonl(MATCHED/"disagreements_for_review_private.jsonl")}
    require(len(decisions) == len(cases) == 6 and set(reveal) == set(decisions) and
            {r["question_id"] for r in reveal.values()} == set(cases), "Six-case reconciliation failed")
    manifest = {r["pair_id"]:r for r in read_jsonl(RELEASE/"contact/manifest.jsonl")}
    sources = {r["pair_id"]:r for r in read_jsonl(ROOT/"experiments/local_completion_20261108/boundary/pair_sources.jsonl")}
    reviewed = []
    errors = []
    for rid, blind in decisions.items():
        key = reveal[rid]
        qid = key["question_id"]
        case = cases[qid]
        pid = case["pair_id"]
        winning_model = key["assignments"][blind["winner"]]
        record = dict(case=rid, question_id=qid, pair_id=pid, assignment=key["assignments"], winner=winning_model,
                      rationale=blind["reason"], change=case["change"], states={})
        for s in ("A", "B"):
            item = case["states"][s]
            request = item["request_id"]
            target = targets[request]
            visible = routing[request]
            require(visible["question_id"] == qid and visible["state"] == s and visible["pair_id"] == pid and
                    target["atom_pair"] == item["query_atoms"], "Wrong source identity")
            positions = visible["positions"]
            raw_ref = sources[pid]["raw_states"][s]
            points = read_deposited_ca((raw_ref, manifest[pid]["sequence"], set(positions)))
            xyz = [points[p] for p in positions]
            require(xyz == visible["query_coordinates"] == item["query_coordinates"], "Deposited versus prompt coordinates differ")
            d = math.dist(*xyz)
            errors.extend(abs(d-z) for z in (target["distance_angstrom"], item["distance_Angstrom"],
                          float(seal["anonymous_form_distances_angstrom"][rid][s])))
            expected = label(d)
            require(expected == blind[s] == target["answer"] == key["gold"][s] == item["target"], "AI or reference label differs")
            outputs = {}
            for m in MODELS:
                full = raw[m][request]
                require(full["raw_response"] == item["raw_responses"][m], "Review response differs from original")
                outputs[m] = dict(raw_text=full["raw_response"], **state_score(full, target, tolerance))
            record["states"][s] = dict(request_id=request, deposited=raw_ref["path"], source_sha256=raw_ref["sha256"],
                    label_asym_id=raw_ref["label_chain"], positions=positions, coordinates=xyz,
                    distance_angstrom=d, label=expected, responses=outputs)
        totals = {m:{k:all(record["states"][s]["responses"][m][k] for s in ("A","B"))
                     for k in ("explicit_correct","evidence_correct")} for m in MODELS}
        require([m for m in MODELS if totals[m]["explicit_correct"]] == [winning_model], "AI winner differs from frozen scoring")
        record["paired"] = totals
        reviewed.append(record)
    require(max(errors) < 1e-8, "Distance mismatch in review")
    stats = {"reviewer":"Codex (AI)", "completed":len(reviewed), "unresolved":0, "human_signatures":0,
             "classification_pair_wins":dict(Counter(r["winner"] for r in reviewed)),
             "evidence_pair_wins":{m:sum(r["paired"][m]["evidence_correct"] for r in reviewed) for m in MODELS},
             "single_state_with_evidence":{m:sum(r["states"][s]["responses"][m]["evidence_correct"] for r in reviewed for s in ("A","B")) for m in MODELS},
             "states_checked":len(reviewed)*2, "ca_observations":len(reviewed)*4, "max_distance_check_delta":max(errors),
             "form_and_verdict_seal":sha256(OUT/"commit_before_reveal.json"), "case_map_sha256":sha256(PREV/"human_review_key_private.json")}
    dump(OUT/"ai_review.json", dict(summary=stats, cases=reviewed))
    return stats


def diagnose(model, selected, scored):
    groups = defaultdict(dict)
    for request in sorted(selected):
        r = scored[model][request]
        group = groups[r["question_id"]]
        require(r["state"] not in group, "Repeated Qwen state")
        group[r["state"]] = r
    rows = []
    for qid, states in sorted(groups.items()):
        require(set(states) == {"A","B"}, "Missing Qwen state")
        a, b = states["A"], states["B"]
        require((a["pair_id"],a["block_id"]) == (b["pair_id"],b["block_id"]), "Unpaired Qwen routing")
        r = {k:a[k] for k in ("question_id","pair_id","block_id")}
        r["changed"] = a["truth"] != b["truth"]
        for k in ("explicit_correct", "implied_correct", "evidence_correct"):
            r[k] = int(a[k] and b[k])
        r["difference"] = r["implied_correct"] - r["explicit_correct"]
        r["newly_correct"] = int(r["difference"] == 1)
        r["newly_wrong"] = int(r["difference"] == -1)
        r["states_contradictory"] = sum(st["contradiction"] is True for st in (a,b))
        r["states_with_usable_distances"] = sum(st["implied"] is not None for st in (a,b))
        rows.append(r)
    results = {}
    for view, keep in (("all",rows),("changed",[r for r in rows if r["changed"]]),("stable",[r for r in rows if not r["changed"]])):
        results[view] = {k:aggregate(keep,k) for k in ("explicit_correct","implied_correct","evidence_correct","difference")}
        results[view].update({k:sum(r[k] for r in keep) for k in ("newly_correct","newly_wrong","states_contradictory","states_with_usable_distances")})
    return results


def main():
    verify_plan(PLAN)
    verify_files(REPS, "inputs.lock.json")
    verify_files(MATCHED)
    targets = {r["request_id"]:r for r in read_jsonl(PLAN/"contact_targets_evaluator_only.jsonl") if
               r["pool"] == "main_heldout" and r["condition"] == "coordinates"}
    routing = {r["request_id"]:r for r in read_jsonl(REPS/"heldout_inputs.jsonl")}
    tag = "qwen35_27b_heldout_diagnostic"
    directory = RECOVERED/"strong_heldout/runs"/tag
    small = set(load(directory/"run_config.json")["selected_request_ids"])
    require(len(targets) == 4012 and set(targets) == set(routing) and len(small) == 128 and small <= set(targets), "Wrong Qwen cohorts")
    tolerance = load(PLAN/"protocol.json")["evidence_tolerance_angstrom"]
    require(tolerance == 0.5, "Evidence threshold changed")
    raw, raw_sha = {}, {}
    for m, path, ids in (("9B",FORMAL/"runs"/NAME,targets),("27B",directory,small)):
        raw[m], raw_sha[m] = read_run(path, ids, sha256(PLAN/"experiment.lock.json"))
    require(raw_sha == load(MATCHED/"summary.json")["matched_qwen"]["raw_sha256"], "Qwen source hashes differ")
    review = adjudicate(targets, raw, routing, tolerance)
    scored = defaultdict(dict)
    for m in MODELS:
        for request, response in raw[m].items():
            visible, target = routing[request], targets[request]
            require(response["prompt_sha256"] == target["prompt_sha256"] == visible["prompt_sha256"] and
                    abs(math.dist(*visible["query_coordinates"]) - target["distance_angstrom"]) < 1e-8, "Qwen input mismatch")
            row = {k:visible[k] for k in ("question_id","pair_id","block_id","state","request_id","positions","query_coordinates")}
            scored[m][request] = dict(row, model=m, truth=target["answer"], deposited_distance=target["distance_angstrom"],
                                      **state_score(response,target,tolerance))
    write_jsonl(OUT/"qwen_states_private.jsonl", (scored[m][rid] for m in MODELS for rid in sorted(scored[m])))
    stats = {name:diagnose(m,ids,scored) for name,m,ids in (("matched_9B","9B",small),("matched_27B","27B",small),("full_9B","9B",targets))}
    require([stats[k]["all"]["explicit_correct"]["sum"] for k in ("matched_9B","matched_27B")] == [19,23],
            "Matched Qwen classification replication failed")
    dump(OUT/"qwen_summary.json", {"results":stats, "raw_response_sha256":raw_sha,
         "source_protocol_sha256":sha256(DATA/"protocol.json"), "paired_review":review})
    print(review)
    print({k: (v["all"]["explicit_correct"]["sum"],v["all"]["implied_correct"]["sum"]) for k,v in stats.items()})


if __name__ == "__main__":
    main()
