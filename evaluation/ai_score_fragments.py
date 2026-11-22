"""Score the locked ESM3 segments on original and distance-to-threshold questions separately."""
from collections import Counter, defaultdict
import math

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.ai_esm3_fragments import BOUNDARY, DESIGN, FULL, ORIGINAL, OUT as FRAGMENTS
from evaluation.heldout_representations_20261106 import pair_key
from evaluation.local_completion_replay import aggregate
from evaluation.offline_representation import PLAN, RELEASE, require, verify_files


OUT = ROOT / "review/ai_followup_20261109"


def inputs():
    questions = {r["question_id"]:r for r in read_jsonl(BOUNDARY/"questions_private.jsonl") if r["pool"] == "main_heldout"}
    groups = defaultdict(dict)
    for r in read_jsonl(ORIGINAL/"heldout_inputs.jsonl"):
        groups[r["question_id"]][r["state"]] = r
    for qid, states in groups.items():
        a,b = states["A"], states["B"]
        require(all(a[k] == b[k] for k in ("block_id","pair_id","positions")), "Unpaired original endpoints")
        questions[qid] = {k:a[k] for k in ("question_id","pair_id","block_id","positions")} | dict(
                          coordinates=[a["query_coordinates"],b["query_coordinates"]], band=None)
    return questions


def measurements(npz, positions, start):
    ix = np.asarray(positions) - start
    return [npz["decoded_"+s][ix,1,:].astype(float).tolist() for s in ("A","B")]


def score_rows(rows):
    values = {}
    for cohort in ("anchor","expansion"):
        by_track = {}
        for track in ("original","boundary"):
            data = []
            for row in rows:
                if (row["cohort"],row["track"]) != (cohort,track):
                    continue
                d = [math.dist(*pair) for pair in row["deposited"]]
                expected = [v<8 for v in d]
                r = {k:row[k] for k in ("pair_id","block_id","question_id","band")}
                r["changed"] = expected[0] != expected[1]
                for mode, pts in row["reconstruction"].items():
                    ds = [math.dist(*pair) for pair in pts]
                    r[mode] = int([v<8 for v in ds] == expected)
                    r[mode+"_distance_mae"] = sum(abs(g-p) for g,p in zip(d,ds))/2
                if cohort == "anchor":
                    r["fragment_minus_full"] = r["fragment"] - r["full"]
                    r["fragment_only"] = int(r["fragment_minus_full"] == 1)
                    r["full_only"] = int(r["fragment_minus_full"] == -1)
                data.append(r)
            slices = {"all":data,"changed":[r for r in data if r["changed"]],"stable":[r for r in data if not r["changed"]]}
            if track == "boundary":
                slices.update({f"band_{b}":[r for r in data if r["band"] == b] for b in range(4)})
            names = ["fragment","fragment_distance_mae"]
            if cohort == "anchor":
                names.extend(["full","full_distance_mae","fragment_minus_full","fragment_only","full_only"])
            by_track[track] = {s:{method:aggregate(rs,method) for method in names} for s,rs in slices.items()}
        values[cohort] = by_track
    return values


def main():
    selected = read_jsonl(FRAGMENTS/"selection.jsonl")
    verify_files(FRAGMENTS, "selection.lock.json")
    lock = verify_files(FRAGMENTS,"run.lock.json")
    require(lock["inputs"]["selection"] == sha256(FRAGMENTS/"selection.lock.json") and lock["pairs"] == len(selected) == 32,
            "ESM3 input lock does not match outputs")
    require(sha256(PLAN/"contact_targets_evaluator_only.jsonl") == load(PLAN/"experiment.lock.json")["files"]["contact_targets_evaluator_only.jsonl"],
            "Original target source changed")
    targets = {(r["question_id"],r["state"]):r for r in read_jsonl(PLAN/"contact_targets_evaluator_only.jsonl")
               if r["pool"] == "main_heldout" and r["condition"] == "coordinates"}
    raw = {r["pair_id"]:r for r in read_jsonl(RELEASE/"contact/manifest.jsonl")}
    old_lock = load(FULL/"encoding.lock.json")["files"]
    original = {r["question_id"]:r for r in read_jsonl(ROOT/"experiments/local_completion_20261108/original_decoded_private.jsonl")}
    boundary = {r["question_id"]:r for r in read_jsonl(BOUNDARY/"decoded_private.jsonl")}
    questions = inputs()
    rows, receipts = [], []
    counts = Counter()
    for item in selected:
        pid = item["pair_id"]
        lo, hi = item["span"]
        name = "pairs/"+pair_key(pid)+".npz"
        anchor = item["cohort"] == "anchor"
        shard = FRAGMENTS/name
        require(all(raw[pid]["raw_states"][s]["sha256"] == item["raw_sha256"][s] for s in ("A","B")), "Original structure identity differs")
        with np.load(shard) as z:
            arrays = {k:z[k] for k in z}
        require(all(arrays["tokens_"+s].shape == (hi-lo+1,) and arrays["decoded_"+s].shape == (hi-lo+1,3,3) for s in ("A","B")),
                "Incorrect fragment output length")
        modes = {"fragment":(arrays,lo)}
        totals = {k:sum(q["pair_id"] == pid and (q["band"] is None) == (k == "original") for q in questions.values())
                  for k in ("original","boundary")}
        receipt = {k:item[k] for k in ("pair_id","cohort","block_id","span","length")}
        receipt.update(queries_whole_pair=totals,queries_in_span={k:len(ids) for k,ids in item["question_ids"].items()})
        if anchor:
            require(sha256(FULL/name) == old_lock[name], "Original full-chain reconstruction changed")
            with np.load(FULL/name) as z:
                full = {k:z[k] for k in z}
            modes["full"] = full,1
            diff = {s:int((arrays["tokens_"+s] != full["tokens_"+s][lo-1:hi]).sum()) for s in ("A","B")}
            receipt.update(positions_compared=(hi-lo+1)*2, token_differences=diff)
        for track, ids in item["question_ids"].items():
            for qid in ids:
                q = questions[qid]
                require(q["pair_id"] == pid and q["block_id"] == item["block_id"] and
                        lo <= min(q["positions"]) <= max(q["positions"]) <= hi, "Wrong fragment routing or off-by-one")
                xs = {m:measurements(z,q["positions"],start) for m,(z,start) in modes.items()}
                ds = [math.dist(*p) for p in q["coordinates"]]
                if track == "original":
                    for i,s in enumerate(("A","B")):
                        t = targets[qid,s]
                        require(abs(ds[i]-t["distance_angstrom"]) < 1e-8 and (ds[i]<8) == (t["answer"]=="contact"),
                                "Original query target mismatch")
                if anchor:
                    ref = ([original[qid][s] for s in ("A","B")] if track == "original" else boundary[qid]["decoded_coordinates"])
                    require(xs["full"] == ref, "Full-chain coordinates differ from last release")
                rows.append(dict(question_id=qid,pair_id=pid,block_id=item["block_id"],cohort=item["cohort"],track=track,positions=q["positions"],
                                 band=q.get("band"),deposited=q["coordinates"],reconstruction=xs))
                counts[item["cohort"],track] += 1
        receipts.append(receipt)
    require(len({r["question_id"] for r in rows}) == len(rows) and all(counts.values()), "Duplicate fragment questions")
    results = score_rows(rows)
    for cohort in ("anchor","expansion"):
        for t in ("boundary","original"):
            print(cohort,t, {k:(v["sum"],v["questions"]) for k,v in results[cohort][t]["all"].items() if k in ("fragment","full")})
    write_jsonl(OUT/"fragment_questions_private.jsonl",rows)
    write_jsonl(OUT/"fragment_coverage.jsonl",receipts)
    dump(OUT/"fragment_summary.json",dict(results=results, run_sha256=sha256(FRAGMENTS/"run.lock.json"),
         design_sha256=sha256(DESIGN), encoder_forwards=lock["encoder_forwards"],decoder_forwards=lock["decoder_forwards"],
         cpu_elapsed_seconds=lock["elapsed_seconds_this_invocation"], numpy=np.__version__,
         expansion_blocks=sorted({r["block_id"] for r in selected if r["cohort"]=="expansion"}),
         anchor_blocks=sorted({r["block_id"] for r in selected if r["cohort"]=="anchor"})))


if __name__ == "__main__":
    main()
