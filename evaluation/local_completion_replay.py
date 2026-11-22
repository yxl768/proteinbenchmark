"""Replay the three numerical diagnostics and the full geometry-control matrix offline."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.probe_controls import fit, predict
from evaluation.offline_representation import require, shuffled_labels, training_weights

DEFAULT = ROOT/"experiments/local_completion_20261108"
REVIEW = ROOT/"review/local_completion_20261108"
BANDS = ("through 2014", "2015-2019", "2020 onwards", "unknown")


def distance(xyz):
    return math.dist(xyz[0], xyz[1])


def aggregate(rows, field, retain=None, view=None):
    per_pair = defaultdict(list)
    per_block = defaultdict(list)
    for r in rows:
        per_pair[r["block_id"],r["pair_id"]].append(r[field])
    for (block, pid), values in sorted(per_pair.items()):
        pair_mean = sum(values)/len(values)
        per_block[block].append(pair_mean)
        if retain is not None:
            retain.append(dict(view=view, method=field, unit="pair", block_id=block, pair_id=pid,
                               questions=len(values), mean=pair_mean))
    groups = []
    for block, vals in sorted(per_block.items()):
        groups.append(sum(vals)/len(vals))
        if retain is not None:
            retain.append(dict(view=view, method=field, unit="block", block_id=block, pairs=len(vals), mean=groups[-1]))
    ci = None
    if len(groups) >= 2:
        rng = np.random.default_rng(20261106)
        sampled = np.array(groups)[rng.integers(0, len(groups), size=(5000,len(groups)))].mean(axis=1)
        ci = np.quantile(sampled, [.025,.975]).tolist()
    n = len(rows)
    return {"questions":n, "pairs":len(per_pair), "blocks":len(groups), "sum":sum((r[field] for r in rows),0),
            "micro":sum(r[field] for r in rows)/n if n else None, "macro":sum(groups)/len(groups) if groups else None,
            "ci95":ci}


def score_native(data, output, units):
    directory = data/"native_probe"
    rows = read_jsonl(directory/"samples.jsonl")
    with np.load(directory/"features.npz") as npz:
        x = {k:npz[k].astype(np.float64) for k in npz}
    require(all(v.shape==(len(rows),64) and np.isfinite(v).all() for v in x.values()), "Invalid probe features")
    train = np.array([r["pool"] == "main_development" for r in rows])
    dev = [r for r in rows if r["pool"] == "main_development"]
    test = [r for r in rows if r["pool"] == "main_heldout"]
    y = np.array([int(distance(r["query_coordinates"])<8) for r in dev])
    weights = training_weights(dev)
    require(abs(weights.sum()-1)<1e-10, "Unnormalized training objective")
    heads = {}
    scores = {}
    for name, source in [("endpoint","endpoint"), ("pooled","pooled"), ("sequence","sequence"), ("shuffled","endpoint"),
                         ("mlp7","endpoint"), ("mlp17","endpoint"), ("mlp27","endpoint")]:
        values = x[source][train]
        mean, scale = values.mean(axis=0), values.std(axis=0)
        scale[scale < 1e-8] = 1
        labels = shuffled_labels(dev,y,7) if name=="shuffled" else y
        seed = int(name[3:]) if name.startswith("mlp") else 7
        head = fit((values-mean)/scale, labels, weights, seed, hidden=32 if name.startswith("mlp") else 0,
                   steps=400, lr=.1)
        heads.update({name+"_"+k:v for k,v in dict(mean=mean,scale=scale,**head).items()})
        scores[name] = predict((x[source][~train]-mean)/scale,head)
        if name=="endpoint":
            scores["wrong_address"] = predict((x["wrong"][~train]-mean)/scale,head)
    scores["mlp_vote"] = (sum(scores[s] for s in ("mlp7","mlp17","mlp27"))>=2).astype(int)
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/"native_heads.npz", **heads)
    # All trained weights and classifier decisions are fixed before computing any test target.
    targets = [int(distance(r["query_coordinates"])<8) for r in test]
    scores["geometry"] = np.array(targets)
    rows_out = [{**{k:r[k] for k in ("question_id","request_id","pair_id","block_id","state","positions")},
                 "expected":targets[i], "predictions":{k:int(v[i]) for k,v in scores.items()}} for i,r in enumerate(test)]
    write_jsonl(output/"native_predictions_private.jsonl", rows_out)
    pairs = defaultdict(dict)
    for r in rows_out:
        require(r["state"] not in pairs[r["question_id"]], "Duplicate native state")
        pairs[r["question_id"]][r["state"]] = r
    qrows = []
    for qid, states in sorted(pairs.items()):
        a,b = states["A"],states["B"]
        r = {k:a[k] for k in ("question_id","pair_id","block_id")}
        r["changed"] = a["expected"] != b["expected"]
        for name in scores:
            r[name] = int(all(v["predictions"][name]==v["expected"] for v in (a,b)))
        for control in ("wrong_address","pooled","shuffled","sequence"):
            r["endpoint_minus_"+control] = r["endpoint"]-r[control]
        qrows.append(r)
    results = {}
    for label, subset in [("all",qrows),("changed",[r for r in qrows if r["changed"]]),
                          ("stable",[r for r in qrows if not r["changed"]])]:
        names = list(scores)+["endpoint_minus_"+v for v in ("wrong_address","pooled","shuffled","sequence")]
        results[label] = {name:aggregate(subset,name,units,"native/"+label) for name in names}
    info = load(directory/"encoding.json")
    return {"development":{"questions":len(dev)//2,"pairs":len({r["pair_id"] for r in dev}),
            "blocks":len({r["block_id"] for r in dev})},"fit_results":results,"encoding":info}


def paired_base(data):
    base = read_jsonl(data/"qa_and_probes_private.jsonl")
    result = {}
    for q in base:
        a,b = q["A"],q["B"]
        d = [distance(state["coordinates"]) for state in (a,b)]
        expected = [int(v<8) for v in d]
        r = {k:q[k] for k in ("question_id","pair_id","block_id")}
        r.update(distances=d, changed=expected[0]!=expected[1])
        for method in a["predictions"]:
            r[method] = int([state["predictions"][method] for state in (a,b)] == expected)
        result[q["question_id"]] = r
    return result


def score_year(data, rows, units):
    sources = {r["pair_id"]:r for r in read_jsonl(data/"boundary/pair_sources.jsonl")}
    def band(d):
        if d is None:
            return "unknown"
        return "through 2014" if d<"2015-01-01" else "2015-2019" if d<"2020-01-01" else "2020 onwards"
    for r in rows:
        source = sources[r["pair_id"]]
        dates = [source["raw_states"][s]["first_public_structure_date"] for s in ("A","B")]
        both_by = max(dates) if all(dates) else None
        require(both_by==source["both_public_by"], "Invalid public date")
        r["band"] = band(both_by)
        r["both_recent"] = bool(all(dates) and min(dates) >= "2020-01-01")
    selections = {"all":rows, **{b:[r for r in rows if r["band"]==b] for b in BANDS},
                  "both states first public since 2020":[r for r in rows if r["both_recent"]]}
    result = {}
    for name, chosen in selections.items():
        result[name]={}
        for label, subset in [("all",chosen),("changed",[r for r in chosen if r["changed"]])]:
            result[name][label] = {k:aggregate(subset,k,units,f"date/{name}/{label}") for k in
                                  ("9B","esm3","dplm2_tokenizer","dplm2_multimodal")}
    return result


def score_tools(data, base):
    counts = defaultdict(Counter)
    valid_conditions = {"coordinates","facts","se3","renumber","anonymized","structure_replaced",
                        "dual","dual_swapped","identical","sequence_only","missing_atom"}
    observations = read_jsonl(data/"geometry_observations.jsonl")
    require({r["question_id"] for r in observations} == set(base) and len(observations)==len(base), "Missing tool question")
    for row in observations:
        da,db = base[row["question_id"]]["distances"]
        require(set(row["conditions"]) == valid_conditions, "Missing conditions")
        for name, states in row["conditions"].items():
            success = True
            if name in ("dual","dual_swapped","identical"):
                expected = {"dual":{"AB":[da,db]}, "dual_swapped":{"BA":[db,da]}, "identical":{"AA":[da,da]}}[name]
            else:
                expected = {"A":[db],"B":[da]} if name=="structure_replaced" else {"A":[da],"B":[db]}
            require(set(states)==set(expected), "Missing or repeated tool state")
            for state, ds in expected.items():
                point = states[state]
                if name in ("sequence_only","missing_atom"):
                    good = point["abstain"] and point["labels"]==[None] and point["distances"]==[None]
                else:
                    truth = ["contact" if d<8 else "no_contact" for d in ds]
                    if len(ds)==2:
                        truth_change = {("contact","contact"):"retained",("no_contact","no_contact"):"absent",
                                        ("no_contact","contact"):"gained",("contact","no_contact"):"lost"}[tuple(truth)]
                        require(truth_change==point["change"], "Wrong dual change")
                        ds = [*ds,ds[1]-ds[0]]
                    good = (not point["abstain"] and truth==point["labels"] and len(ds)==len(point["distances"])
                            and all(abs(x-y)<1e-6 for x,y in zip(point["distances"],ds)))
                counts[name]["responses"]+=1
                counts[name]["response_pass"]+=int(good)
                success &= good
            counts[name]["questions"]+=1
            counts[name]["both_or_dual_pass"]+=int(success)
    return dict(counts)


def score_boundary(data, output, units, base):
    path = data/"boundary"
    questions = read_jsonl(path/"questions_private.jsonl")
    observed = {r["question_id"]:r["decoded_coordinates"] for r in read_jsonl(path/"decoded_private.jsonl")}
    inventory = read_jsonl(path/"inventory.jsonl")
    bands = load(data/"boundary_protocol.json")["margin_bands_angstrom"]
    selected = Counter()
    counts = Counter()
    decoded = []
    for r in questions:
        da, db = map(distance,r["coordinates"])
        gold = [da<8,db<8]
        margin = min(abs(da-8),abs(db-8))
        low,high = bands[r["band"]]
        require(low<=margin<high and r["changed"]==(gold[0]!=gold[1]), "Incorrect boundary selection")
        key = (r["pair_id"],r["band"],r["changed"])
        selected[key]+=1
        counts[r["pool"]]+=1
        if r["question_id"] in observed:
            estimate = list(map(distance,observed[r["question_id"]]))
            pred = [v<8 for v in estimate]
            decoded.append({k:r[k] for k in ("question_id","pair_id","block_id","band","changed","positions")} |
                {"correct":int(pred==gold),"distances":[da,db],"decoded_distances":estimate,
                 "state_misses":sum(x!=y for x,y in zip(pred,gold)), "margin":margin})
    for r in inventory:
        require(selected[r["pair_id"],r["band"],r["changed"]] == r["selected"] == min(4,r["candidates"]),
                "Sampling quota mismatch")
    require(len(observed)==len(decoded) and len(questions)==len({r["question_id"] for r in questions}), "Duplicate or unbound boundary question")
    subsets = {"all":decoded, **{f"{a:g}-{b:g}":[r for r in decoded if r["band"]==i] for i,(a,b) in enumerate(bands)},
               "changed":[r for r in decoded if r["changed"]], "stable":[r for r in decoded if not r["changed"]]}
    write_jsonl(output/"boundary_results_private.jsonl",decoded)
    metrics = {k:aggregate(v,"correct",units,"boundary/"+k) | {"state_errors":sum(r["state_misses"] for r in v)}
               for k,v in subsets.items()}
    original = []
    for r in read_jsonl(data/"original_decoded_private.jsonl"):
        true = base[r["question_id"]]["distances"]
        estimates = [distance(r[s]) for s in ("A","B")]
        original.append({"pair_id":r["pair_id"],"block_id":r["block_id"],"margin":min(abs(d-8) for d in true),
                         "correct":int([d<8 for d in true]==[d<8 for d in estimates])})
    reference = aggregate(original,"correct",units,"original reconstruction")
    reference.update(minimum_margin_angstrom=min(r["margin"] for r in original),
                     questions_with_margin_below_one=sum(r["margin"]<1 for r in original))
    return {"enumerated":{p:sum(r["candidates"] for r in inventory if r["pool"]==p) for p in counts},
            "selected":dict(counts), "selected_by_pool":{p:{"pairs":len({r["pair_id"] for r in questions if r["pool"]==p}),
            "blocks":len({r["block_id"] for r in questions if r["pool"]==p})} for p in counts},
            "original_reconstruction":reference,"reconstruction":metrics}


def replay(data, output):
    if (data/"replay_inputs.lock.json").is_file():
        for name, expected in load(data/"replay_inputs.lock.json")["files"].items():
            require(sha256(data/name)==expected, "Replay input changed: "+name)
    units = []
    native = score_native(data,output,units)
    base = paired_base(data)
    stats = {"native_probe":native,"tools":score_tools(data,base),"date_strata":score_year(data,list(base.values()),units),
             "boundary":score_boundary(data,output,units,base)}
    write_jsonl(output/"pair_and_block_means.jsonl",units)
    dump(output/"summary.json",stats)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DEFAULT)
    p.add_argument("--output",type=Path,default=REVIEW)
    a = p.parse_args()
    replay(a.data,a.output)
