"""Transfer frozen Prot2Chat probe heads to new query positions and exhaustively match the wrong-address control."""
from collections import Counter, defaultdict
import hashlib
import math
from zipfile import ZipFile

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.probe_controls import predict
from evaluation.local_completion_replay import aggregate
from evaluation.local_native_probe import endpoint, seq_feature, wrong_positions
from evaluation.offline_representation import RELEASE, require, verify_files


PREV = ROOT / "experiments/local_completion_20261108"
OLD_REVIEW = ROOT / "review/local_completion_20261108"
OUT = ROOT / "review/ai_followup_20261109"
DESIGN = ROOT / "experiments/ai_followup_20261109/protocol.json"
NATIVE = PREV / "native_probe"
METHODS = ("endpoint","wrong_address","pooled","sequence","shuffled","mlp7","mlp17","mlp27","mlp_vote")


def read_heads():
    path = OLD_REVIEW/"native_heads.npz"
    archive = ROOT/"deliverables/local_completion_20261108.zip"
    require(sha256(archive) == load(OLD_REVIEW/"package_receipt.json")["sha256"], "Fitted-head archive changed")
    with ZipFile(archive) as z:
        require(hashlib.sha256(z.read(path.relative_to(ROOT).as_posix())).hexdigest() == sha256(path), "Probe weights changed")
    with np.load(path) as z:
        return {name:{k[len(name)+1:]:z[k] for k in z if k.startswith(name+"_")}
                for name in ("endpoint","pooled","sequence","shuffled","mlp7","mlp17","mlp27")}


def call(head, feature):
    return predict((np.asarray(feature, dtype=np.float64) - head["mean"]) / head["scale"], head)


def projected_state(native, sequence):
    body = ROOT/native["pdb_path"]
    digest = native["pdb_sha256"]
    require(sha256(body) == digest, "QA PDB changed")
    file = NATIVE/"cache"/(digest+".npz")
    tag = load(file.with_suffix(".json"))
    require(tag["pdb_sha256"] == digest and tag["sha256"] == sha256(file), "Residue projection shard changed")
    with np.load(file) as z:
        h = z["residue_projection"]
    require(h.shape == (len(sequence),32) and list(tag["shape"]) == [len(sequence),1152] and np.isfinite(h).all(),
            "Feature length or shape mismatch")
    ca = {int(line[22:26]):tuple(float(line[j:j+8]) for j in (30,38,46))
          for line in body.read_text(encoding="ascii").splitlines() if line.startswith("ATOM") and line[12:16].strip() == "CA"}
    require(set(ca) == set(range(1,len(sequence)+1)), "PDB residue order changed")
    return h, ca


def candidate_indices(p, q, n):
    i, j = sorted((p,q))
    gap = j - i
    left = np.arange(n-gap)
    right = left + gap
    keep = (left!=i) & (left!=j) & (right!=i) & (right!=j)
    return left[keep], right[keep]


def score_question(question, sequence, features, heads):
    p, q = question["positions"]
    i, j = p-1, q-1
    d = [math.dist(*xyz) for xyz in question["coordinates"]]
    left, right = candidate_indices(i, j, len(sequence))
    alternative = []
    preds = defaultdict(list)
    pdb_d = []
    max_rounding = 0.
    for idx, state in enumerate(("A","B")):
        h, ca = features[state]
        points = [ca[p],ca[q]]
        max_rounding = max(max_rounding, float(np.max(np.abs(np.asarray(points)-question["coordinates"][idx]))))
        pdb_d.append(math.dist(*points))
        pair = endpoint(h,i,j)
        x = dict(endpoint=pair, wrong_address=endpoint(h,*wrong_positions(i,j,len(h))),
                 pooled=np.concatenate((h.mean(axis=0),h.std(axis=0))), sequence=seq_feature(sequence,i,j))
        for name in METHODS[:-1]:
            head_name = "endpoint" if name == "wrong_address" else name
            value = x.get(name,pair)
            preds[name].append(int(call(heads[head_name],value)))
        preds["mlp_vote"].append(int(sum(preds[k][-1] for k in ("mlp7","mlp17","mlp27"))>=2))
        a, b = h[left], h[right]
        vec = np.concatenate((np.abs(a-b), a*b), axis=1)
        alternative.append(call(heads["endpoint"],vec))
    require(max_rounding <= .000501, "Deposited endpoints disagree with the actual QA PDB")
    counts = np.bincount(2*alternative[0]+alternative[1], minlength=4)
    require(int(counts.sum()) == len(left), "Alternative addresses missing")
    return {k:question[k] for k in ("cohort","question_id","pair_id","block_id","positions","band")} | dict(
        coordinates=question["coordinates"], distances=d, actual_pdb_distances=pdb_d, max_coordinate_rounding=max_rounding,
        predictions=dict(preds), exact_gap_alternatives=len(left), alternative_counts_00_01_10_11=counts.tolist())


def cohorts():
    rows = read_jsonl(NATIVE/"samples.jsonl")
    test = [r for r in rows if r["pool"] == "main_heldout"]
    groups = defaultdict(dict)
    for r in test:
        groups[r["question_id"]][r["state"]] = r
    selected = []
    for qid, states in groups.items():
        a,b = states["A"],states["B"]
        require(all(a[k] == b[k] for k in ("pair_id","block_id","positions")), "Original query identity mismatch")
        selected.append(dict(cohort="original", question_id=qid, pair_id=a["pair_id"], block_id=a["block_id"],
                             positions=a["positions"], coordinates=[a["query_coordinates"],b["query_coordinates"]], band=None))
    pids = {r["pair_id"] for r in test}
    new = [r for r in read_jsonl(PREV/"boundary/questions_private.jsonl") if r["pool"]=="main_heldout" and r["pair_id"] in pids]
    previous = {r["question_id"] for r in read_jsonl(PREV/"boundary/decoded_private.jsonl")}
    require(len(selected) == 146 and len(new) == 430 and len(pids) == 16 and {r["question_id"] for r in new} == previous,
            "Wrong transfer cohort")
    require(not ({(r["pair_id"],tuple(sorted(r["positions"]))) for r in selected} &
                 {(r["pair_id"],tuple(sorted(r["positions"]))) for r in new}), "An original query was reused")
    selected.extend(dict(r,cohort="boundary") for r in new)
    return sorted(selected,key=lambda r:(r["pair_id"],r["cohort"],r["question_id"])), test


def summarize(rows):
    views = {}
    for cohort in ("original","boundary"):
        subset = []
        for raw in rows:
            if raw["cohort"] != cohort:
                continue
            expected = [int(v<8) for v in raw["distances"]]
            n = raw["exact_gap_alternatives"]
            r = {k:raw[k] for k in ("pair_id","block_id","question_id","band")}
            r["changed"] = expected[0] != expected[1]
            for method, ab in raw["predictions"].items():
                r[method] = int(ab == expected)
            count = raw["alternative_counts_00_01_10_11"][2*expected[0]+expected[1]]
            r["matched_gap"] = count/n if n else None
            r["endpoint_minus_matched"] = r["endpoint"] - r["matched_gap"] if n else None
            r["endpoint_minus_cyclic"] = r["endpoint"] - r["wrong_address"]
            subset.append(r)
        views[cohort] = {}
        subsets = {"all":subset,"changed":[r for r in subset if r["changed"]],"stable":[r for r in subset if not r["changed"]]}
        if cohort == "boundary":
            subsets.update({f"band_{b}":[r for r in subset if r["band"] == b] for b in range(4)})
        for name, selected in subsets.items():
            views[cohort][name] = {}
            for method in (*METHODS, "matched_gap","endpoint_minus_matched","endpoint_minus_cyclic"):
                eligible = [r for r in selected if r[method] is not None]
                views[cohort][name][method] = aggregate(eligible,method)
    return views


def main():
    verify_files(PREV/"boundary", "selection.lock.json")
    encoding = load(NATIVE/"encoding.json")
    require(encoding["files"]["samples.jsonl"] == sha256(NATIVE/"samples.jsonl"), "Native sample source changed")
    heads = read_heads()
    selected, test = cohorts()
    pids = {r["pair_id"] for r in selected}
    released = {r["pair_id"]:r["sequence"] for r in read_jsonl(RELEASE/"contact/manifest.jsonl") if r["pair_id"] in pids}
    transports = {}
    for r in read_jsonl(ROOT/"experiments/native_extension_20261027/requests.jsonl"):
        if r["pool"] == "main_heldout" and r["condition"] == "native_structure" and r["pair_id"] in pids:
            tr = {k:r["transport"][k] for k in ("pdb_path","pdb_sha256")}
            require(transports.setdefault((r["pair_id"],r["state"]),tr) == tr, "Multiple PDBs for native state")
    for r in test:
        require(transports[r["pair_id"],r["state"]]["pdb_sha256"] == r["pdb_sha256"] and
                r["span"] == [1,len(released[r["pair_id"]])], "Wrong native input or residue indexing")
    require(len(transports) == 32, "Unexpected native coverage")
    state = {pid:{s:projected_state(transports[pid,s],released[pid]) for s in ("A","B")} for pid in sorted(pids)}
    rows = [score_question(r,released[r["pair_id"]],state[r["pair_id"]],heads) for r in selected]
    old = {(r["question_id"],r["state"]):r for r in read_jsonl(OLD_REVIEW/"native_predictions_private.jsonl")}
    for r in rows:
        if r["cohort"] == "original":
            for idx,s in enumerate(("A","B")):
                baseline = old[r["question_id"],s]
                require(all(ab[idx] == baseline["predictions"][m] for m,ab in r["predictions"].items()) and
                        baseline["expected"] == int(r["distances"][idx]<8), "Original probe replication failed")
    counts = Counter(r["cohort"] for r in rows)
    stats = summarize(rows)
    require(stats["original"]["all"]["endpoint"]["sum"] == 54 and stats["original"]["all"]["wrong_address"]["sum"] == 42,
            "Old probe totals changed")
    record = {}
    for kind in counts:
        units = [r for r in rows if r["cohort"] == kind]
        slots = [r["exact_gap_alternatives"] for r in units]
        record[kind] = dict(questions=len(units), alternative_pairs_total=sum(slots), range_per_question=[min(slots),max(slots)],
              questions_without_alternative=slots.count(0), max_coordinate_rounding=max(r["max_coordinate_rounding"] for r in units),
              pdb_rounding_label_flips=sum((d<8)!=(e<8) for r in units for d,e in zip(r["distances"],r["actual_pdb_distances"])))
    write_jsonl(OUT/"probe_questions_private.jsonl", rows)
    dump(OUT/"probe_sources.json", {"heads_sha256":sha256(OLD_REVIEW/"native_heads.npz"), "design_sha256":sha256(DESIGN),
         "transport":[dict(pair_id=pid,state=s,sequence=released[pid],projection_sha256=sha256(NATIVE/"cache"/(v["pdb_sha256"]+".npz")),**v)
                      for (pid,s),v in sorted(transports.items())]})
    dump(OUT/"probe_summary.json", {"results":stats,"coverage":record,"original_state_predictions_replicated":len(old)*len(METHODS)})
    print(record)
    for k in stats:
        print(k, {m:stats[k]["all"][m]["macro"] for m in ("endpoint","wrong_address","matched_gap","endpoint_minus_matched")})


if __name__ == "__main__":
    main()
