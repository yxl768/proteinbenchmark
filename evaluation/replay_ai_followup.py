"""Independent NumPy-only verification of the compact AI follow-up package or populated repository."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


EXP = Path("experiments/ai_followup_20261109")
REV = Path("review/ai_followup_20261109")
OLD = Path("review/local_completion_20261108")
NATIVE = Path("experiments/local_completion_20261108/native_probe")
FULL = Path("experiments/local_followup_20261107/esm3_reconstruction/pairs")
QWEN = {"9B":Path("review/formal_heldout_scored_20261029/runs/qwen35_9b_heldout_coordinates_20261027/responses.jsonl"),
        "27B":Path("review/missing_runs_20261107/strong_heldout/runs/qwen35_27b_heldout_diagnostic/responses.jsonl")}
CPU = Path("review/prot2chat_diagnostics_20261108/cpu/responses.jsonl")


def check(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label(d):
    return "contact" if d < 8 else "no_contact"


def pair_stat(rows, field, reference):
    proteins = defaultdict(list)
    for r in rows:
        if r[field] is not None:
            proteins[r["block_id"],r["pair_id"]].append(r[field])
    blocks = defaultdict(list)
    for (block,_), xs in sorted(proteins.items()):
        blocks[block].append(float(np.mean(xs)))
    scores = np.array([np.mean(v) for v in blocks.values()])
    values = [v for xs in proteins.values() for v in xs]
    check((len(values),len(proteins),len(scores)) == tuple(reference[k] for k in ("questions","pairs","blocks")), field+" denominator")
    if values:
        np.testing.assert_allclose([sum(values),np.mean(values),scores.mean()],
                  [reference[k] for k in ("sum","micro","macro")], rtol=0,atol=1e-8)
    if len(scores) > 1:
        rng = np.random.default_rng(20261106)
        boot = scores[rng.integers(len(scores), size=(5000,len(scores)))].mean(axis=1)
        np.testing.assert_allclose(np.percentile(boot, [2.5,97.5]), reference["ci95"], rtol=0,atol=1e-10)


def slice_rows(data,view):
    if view == "all":
        return data
    if view.startswith("band_"):
        return [r for r in data if r["band"] == int(view[5:])]
    return [r for r in data if r["changed"] == (view=="changed")]


def parse(text):
    if not isinstance(text,str):
        return None
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[-1].strip() != "```":
            return None
        text = "\n".join(lines[1:-1])
    try:
        result = json.loads(text)
    except ValueError:
        return None
    return result if isinstance(result,dict) else None


def verify_review(root):
    obj = read(root/REV/"ai_review.json")
    verdict = read(root/EXP/"anonymous_judgments.json")
    seal = read(root/REV/"commit_before_reveal.json")
    form = root/OLD/"human_review_blind.md"
    check(sha(form)==seal["form_sha256"] and sha(root/EXP/"anonymous_judgments.json")==seal["judgments_sha256"],"Review seal")
    blocks = dict(re.findall(r"## (R\d+)\s+(.*?)(?=\n## |\Z)",form.read_text(encoding="utf-8"),re.S))
    keys = read(root/OLD/"human_review_key_private.json")
    wins = Counter()
    for r in obj["cases"]:
        key = r["case"]
        q = keys[key]
        anon = verdict["decisions"][key]
        check(q["question_id"]==r["question_id"] and q["assignments"][anon["winner"]]==r["winner"],"AI reveal")
        good = {m:[] for m in QWEN}
        ev = {m:[] for m in QWEN}
        for s,x,y in re.findall(r"\| ([AB]) \| [^|]+ \| \(([^)]+)\) \| \(([^)]+)\)",blocks[key].split("<details>")[0]):
            st = r["states"][s]
            pts = [[float(v) for v in t.split(",")] for t in (x,y)]
            d = math.dist(*pts)
            check(pts==st["coordinates"] and abs(d-st["distance_angstrom"])<1e-9 and
                  anon[s]==st["label"]==q["gold"][s]==label(d),"Anonymous coordinate verdict")
            for m,response in st["responses"].items():
                p = parse(response["raw_text"])
                ok = p["answer"]==label(d)
                distance = p["evidence"]["distance_angstrom"]
                evidence = ok and label(distance)==p["answer"] and abs(distance-d)<=.5 and sorted(p["evidence"]["atom_pair"])==sorted(
                        f"chain_1:{pos}:CA" for pos in st["positions"])
                good[m].append(ok)
                ev[m].append(evidence)
        check(all(len(v)==2 for v in good.values()) and [m for m in QWEN if all(good[m])]==[r["winner"]],"Anonymous winner")
        check(all(all(ev[m])==r["paired"][m]["evidence_correct"] for m in QWEN),"Review evidence rule")
        wins[r["winner"]] += 1
    check(dict(wins)==obj["summary"]["classification_pair_wins"] and len(obj["cases"])==6,"Review totals")
    return len(obj["cases"])


def verify_qwen(root):
    tab = read(root/REV/"qwen_summary.json")
    observed = {(r["model"],r["request_id"]):r for r in records(root/REV/"qwen_states_private.jsonl")}
    model_ids, pairs = {}, defaultdict(dict)
    for m,path in QWEN.items():
        check(sha(root/path)==tab["raw_response_sha256"][m],"Archived Qwen hash")
        raw = records(root/path)
        model_ids[m] = {r["request_id"] for r in raw}
        for source in raw:
            r = observed[m,source["request_id"]]
            p = parse(source["raw_response"])
            check(p==source["prediction"],"Archived Qwen parser")
            d = math.dist(*r["query_coordinates"])
            truth = label(d)
            check(truth==r["truth"] and abs(d-r["deposited_distance"])<1e-8,"Qwen true distance")
            valid = (p is not None and p.get("abstain") is False and type(p.get("confidence")) in (int,float) and
                     0<=p["confidence"]<=1 and p.get("answer") in ("contact","no_contact"))
            e = p.get("evidence") if valid else None
            e = e if isinstance(e,dict) else {}
            value = e.get("distance_angstrom")
            atoms = e.get("atom_pair")
            ids = sorted("chain_1:"+str(k)+":CA" for k in r["positions"])
            usable = (isinstance(atoms,list) and sorted(atoms)==ids and type(value) in (int,float) and math.isfinite(value) and value>=0)
            implied = label(value) if usable else None
            explicit = p["answer"] if valid else None
            evidence = usable and explicit==truth==implied and abs(d-value)<=.5
            check((explicit,implied,explicit==truth,implied==truth,evidence)==(r["answer"],r["implied"],r["explicit_correct"],
                  r["implied_correct"],r["evidence_correct"]),"Qwen state correctness")
            pairs[m,r["question_id"]][r["state"]] = r
    for view,m in (("matched_9B","9B"),("matched_27B","27B"),("full_9B","9B")):
        allowed = model_ids["27B"] if view.startswith("matched") else model_ids["9B"]
        rows = []
        for (model,_),states in pairs.items():
            if model!=m or states["A"]["request_id"] not in allowed:
                continue
            a,b = states["A"],states["B"]
            check(b["request_id"] in allowed,"Unmatched Qwen state")
            r = dict(pair_id=a["pair_id"],block_id=a["block_id"],changed=a["truth"]!=b["truth"])
            for k in ("implied_correct","explicit_correct","evidence_correct"):
                r[k] = int(a[k] and b[k])
            r["difference"] = r["implied_correct"]-r["explicit_correct"]
            r["contradictions"] = sum(st["implied"] is not None and st["answer"]!=st["implied"] for st in (a,b))
            r["usable"] = sum(st["implied"] is not None for st in (a,b))
            rows.append(r)
        for name,metrics in tab["results"][view].items():
            sub = slice_rows(rows,name)
            for k in ("implied_correct","explicit_correct","evidence_correct","difference"):
                pair_stat(sub,k,metrics[k])
            check([sum(r["difference"]==v for r in sub) for v in (1,-1)]==[metrics["newly_correct"],metrics["newly_wrong"]]
                  and sum(r["contradictions"] for r in sub)==metrics["states_contradictory"] and
                  sum(r["usable"] for r in sub)==metrics["states_with_usable_distances"],"Qwen contradictory evidence counts")
    return len(observed)


def verify_probe(root):
    src = read(root/REV/"probe_sources.json")
    heads_file = root/OLD/"native_heads.npz"
    check(sha(heads_file)==src["heads_sha256"],"Archived probe head hash")
    with np.load(heads_file) as z:
        params = {k:z[k] for k in z}
    def predict(name,x):
        val = (x-params[name+"_mean"])/params[name+"_scale"]
        if name+"_w1" in params:
            val = np.tanh(val@params[name+"_w1"]+params[name+"_b1"])
        return (val@params[name+"_w2"]+params[name+"_b2"]>=0).astype(int)
    cache,seq,pdbs = {},{},{}
    for t in src["transport"]:
        file=root/NATIVE/"cache"/(t["pdb_sha256"]+".npz")
        pdb=root/t["pdb_path"]
        check(sha(file)==t["projection_sha256"] and sha(pdb)==t["pdb_sha256"],"Native input or projection changed")
        with np.load(file) as z:
            cache[t["pair_id"],t["state"]]=z["residue_projection"]
        seq[t["pair_id"]] = t["sequence"]
        pdbs[t["pair_id"],t["state"]]={int(line[22:26]):[float(line[j:j+8]) for j in (30,38,46)]
                for line in pdb.read_text(encoding="ascii").splitlines() if line.startswith("ATOM") and line[12:16].strip()=="CA"}
    tables = defaultdict(list)
    coverage=defaultdict(list)
    for r in records(root/REV/"probe_questions_private.jsonl"):
        pid = r["pair_id"]
        i,j = [v-1 for v in r["positions"]]
        n = len(seq[pid])
        expected = [int(math.dist(*xyz)<8) for xyz in r["coordinates"]]
        left = [k for k in range(n-abs(j-i)) if not {k,k+abs(j-i)} & {i,j}]
        starts = np.array(left,dtype=int)
        ends = starts+abs(j-i)
        alternatives = []
        for index,s in enumerate(("A","B")):
            h=cache[pid,s]
            aa = "ARNDCQEGHILKMFPSTWYV"
            sq = np.zeros(64)
            sq[:3]=[(i+1)/n,(j+1)/n,(j-i)/n]
            sq[3+aa.index(seq[pid][i])]=sq[23+aa.index(seq[pid][j])]=1
            offset=n//2
            if {(i+offset)%n,(j+offset)%n}=={i,j}:
                offset+=1
            def feature(a,b):
                return np.concatenate((abs(h[a]-h[b]),h[a]*h[b]),axis=-1)
            for k,ab in r["predictions"].items():
                if k=="mlp_vote":
                    pred = sum(r["predictions"][name][index] for name in ("mlp7","mlp17","mlp27"))>=2
                elif k=="wrong_address":
                    pred = predict("endpoint",feature((i+offset)%n,(j+offset)%n))
                else:
                    x = np.r_[h.mean(0),h.std(0)] if k=="pooled" else sq if k=="sequence" else feature(i,j)
                    pred = predict(k,x)
                check(int(pred)==ab[index],"Probe head prediction "+k)
            alternatives.append(predict("endpoint",feature(starts,ends)))
            ca=pdbs[pid,s]
            check(abs(math.dist(ca[i+1],ca[j+1])-r["actual_pdb_distances"][index])<1e-10 and
                  int(r["actual_pdb_distances"][index]<8)==expected[index],"PDB input distance")
        totals=np.bincount(2*alternatives[0]+alternatives[1],minlength=4).tolist()
        check(totals==r["alternative_counts_00_01_10_11"] and sum(totals)==len(left)==r["exact_gap_alternatives"],"Exact-gap control")
        row={k:r[k] for k in ("pair_id","block_id","band")}
        row["changed"]=expected[0]!=expected[1]
        row.update({k:int(v==expected) for k,v in r["predictions"].items()})
        row["matched_gap"]=totals[expected[0]*2+expected[1]]/len(left) if left else None
        row["endpoint_minus_matched"]=row["endpoint"]-row["matched_gap"] if left else None
        row["endpoint_minus_cyclic"]=row["endpoint"]-row["wrong_address"]
        tables[r["cohort"]].append(row)
        coverage[r["cohort"]].append(len(left))
    ref=read(root/REV/"probe_summary.json")
    for cohort,views in ref["results"].items():
        for view,fields in views.items():
            sub=slice_rows(tables[cohort],view)
            for k,val in fields.items():
                pair_stat(sub,k,val)
        check(sum(coverage[cohort])==ref["coverage"][cohort]["alternative_pairs_total"],"Alternative pool size")
    return {k:len(v) for k,v in tables.items()}


def verify_esm3(root):
    folder=root/EXP/"fragments"
    selected=records(folder/"selection.jsonl")
    allowed={(q,typ):p for p in selected for typ,ids in p["question_ids"].items() for q in ids}
    seen=set()
    cache={}
    for p in selected:
        pid=p["pair_id"]
        name=hashlib.sha256(pid.encode()).hexdigest()[:20]+".npz"
        for mode,file,start in [("fragment",folder/"pairs"/name,p["span"][0]),("full",root/FULL/name,1)]:
            if mode=="full" and p["cohort"]!="anchor":
                continue
            with np.load(file) as z:
                cache[pid,mode]=({s:z["decoded_"+s] for s in ("A","B")},start)
    tables=defaultdict(list)
    for r in records(root/REV/"fragment_questions_private.jsonl"):
        ident=(r["question_id"],r["track"])
        p=allowed[ident]
        check(ident not in seen and (p["pair_id"],p["cohort"])==(r["pair_id"],r["cohort"]),"Fragment sample")
        seen.add(ident)
        d=[math.dist(*xyz) for xyz in r["deposited"]]
        truth=[v<8 for v in d]
        row=dict(pair_id=r["pair_id"],block_id=r["block_id"],changed=truth[0]!=truth[1],band=r["band"])
        for mode,xs in r["reconstruction"].items():
            atoms,start=cache[p["pair_id"],mode]
            idx=np.array(r["positions"])-start
            coord=[atoms[s][idx,1].astype(float).tolist() for s in ("A","B")]
            check(coord==xs,"Fragment endpoint mapping")
            ds=[math.dist(*pair) for pair in coord]
            row[mode]=int([x<8 for x in ds]==truth)
            row[mode+"_distance_mae"]=sum(abs(x-y) for x,y in zip(d,ds))/2
        if p["cohort"]=="anchor":
            row["fragment_minus_full"]=row["fragment"]-row["full"]
            row.update(fragment_only=int(row["fragment_minus_full"]==1),full_only=int(row["fragment_minus_full"]==-1))
        tables[r["cohort"],r["track"]].append(row)
    check(seen==set(allowed),"Missing ESM3 question")
    ref=read(root/REV/"fragment_summary.json")
    for c,tracks in ref["results"].items():
        for t,views in tracks.items():
            for v,metrics in views.items():
                sub=slice_rows(tables[c,t],v)
                for k,val in metrics.items():
                    pair_stat(sub,k,val)
    return len(seen)


def verify_choice(root, directory):
    val=read(directory/"choice_validation.json")
    controls={r["id"]:r["trace"]["output_ids"] for r in records(root/CPU)}
    check(val["passed"] and all(r["actual"]==r["expected"]==controls[r["control"]] for r in val["controls"]),"Greedy replication")
    design=read(root/EXP/"choice_inputs.json")["inputs"]
    ref=read(directory/"choice_summary.json")
    items={r["question_id"]:r for r in ref["questions"]}
    data=records(directory/"choice_logits.jsonl")
    odds={}
    for r in data:
        for mode in ("next","after_bos"):
            m=r[mode]
            logits=m["option_logits"]
            check(all(set(map(int,logits[k]))==set(design["options"][k]) for k in ("A","B")),"Letter token IDs")
            a,b=[np.logaddexp.reduce(list(logits[k].values())) for k in ("A","B")]
            np.testing.assert_allclose([a-b,np.exp(np.logaddexp(a,b)-m["log_partition"])],[m["log_odds_A_over_B"],m["option_mass"]],rtol=0,atol=1e-10)
            odds[r["question_id"],r["state"],r["form"],mode,r["order"]]=a-b
    for form in ("native","text_only"):
        for mode in ("next","after_bos"):
            wins=0
            total_states=0
            for qid,q in items.items():
                correct=[]
                for s,st in q["states"].items():
                    prefix=(qid,s,form,mode)
                    value=(odds[prefix+("contact_first",)]-odds[prefix+("contact_second",)])/2
                    y=None if value==0 else "contact" if value>0 else "no_contact"
                    check(y==st["decisions"][form][mode]["label"] and abs(value-st["decisions"][form][mode]["corrected_contact_log_odds"])<1e-9,"Counterbalanced choice")
                    correct.append(y==label(math.dist(*st["coordinates"])))
                wins+=all(correct)
                total_states+=sum(correct)
            check(wins==ref["correct_pairs"][form][mode] and total_states==ref["correct_states"][form][mode],"Choice totals")
    return sum(r["matches"] for r in val["controls"]),items


def main(root):
    index=root/"files.sha256.json"
    if index.exists():
        for name,expected in read(index).items():
            check(sha(root/name)==expected,"Package file hash: "+name)
    tokens,primary=verify_choice(root,root/REV)
    repeat_tokens,repeated=verify_choice(root,root/REV/"choice_threads4")
    precision=read(root/REV/"choice_precision.json")
    diffs=[]
    for r in precision["recomparisons"]:
        def decision(items):
            return items[r["question_id"]]["states"][r["state"]]["decisions"][r["form"]][r["position"]]
        a,b=decision(primary),decision(repeated)
        check(a["corrected_contact_log_odds"]==r["primary"] and b["corrected_contact_log_odds"]==r["repeat"] and
              (a["label"]!=b["label"])==r["label_changed"],"Precision check")
        diffs.append(abs(r["primary"]-r["repeat"]))
    check(len(diffs)==precision["matched_decisions"]==16 and max(diffs)==precision["max_absolute_log_odds_difference"]
          and sum(r["label_changed"] for r in precision["recomparisons"])==precision["changed"],"Repeat totals")
    result={"ai_cases":verify_review(root),"qwen_raw_responses":verify_qwen(root),"probe_questions":verify_probe(root),
            "esm3_fragment_questions":verify_esm3(root),"archived_greedy_tokens_per_run":[tokens,repeat_tokens],
            "changed_decisions_across_cpu_threads":precision["changed"]}
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
