"""Cross-check saved heads, feature routing and the original 146 reconstruction cases."""
from collections import Counter, defaultdict
from pathlib import Path
import math

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.heldout_representations_20261106 import pair_key
from evaluation.offline_representation import PLAN, require, verify_files

DATA=ROOT/"experiments/local_completion_20261108"
REVIEW=ROOT/"review/local_completion_20261108"
PREVIOUS=ROOT/"experiments/local_followup_20261107/esm3_reconstruction"


def audit():
    native = DATA/"native_probe"
    for file,digest in load(native/"encoding.json")["files"].items():
        require(sha256(native/file)==digest, "Native feature lock changed")
    rows=read_jsonl(native/"samples.jsonl")
    targets={r["request_id"]:r for r in read_jsonl(PLAN/"contact_targets_evaluator_only.jsonl") if r["condition"]=="coordinates"}
    cache = {}
    for rid in {r["pdb_sha256"] for r in rows}:
        file=native/"cache"/(rid+".npz")
        record=load(file.with_suffix(".json"))
        require(record["pdb_sha256"]==rid and sha256(file)==record["sha256"],"Invalid native cache")
        with np.load(file) as f:
            cache[rid]=f["residue_projection"]
    saved={r["request_id"]:r for r in read_jsonl(REVIEW/"native_predictions_private.jsonl")}
    require(set(saved)=={r["request_id"] for r in rows if r["pool"]=="main_heldout"}, "Wrong prediction cohort")
    checked=0
    with np.load(native/"features.npz") as feats, np.load(REVIEW/"native_heads.npz") as heads:
        for n,r in enumerate(rows):
            t=targets[r["request_id"]]
            d=math.dist(*r["query_coordinates"])
            require(all(t[k]==r[k] for k in ("pair_id","question_id","pool","state","prompt_sha256"))
                    and abs(d-t["distance_angstrom"])<1e-8 and (d<8)==(t["answer"]=="contact"), "Wrong training/test target")
            a,b=[k-r["span"][0] for k in r["positions"]]
            h=cache[r["pdb_sha256"]]
            require(np.array_equal(feats["endpoint"][n],np.r_[np.abs(h[a]-h[b]),h[a]*h[b]]),"Index readback failed")
            k=len(h)//2
            alt=lambda off:[(v+off)%len(h) for v in (a,b)]
            wrong=alt(k) if sorted(alt(k))!=sorted((a,b)) else alt(k+1)
            u,v=h[wrong]
            require(np.array_equal(feats["wrong"][n],np.r_[np.abs(u-v),u*v]),"Wrong-address readback failed")
            require(np.allclose(feats["pooled"][n],np.r_[h.mean(0),h.std(0)],rtol=0,atol=1e-6),"Bad chain pooling")
            if r["request_id"] not in saved:
                continue
            labels=saved[r["request_id"]]["predictions"]
            for tag,source in (("endpoint","endpoint"),("wrong_address","wrong"),("pooled","pooled"),
                  ("sequence","sequence"),("shuffled","endpoint"),("mlp7","endpoint"),("mlp17","endpoint"),("mlp27","endpoint")):
                name="endpoint" if tag=="wrong_address" else tag
                x=(feats[source][n].astype(float)-heads[name+"_mean"])/heads[name+"_scale"]
                if name.startswith("mlp"):
                    x=np.tanh(np.einsum("d,dh->h",x,heads[name+"_w1"])+heads[name+"_b1"])
                p=int((np.dot(x,heads[name+"_w2"])+heads[name+"_b2"])>=0)
                require(p==labels[tag], "Independent pointwise probe evaluation differs")
                checked+=1
            require(labels["mlp_vote"]==int(sum(labels[t] for t in ("mlp7","mlp17","mlp27"))>=2), "Bad vote")
    verify_files(PREVIOUS,"encoding.lock.json")
    ref={r["question_id"]:r for r in read_jsonl(PREVIOUS/"scored/questions_private.jsonl") if r["eligible"]}
    originals=defaultdict(dict)
    for r in rows:
        if r["pool"]!="main_heldout": continue
        q=r["question_id"]
        p,s=r["pair_id"],r["state"]
        with np.load(PREVIOUS/"pairs"/(pair_key(p)+".npz")) as pack:
            xyz=pack["decoded_"+s][np.array(r["positions"])-1,1].astype(float).tolist()
        obs=ref[q]["states"][s]
        require(abs(math.dist(*xyz)-obs["decoded"])<1e-10 and abs(math.dist(*r["query_coordinates"])-obs["original"])<1e-8,
                "Original decoder result differs")
        entry=originals[q]
        entry.update(question_id=q,pair_id=p,block_id=r["block_id"])
        entry[s]=xyz
    require(set(ref)==set(originals) and len(originals)==146,"Incorrect native/decoder overlap")
    require(read_jsonl(DATA/"original_decoded_private.jsonl")==[originals[k] for k in sorted(originals)],
            "Original endpoint coordinates disagree with the replay set")
    require(set(ref).isdisjoint({r["question_id"] for r in read_jsonl(DATA/"boundary/questions_private.jsonl")}),"Repeated IDs")
    metrics=load(REVIEW/"summary.json")
    prior=load(ROOT/"experiments/heldout_representations_20261106/scored/summary.json")["metrics_by_run"]
    date=metrics["date_strata"]["all"]["all"]
    for name in ("esm3","dplm2_tokenizer","dplm2_multimodal"):
        require(abs(date[name]["macro"]-prior[name+"_h0_s7"]["all"]["mean"])<1e-10, "Original full-pool macro differs")
    frozen_nine=load(ROOT/"review/formal_heldout_scored_20261029/scored/qwen35_9b_heldout_coordinates_20261027/metrics.json")
    require(abs(date["9B"]["macro"]-frozen_nine["results"]["contact/coordinates"]["pair_acc_macro_group"])<1e-10,
            "9B full-pool frozen macro differs")
    dump(REVIEW/"probe_and_score_audit.json", {"native_state_labels_checked":len(rows),"real_structure_feature_shards":len(cache),
         "native_state_predictions_recomputed":checked,"ensemble_state_votes":len(saved),
         "full_pool_readouts_checked":len(date),"original_decoded_endpoint_observations":len(originals)*4,
         "primary_sources":{"native_output":sha256(native/"encoding.json"),"reconstruction_lock":sha256(PREVIOUS/"encoding.lock.json"),
                            "qa":sha256(ROOT/"review/missing_runs_20261107/heldout_summary.json")}})


if __name__=="__main__":
    audit()
