"""Freeze a model-score-independent stratified formal-candidate review sample."""
from collections import defaultdict
import random
import subprocess
import sys
from .io import ROOT,dump,load,read_jsonl,sha256,stamp


def main():
    root=ROOT/"datasets/expanded_v2";split=ROOT/"splits/family_holdout_v2"
    destination=root/"review/stratified_candidate_selection.lock.json"
    if destination.exists():
        selection=load(destination)
        if selection["source_split_lock_sha256"]!=sha256(split/"split.lock.json"): raise ValueError("Split changed")
        if selection["source_manifest_sha256"]!=sha256(root/"data_manifest/pilot_manifest.jsonl"): raise ValueError("Manifest changed")
    else:
        members=[r for r in read_jsonl(split/"split_manifest.jsonl") if r["split"]=="test_candidate" and r["dataset_root"]=="datasets/expanded_v2"]
        reviews={r["pair_id"]:r for r in read_jsonl(root/"review/automated_review.jsonl")}
        strata=defaultdict(list)
        for member in members:
            review=reviews[member["pair_id"]]
            label_mask="+".join(sorted(k for k,v in review["label_counts"].items() if v))
            key=(member["source"],bool(review["warnings"]),label_mask)
            strata[key].append(member["pair_id"])
        rng=random.Random(20261008);selected=[];counts=[]
        for key,values in sorted(strata.items()):
            values=sorted(values);rng.shuffle(values); chosen=values[:2];selected.extend(chosen)
            counts.append({"source":key[0],"has_quality_warnings":key[1],"labels":key[2],"eligible":len(values),"selected":chosen})
        selection={"created_at_utc":stamp(),"seed":20261008,"rule":"two pairs per observed source x warning-presence x label-coverage stratum; no model scores",
            "source_split_lock_sha256":sha256(split/"split.lock.json"),"source_manifest_sha256":sha256(root/"data_manifest/pilot_manifest.jsonl"),
            "selected_pairs":sorted(selected),"strata":counts,"status":"AI/expert review preparation only; no approval or scoring authorization"}
        dump(destination,selection)
    subprocess.run([sys.executable,"-m","conformation_grounding.review","--root",str(root),"--render",
                    "--render-pairs",",".join(selection["selected_pairs"])],check=True)
    print("Prepared",len(selection["selected_pairs"]),"candidate review panels; human approval still pending")

if __name__=="__main__":main()
