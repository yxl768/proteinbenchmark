"""Freeze family-partitioned candidate inputs without authorizing formal scoring."""
from collections import Counter
from .io import ROOT,dump,load,read_jsonl,sha256,stamp,write_jsonl

def main():
    directory=ROOT/"experiments/holdout_candidate_v2"
    if (directory/"request_set.lock.json").exists(): raise SystemExit("Holdout candidate inputs already frozen")
    split=ROOT/"splits/family_holdout_v2"
    source=ROOT/"datasets/expanded_v2"
    members=[r for r in read_jsonl(split/"split_manifest.jsonl") if r["split"]=="test_candidate"]
    accepted={r["pair_id"]:r["family_component_id"] for r in members}
    rows=read_jsonl(source/"questions/pilot_requests.jsonl")
    targets={r["request_id"]:r for r in read_jsonl(source/"labels_private/request_targets.jsonl")}
    selected=[];expected=[]
    for row in rows:
        if row["pair_id"] not in accepted: continue
        family=accepted[row["pair_id"]]
        selected.append({**row,"family_component_id":family})
        expected.append({**targets[row["request_id"]],"family_component_id":family})
    rp,tp=directory/"requests.jsonl",directory/"targets_private.jsonl"
    write_jsonl(rp,selected);write_jsonl(tp,expected)
    dump(directory/"request_set.lock.json",{"created_at_utc":stamp(),"sha256":sha256(rp),"targets_sha256":sha256(tp),
        "requests_path":rp.relative_to(ROOT).as_posix(),"targets_path":tp.relative_to(ROOT).as_posix(),
        "source_dataset_lock_path":(source/"runs/pilot_v1/dataset.lock.json").relative_to(ROOT).as_posix(),
        "source_dataset_lock_sha256":sha256(source/"runs/pilot_v1/dataset.lock.json"),
        "source_split_lock_path":(split/"split.lock.json").relative_to(ROOT).as_posix(),"source_split_lock_sha256":sha256(split/"split.lock.json"),
        "truths_path":(source/"labels_private/pilot_labels.jsonl").relative_to(ROOT).as_posix(),
        "pairs":len(accepted),"family_components":len(set(accepted.values())),"questions":len({r["question_id"] for r in selected}),"requests":len(selected),
        "evaluation_authorized":False,"status":"frozen candidate inputs; human/structural-domain release review pending",
        "release_requirements":["researcher confirms source/quality review","structural-domain leakage review completed","predefined model/resources and primary comparisons fixed"],
        "scope":"intrachain CA only; no gating, pocket or interface labels"})
    print("Frozen",len(accepted),"candidate pairs",len(selected),"requests; language model scoring NOT authorized")

if __name__=="__main__":main()
