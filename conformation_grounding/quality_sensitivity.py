"""Post-hoc development-set quality sensitivity; never edits frozen inputs."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from .io import ROOT, dump, load, read_jsonl
from .paired_analysis import bootstrap_difference, load_scoring_flags


def main():
    package, requests, flags = load_scoring_flags(ROOT/"runs/pilot_v1/qwen35_csu_core327/scored_flags.import.json")
    manifests={r["pair_id"]:r for r in read_jsonl(ROOT/"data_manifest/pilot_manifest.jsonl")}
    labels=read_jsonl(ROOT/"labels_private/pilot_labels.jsonl")
    mappings={key:load(ROOT/"mapping"/(key+".json")) for key in manifests}
    index={(r["question_id"],r["variant"],r["state"]):f for r,f in zip(requests,flags)}
    results=[]
    for name in ("all", "distinct_PDB", "query_occupancy_at_least_0.8_and_B_at_most_80", "both_filters"):
        selected=[]
        for row in labels:
            entry=manifests[row["pair_id"]]
            distinct=Path(entry["raw_A"]).stem!=Path(entry["raw_B"]).stem
            query_ok=all(mappings[row["pair_id"]][s][str(p)]["occupancy"]>=.8 and
                         mappings[row["pair_id"]][s][str(p)]["b_iso"]<=80 for s in ("A","B") for p in row["residues"])
            if name in ("distinct_PDB","both_filters") and not distinct: continue
            if name in ("query_occupancy_at_least_0.8_and_B_at_most_80","both_filters") and not query_ok: continue
            selected.append(row)
        variants={}
        for variant in ("coordinates","sequence_only"):
            groups=defaultdict(list)
            changed,stable=[],[]
            for row in selected:
                values=[index[(row["question_id"],variant,s)] for s in ("A","B")]
                groups[manifests[row["pair_id"]]["sequence_group_id"]].append(
                    (np.mean([bool(f&1) for f in values]), int(all(f&1 for f in values)),int(all(f&2 for f in values))))
                (changed if row["change"] in ("gained","lost") else stable).append(int(all(f&1 for f in values)))
            means={k:np.mean(v,axis=0) for k,v in groups.items()}
            variants[variant]={"groups":len(groups),"single_macro_sequence":float(np.mean([x[0] for x in means.values()])),
                "pair_macro_sequence":float(np.mean([x[1] for x in means.values()])),
                "evidence_pair_macro_sequence":float(np.mean([x[2] for x in means.values()])),
                "changed_pair_micro":float(np.mean(changed)),"stable_pair_micro":float(np.mean(stable)),
                "per_group_pair":{k:float(x[1]) for k,x in means.items()}}
        keys=sorted(variants["coordinates"]["per_group_pair"])
        difference=bootstrap_difference([variants["coordinates"]["per_group_pair"][k] for k in keys],
            [variants["sequence_only"]["per_group_pair"][k] for k in keys])
        for item in variants.values():item.pop("per_group_pair")
        results.append({"subset":name,"questions":len(selected),"pairs":len({r["pair_id"] for r in selected}),
            "variants":variants,"pair_difference_coordinates_minus_sequence":difference})
    output={"status":"post-hoc sensitivity on already-observed pilot development results; not formal test selection",
        "threshold_caveat":"Occupancy 0.8 and B=80 are exploratory screens, not universal crystallographic quality criteria; distinct PDB does not prove distinct biological states",
        "source_scored_sha256":package["scored_sha256"],"frozen_data_changed":False,"subsets":results}
    dump(ROOT/"runs/pilot_v1/qwen35_csu_core327/metrics_quality_sensitivity.json",output)
    print([(r["subset"],r["questions"],r["pairs"],r["pair_difference_coordinates_minus_sequence"]["difference"]) for r in results])

if __name__=="__main__":main()
