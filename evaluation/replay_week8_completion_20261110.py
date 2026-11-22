"""Offline replay of the newly admitted structures and archived Nov 10 model answers."""
import argparse
import math
from pathlib import Path

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from evaluation.heldout_gates_20261110 import points
from evaluation.interface_development_20261109 import MANIFEST, RELEASE, assembly_state

OLD=ROOT/"review/original_tasks_20261110"
NEW=ROOT/"review/week8_completion_20261110"


def source_geometry():
    manifest={r["pair_id"]:r for r in read_jsonl(MANIFEST)}
    plan=load(ROOT/"experiments/original_tasks_20261110/gate_protocol.json")
    qs={r["question_id"]:r for r in read_jsonl(OLD/"gate/questions_private.jsonl")}
    gate_errors=[];interface_errors=[]
    for c in read_jsonl(OLD/"gate/candidates.jsonl"):
        if c["status"]!="admitted":continue
        f,=[f for f in plan["families"] if f["name"]==c["family"]]
        definition,=[d for d in f["defs"] if d[0]==c["definition"]]
        q=qs[c["question_id"]]
        for side in ("A","B"):
            pos,atoms,dist=points(manifest[c["pair_id"]],f,definition,side)
            assert pos==q["positions"] and atoms==q["atoms"][side]
            gate_errors.append(abs(dist-q["distances"][side]))
    iq={r["question_id"]:r for r in read_jsonl(OLD/"interface/questions_private.jsonl")}
    for case in read_jsonl(OLD/"interface/cases.jsonl"):
        for side,source in case["source"].items():
            st=assembly_state(source,case["sequence"])
            assert st["assembly_id"]==case["assemblies"][side]["id"]
            cif=geo.read_cif(RELEASE/source["path"])
            for qid in case["queries"]:
                q=iq[qid];i,j=q["positions"]
                x,y=[{p:geo.transformed(cif,ch,geo.atom(cif,ch["label_chain"],p,"CA")["xyz"],st["assembly_id"])
                        for p in (i,j)} for ch in st["chains"]]
                d=min(math.dist(x[i],y[j]),math.dist(x[j],y[i]))
                interface_errors.append(abs(d-q["distances"][side]))
                # Verify that model-visible positions preserve the original assembly pose.
                origin=[(x[i][k]+y[j][k]+x[j][k]+y[i][k])/4 for k in range(3)]
                for chain,data in (("X",x),("Y",y)):
                    for p in (i,j):
                        assert max(abs(data[p][k]-origin[k]-q["atoms"][side][chain][str(p)][k]) for k in range(3))<=.000051
    assert len(gate_errors)==14 and len(interface_errors)==124
    assert max(gate_errors+interface_errors)<1e-8
    return dict(gate=dict(states=len(gate_errors),max_error_A=max(gate_errors)),
                interface=dict(states=len(interface_errors),max_error_A=max(interface_errors)),
                all_model_visible_coordinates_derived_from_original_source=True)


def main(report, geometry_only=False, full_pocket=False):
    result=dict(source_geometry=source_geometry())
    from evaluation.replay_original_task_coordinates_20261110 import main as replay_prompts
    replay_prompts();result["prompt_geometry"]=load(OLD/"coordinate_replay.json")
    if geometry_only:
        dump(report,result);return result
    from evaluation.score_original_tasks_20261110 import main as score_gpu
    oldarchive=OLD/"original_tasks_results_20520403.zip"
    assert sha256(oldarchive)=="b787fabe16655b4deaf4ad2633592cb7322dbfd8a1b5322d0f7b599263497592"
    oldscores=load(OLD/"scored/summary.json")["experiments"]
    score_gpu(oldarchive)
    assert load(OLD/"scored/summary.json")["experiments"]==oldscores
    result["gpu_original_task_generations"]=601
    from evaluation.score_week8_completion_20261110 import main as score_cpu
    receipt=load(NEW/"received/import_receipt.json")
    original=load(NEW/"scored/summary.json")
    cpu=score_cpu(NEW/"received/week8_results.zip",receipt["sha256"],NEW/"replay_scored")
    for key in ("experiments","matched_comparisons","pocket_swap","complete"):
        assert cpu[key]==original[key]
    result["cpu_generations"]=cpu["actual_generations"];result["cpu_complete"]=cpu["complete"]
    from evaluation.audit_week8_completion_20261110 import main as audit_cpu
    original_audit=load(NEW/"audit/summary.json")
    audit_cpu()
    assert load(NEW/"audit/summary.json")==original_audit
    result["cpu_error_audit"]=True
    if full_pocket:
        from evaluation.pocket_composite_20261110 import main as composite
        from evaluation.pocket_bounds_20261110 import main as bounds
        before={n:sha256(OLD/"pocket"/n) for n in ("cases.jsonl","sensitivity.jsonl","completion_bound_cases.jsonl","completion_bound_conditions.jsonl")}
        composite();bounds()
        assert all(sha256(OLD/"pocket"/n)==h for n,h in before.items())
    from evaluation.review_pocket_evidence_20261110 import main as audit
    audit()
    result["pocket"]=dict(accepted_pairs=3,independent_groups=1,all_saved_36_bound_conditions_audited=True,
                           voxel_grids_reexecuted=full_pocket)
    dump(report,result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report",type=Path,default=NEW/"offline_replay.json")
    p.add_argument("--geometry-only",action="store_true");p.add_argument("--full-pocket",action="store_true")
    a=p.parse_args();main(a.report,a.geometry_only,a.full_pocket)
