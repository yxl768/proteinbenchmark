"""Bound changes for every admissible completion of unresolved standard-residue side chains."""
import math
from itertools import product

import numpy as np
from conformation_grounding.io import ROOT,dump,load,read_jsonl,write_jsonl,sha256
from evaluation.pocket_composite_20261110 import PLAN,OUT,physical_state,ligand,grid,obstructions,require

SPEC=ROOT/"experiments/original_tasks_20261110/pocket_bounds.json"


def check_state(s):
    import gemmi
    inv=s["inv"]
    require(not inv["unexpected"] and not inv["ambiguous"],"ambiguous_or_nonstandard_atoms")
    require(not any({"ALL_ATOMS_UNRESOLVED","N","CA","C","O"}&set(names) for names in inv["missing"].values()),"missing_whole_residue_or_backbone")
    require(all(p in inv["ca"] for p in inv["missing"]),"missing_CA")
    gs=obstructions(s)
    require(set(gs)=={"chain","assembly_1"},"other_target_assemblies")
    x,r=gs["chain"];y,t=gs["assembly_1"]
    from scipy.spatial import cKDTree
    require(len(x)==len(y) and all(len(x[r==v])==len(y[t==v]) and cKDTree(y[t==v]).query(x[r==v])[0].max()<1e-6 for v in np.unique(r)),
            "biological_assembly_differs_from_isolated_target")
    return x,r


def main():
    cands=read_jsonl(OUT/"cases.jsonl");org=read_jsonl(OUT/"sensitivity.jsonl")
    specs={s["id"]:s for s in load(PLAN)["cases"]}
    rng=np.random.default_rng(20261110);raw=rng.uniform(-6,6,(70000,3));mc=raw[(raw*raw).sum(axis=1)<=36][:32768]
    final=[];trials=[]
    for case in cands:
        ident=case["id"];spec=specs[ident]
        item=dict(id=ident,pdb=case["pdb"],primary=case["classification"],relative_label=case["classification"],certificate=None)
        final.append(item)
        if case.get("checks")!={"local_atoms":False,"gate":True,"primary_volume":True,"directions_all":True}:
            item["reason"]=case.get("reason","original_checks_ineligible");continue
        try:
            states={k:physical_state(spec[k],spec[n]) for k,n in (("R","ref_chain"),("T","other_chain"))}
            physical={k:check_state(s) for k,s in states.items()}
            require(ident.startswith("LAO_"),"no_frozen_independent_named_patch_for_this_family")
            require(spec["more_open"]=="T","incorrect_external_orientation")
            named={}
            for k,s in states.items():
                lookup={n:p for p,n in s["author"].items()}
                named[k]=math.dist(*[np.mean([s["inv"]["ca"][lookup[n]] for n in group],axis=0)
                                     for group in ([14,30,52,69,70,72,77],[117,121,161])])
            require(named["T"]-named["R"]>.5,"named_patch_contradiction")
            targets,_=ligand(spec,states["R"])
            x,rad=physical["T"]
            incomplete=sorted(states["T"]["inv"]["missing"])
            xyz=np.vstack([x,np.array([states["T"]["inv"]["ca"][i] for i in incomplete]).reshape(-1,3)])
            radius=np.r_[rad,np.full(len(incomplete),14.)]
            original=[r for r in org if r["id"]==ident and r["R_env"]==r["T_env"]=="chain"]
            assert len(original)==12
            bounds=[]
            for prior in original:
                fit=case["fits"][prior["alignment"]]
                aligned=xyz@np.asarray(fit["rotation"])+np.asarray(fit["translation"])
                step,probe=prior["spacing"],prior["probe"]
                lower=grid(aligned,radius,targets,step,probe,mc);upper=prior["R"]
                assert set(lower["endpoints"])<=set(prior["T"]["endpoints"])
                assert lower["connected_A3"]<=prior["T"]["connected_A3"]+1e-9
                delta=lower["connected_A3"]-upper["connected_A3"]
                b=dict(id=ident,alignment=prior["alignment"],spacing=step,probe=probe,
                       open_lower=lower,closed_upper=upper,delta_connected_lower_A3=delta,
                       delta_fraction_lower=delta/max(lower["connected_A3"],upper["connected_A3"],1e-9),
                       delta_endpoints_lower=len(lower["endpoints"])-len(upper["endpoints"]),
                       delta_mc_lower=lower["mc_free_A3"]-upper["mc_free_A3"])
                trials.append(b);bounds.append(b)
            primary=[r for r in bounds if r["spacing"]==.5 and r["probe"]==1.4]
            checks={str((a,b)):all(t["delta_connected_lower_A3"]>=a and t["delta_fraction_lower"]>=b for t in primary)
                    for a,b in ((40,.15),(50,.2),(60,.25))}
            item["certificate"]=dict(missing_positions={k:sorted(s["inv"]["missing"]) for k,s in states.items()},
              opposite_side_gates_A=named,geometry="isolated and biological assembly verified equal",conditions=len(bounds),
              min_delta_connected_primary_A3=min(r["delta_connected_lower_A3"] for r in primary),
              min_relative_primary=min(r["delta_fraction_lower"] for r in primary),
              min_delta_endpoints_all=min(r["delta_endpoints_lower"] for r in bounds),thresholds=checks,
              min_delta_volume_all_A3=min(r["delta_connected_lower_A3"] for r in bounds),min_delta_mc_all_A3=min(r["delta_mc_lower"] for r in bounds))
            if checks[str((50,.2))] and all(min(r[k] for r in bounds)>0 for k in ("delta_connected_lower_A3","delta_endpoints_lower","delta_mc_lower")):
                item["relative_label"]="T_more_open"
            else:item["reason"]="worst_case_bound_does_not_certify_ordering"
        except ValueError as e:item["reason"]=str(e)
        print(ident,item["relative_label"],item.get("reason"),flush=True)
    write_jsonl(OUT/"completion_bound_cases.jsonl",final)
    write_jsonl(OUT/"completion_bound_conditions.jsonl",trials)
    eligible=[r for r in final if r["relative_label"]!="evidence_insufficient"]
    dump(OUT/"completion_bound_summary.json",dict(panel=len(final),first_pass_labels=sum(r["primary"]!="evidence_insufficient" for r in final),
         bound_certified_pairs=len(eligible),unique_open_deposits=sorted({r["pdb"][1] for r in eligible}),
         project_human_signed_pairs=0,spec_sha256=sha256(SPEC),cases_sha256=sha256(OUT/"completion_bound_cases.jsonl"),
         conditions_sha256=sha256(OUT/"completion_bound_conditions.jsonl")))


if __name__=="__main__":
    main()
