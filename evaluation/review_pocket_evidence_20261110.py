"""Additional evidence audit, without changing frozen labels or scoring model predictions."""
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256

BASE = ROOT / "review/original_tasks_20261110/pocket"
PLAN = ROOT / "experiments/original_tasks_20261110"
PATCHES = ([14, 30, 52, 69, 70, 72, 77], [117, 121, 161])


def direct_read(provenance):
    """Use the original atom-site table and Python scalar arithmetic."""
    path = ROOT / Path(provenance["path"].replace("\\", "/"))
    assert sha256(path) == provenance["sha256"]
    d = MMCIF2Dict(str(path))
    label = provenance["chain"]
    entity, = {e for a, e in zip(d["_struct_asym.id"], d["_struct_asym.entity_id"]) if a == label}
    seq = [(int(n), mon) for e, n, mon in zip(d["_entity_poly_seq.entity_id"],
           d["_entity_poly_seq.num"], d["_entity_poly_seq.mon_id"]) if e == entity]
    assert len(seq) == provenance["sequence_length"]
    seq = tuple(mon for _, mon in sorted(seq))
    ca, author_chain = {}, set()
    for i, chain in enumerate(d["_atom_site.label_asym_id"]):
        if chain != label or d["_atom_site.label_atom_id"][i] != "CA":
            continue
        assert d["_atom_site.group_PDB"][i] == "ATOM"
        assert d["_atom_site.label_alt_id"][i] in (".", "?")
        assert float(d["_atom_site.occupancy"][i]) == 1.0
        assert d["_atom_site.pdbx_PDB_ins_code"][i] in (".", "?")
        n = int(d["_atom_site.auth_seq_id"][i])
        assert n not in ca
        ca[n] = tuple(float(d["_atom_site.Cartn_" + axis][i]) for axis in "xyz")
        author_chain.add(d["_atom_site.auth_asym_id"][i])
    return seq, ca, sorted(author_chain)


def gate(ca):
    centers = [tuple(math.fsum(ca[n][axis] for n in group)/len(group) for axis in range(3))
               for group in PATCHES]
    return math.dist(*centers)


def main():
    original = {r["id"]: r for r in read_jsonl(BASE/"cases.jsonl")}
    bounds = read_jsonl(BASE/"completion_bound_cases.jsonl")
    conditions = read_jsonl(BASE/"completion_bound_conditions.jsonl")
    ss = load(BASE/"summary.json")
    bs = load(BASE/"completion_bound_summary.json")
    for field, filename in (("cases_sha256", "cases.jsonl"), ("measurements_sha256", "sensitivity.jsonl")):
        assert sha256(BASE/filename) == ss[field]
    for field, filename in (("cases_sha256", "completion_bound_cases.jsonl"),
                            ("conditions_sha256", "completion_bound_conditions.jsonl")):
        assert sha256(BASE/filename) == bs[field]
    assert sha256(PLAN/"pocket_protocol.json") == ss["protocol_sha256"]
    assert sha256(PLAN/"pocket_bounds.json") == bs["spec_sha256"]
    decisions = []
    for case in bounds:
        row = original[case["id"]]
        states = {s: direct_read(p) for s, p in row["provenance"].items()}
        same = states["R"][0] == states["T"][0]
        item = dict(case_id=case["id"],pdb=case["pdb"],
                    deposited_chemical_sequence_equal=same,
                    lengths={s:len(x[0]) for s,x in states.items()},
                    auth_chains={s:x[2] for s,x in states.items()},
                    source=row["source"],decision="retain_evidence_insufficient",
                    original_primary_label=row["classification"],
                    reason=case.get("reason",""))
        if case["certificate"] is not None:
            assert same and len(states["R"][0]) == 238
            distances = {s:gate(x[1]) for s,x in states.items()}
            assert all(abs(distances[s]-case["certificate"]["opposite_side_gates_A"][s])<1e-10 for s in states)
            assert distances["T"]-distances["R"] > .5
            cond = [r for r in conditions if r["id"] == case["id"]]
            assert len(cond) == 12
            assert len({(r["alignment"],r["spacing"],r["probe"]) for r in cond}) == 12
            for c in cond:
                delta = c["open_lower"]["connected_A3"]-c["closed_upper"]["connected_A3"]
                reach = len(c["open_lower"]["endpoints"])-len(c["closed_upper"]["endpoints"])
                assert abs(delta-c["delta_connected_lower_A3"])<1e-10 and delta>0
                assert reach == c["delta_endpoints_lower"] and reach>0
                assert c["delta_mc_lower"]>0
                if c["spacing"]==.5 and c["probe"]==1.4:
                    assert delta>=60 and c["delta_fraction_lower"]>=.25
            item.update(decision="accept_supplementary_relative_geometry",
                reason="Independent named-gate replay agrees; all recorded completion-bound conditions preserve direction.",
                accepted_label="2LAO_more_open_in_fixed_site",
                independent_named_gate_A=distances,verified_parameter_combinations=len(cond),
                statistical_group="LAO_shared_2LAO",
                interpretation="Fixed-probe relative geometry; post hoc missing-side-chain sensitivity analysis.")
        elif case["id"] == "LAO_lys":
            assert not same
        decisions.append(item)
    assert Counter(x["decision"] for x in decisions)=={
        "accept_supplementary_relative_geometry":3,"retain_evidence_insufficient":5}
    dump(BASE/"ai_evidence_review_20261110.json",dict(
        reviewed_at_utc=datetime.now(timezone.utc).isoformat(),
        reviewer_type="AI",reviewer="Codex, same-agent follow-up evidence audit",
        user_authorized_AI_review=True,project_human_signatures=0,
        primary_labels_unchanged=True,supplementary_accepted_pairs=3,independent_accepted_families=1,
        exact_literature_pair=dict(pdb=["2LAO","1LAF"],
            source="https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1002054",
            location="Figure 1; Figures 5 and S1",
            supports="Published open/closed assignments, not this project's fixed-grid numerical thresholds."),
        limitations=[
            "Same AI agent is not an independent human reviewer.",
            "This pass independently replays sequence and named gate coordinates and audits saved sensitivity arithmetic; it does not rerun every voxel grid.",
            "Electron-density maps and experimental sample preparation were not newly reviewed.",
            "All three accepted pairs share 2LAO and one protein family.",
            "No pocket-model QA results or new GPU jobs are generated by this review."
        ],
        input_hashes={p.name:sha256(p) for p in [BASE/"cases.jsonl",BASE/"completion_bound_cases.jsonl",
                     BASE/"completion_bound_conditions.jsonl",PLAN/"pocket_protocol.json",PLAN/"pocket_bounds.json"]},
        decisions=decisions))
    print(json.dumps({"reviewed":len(decisions),"accepted_supplementary":3,"withheld":5,
                      "independent_families":1,"human_signatures":0}))


if __name__=="__main__":
    main()
