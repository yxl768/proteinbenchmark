"""Post hoc error audit of archived text; preserve the original strict scores."""
from collections import Counter
from decimal import Decimal

from conformation_grounding.io import ROOT, dump, read_jsonl, sha256, write_jsonl

OUT=ROOT/"review/week8_completion_20261110"
VERBOSE={"increased above +0.5 angstrom":"increased",
         "decreased below -0.5 angstrom":"decreased"}


def main():
    rows=read_jsonl(OUT/"scored/per_request.jsonl")
    gate=[];interface=[];pocket=[]
    for r in rows:
        p=r["parsed"];t=r["expected"]
        if r["task"] in ("gate","interface") and r["condition"]=="facts":
            a,b=[Decimal(str(p["distance_"+s])) for s in ("A","B")]
            if r["task"]=="gate":
                implied="increased" if b-a>Decimal('.5') else "decreased" if b-a<Decimal('-.5') else "stable"
                normalized=VERBOSE.get(p.get("change"),p.get("change"))
                gate.append(dict(question_id=r["question_id"],original_label=p.get("change"),normalized_label=normalized,
                    normalized_direction_correct=normalized==t["change"],distance_derived_direction=implied,
                    distance_derived_correct=implied==t["change"],strict_label_correct=r["label_correct"],
                    numeric_evidence_correct=r["numeric_evidence_correct"],group=r["group"]))
            else:
                implied={(False,True):"gained",(True,False):"lost",(True,True):"retained",(False,False):"absent"}[a<8,b<8]
                interface.append(dict(question_id=r["question_id"],original_label=p.get("change"),
                    expected=t["change"],distance_derived_direction=implied,distance_derived_correct=implied==t["change"],
                    label_conflicts_with_supplied_numbers=p.get("change")!=implied))
        if r["task"]=="pocket":
            numeric={k:dict(actual=p.get(k),expected=t[k]) for k in ("gate_A","gate_B","guaranteed_volume_gap")
                     if p.get(k)!=t[k]}
            pocket.append(dict(question_id=r["question_id"],condition=r["condition"],label=p.get("answer"),
                expected_label=t["answer"],label_correct=r["label_correct"],evidence_correct=r["label_with_evidence"],
                differing_numbers=numeric))
    assert len(gate)==7 and len(interface)==62 and len(pocket)==18
    write_jsonl(OUT/"audit/gate_verbose_labels.jsonl",gate)
    write_jsonl(OUT/"audit/interface_numeric_conflicts.jsonl",interface)
    write_jsonl(OUT/"audit/pocket_evidence.jsonl",pocket)
    reqs=read_jsonl(ROOT/"experiments/week8_completion_20261110/requests.jsonl")
    facts=[r for r in pocket if r["condition"]=="facts"]
    report=dict(status="completed",post_hoc=True,reviewer="AI and deterministic Decimal arithmetic",
        primary_strict_scores_unchanged=True,source_scored_sha256=sha256(OUT/"scored/per_request.jsonl"),
        gate=dict(strict_correct=sum(x["strict_label_correct"] for x in gate),questions=7,
                  descriptive_label_mapping=VERBOSE,normalized_direction_correct=sum(x["normalized_direction_correct"] for x in gate),
                  exact_distance_copy_correct=sum(x["numeric_evidence_correct"] for x in gate),
                  limitation="Facts prompt specified change:string and phrased each label together with its threshold; strict enum failures are a prompt/format confound, not evidence of failed geometry arithmetic."),
        interface=dict(questions=62,reported_labels_in_conflict=sum(x["label_conflicts_with_supplied_numbers"] for x in interface),
                       labels_derived_by_evaluator_from_copied_distances=sum(x["distance_derived_correct"] for x in interface)),
        pocket=dict(facts_correct=sum(x["label_correct"] for x in facts),facts_with_evidence=sum(x["evidence_correct"] for x in facts),
                    sequence_answers=dict(Counter(r["label"] for r in pocket if r["condition"]=="sequence")),
                    distinct_sequence_control_prompts=len({r["prompt_sha256"] for r in reqs if r["task"]=="pocket" and r["condition"]=="sequence"}),
                    independent_families=1),
        no_new_model_generations=True,no_human_signatures_created=True)
    dump(OUT/"audit/summary.json",report)
    print(report)


if __name__=="__main__":main()
