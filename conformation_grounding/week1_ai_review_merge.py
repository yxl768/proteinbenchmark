"""Record requested AI assessments separately from genuine human review fields."""
from __future__ import annotations

from collections import Counter

from .io import ROOT, dump, load, read_jsonl, write_jsonl, sha256, stamp
from .week1_audit import check, write_tsv
from .week1_human_review import FORM, OUT as USER_OUT, read_form, validate

OUT = ROOT / "review/week1_ai_review_20261023"
DECISIONS = {"accept_geometry_only", "accept_with_restrictions", "exclude_specific_questions", "needs_more_evidence", "exclude_pair"}
HUMAN_FIELDS = ("human_reviewer", "human_decision", "reason", "date", "evidence_sources", "reviewer_confirmation")


def main():
    check(not (OUT / "review.lock.json").exists(), "AI review already recorded; do not overwrite")
    reviews = read_jsonl(OUT / "reviewer_a.jsonl") + read_jsonl(OUT / "reviewer_b.jsonl")
    manifest = read_jsonl(ROOT / "data_manifest/pilot_manifest.jsonl")
    expected = {r["pair_id"] for r in manifest}
    check(len(reviews) == len(expected) and {r["pair_id"] for r in reviews} == expected, "Missing/duplicate AI review")
    truths = read_jsonl(ROOT / "labels_private/pilot_labels.jsonl")
    questions = {r["question_id"]: r for r in truths}
    for row in reviews:
        check(row["decision"] in DECISIONS, "Unknown AI decision")
        check("AI" in row["reviewer"] and row["reason_zh"] and row["remaining_uncertainty_zh"], "Missing scope/evidence")
        check(row["panels_viewed"], "No visual inspection record")
        for path in row["evidence_paths"] + row["panels_viewed"]:
            check((ROOT / path).is_file(), "Review evidence missing: " + path)
        for qid in row["excluded_question_ids"]:
            check(qid in questions and questions[qid]["pair_id"] == row["pair_id"], "Invalid excluded question")
    by_pair = {r["pair_id"]: r for r in reviews}
    original = read_form(FORM)
    check({r["pair_id"] for r in original} == expected and len(original) == len(expected), "Unexpected user form rows")
    before = [{k: r.get(k, "") for k in ("pair_id",) + HUMAN_FIELDS} for r in original]
    if not (OUT / "user_form_before_ai.tsv").exists():
        (OUT / "user_form_before_ai.tsv").write_bytes(FORM.read_bytes())
    merged = []
    for row in original:
        ai = by_pair[row["pair_id"]]
        merged.append({"pair_id": row["pair_id"], "ai_reviewer": ai["reviewer"],
            "ai_decision": ai["decision"], "ai_reason_zh": ai["reason_zh"],
            "ai_excluded_question_ids": ai["excluded_question_ids"],
            "ai_allowed_claims_zh": ai["allowed_claims_zh"], "ai_prohibited_claims_zh": ai["prohibited_claims_zh"],
            "ai_remaining_uncertainty_zh": ai["remaining_uncertainty_zh"],
            "ai_evidence_paths": ai["evidence_paths"], **{k: v for k, v in row.items() if k != "pair_id" and not k.startswith("ai_")}})
    write_tsv(FORM, merged)
    after = [{k: r.get(k, "") for k in ("pair_id",) + HUMAN_FIELDS} for r in read_form(FORM)]
    check(before == after, "Human fields changed")
    write_jsonl(OUT / "pair_assessments.jsonl", sorted(reviews, key=lambda r: r["pair_id"]))
    columns = list(dict.fromkeys(k for row in reviews for k in row))
    write_tsv(OUT / "ai_review.tsv", [{k: row.get(k, "") for k in columns}
              for row in sorted(reviews, key=lambda r: r["pair_id"])])
    excluded = sorted({q for r in reviews for q in r["excluded_question_ids"]})
    held_pairs = sorted(r["pair_id"] for r in reviews if r["decision"] in ("needs_more_evidence", "exclude_pair"))
    selected = [r for r in truths if r["question_id"] not in excluded and r["pair_id"] not in held_pairs]
    dump(OUT / "recommended_development_index.json", {
        "scope": "AI recommendation only, does not modify frozen benchmark inputs/labels",
        "excluded_questions": excluded, "held_pairs": held_pairs,
        "question_ids": [r["question_id"] for r in selected],
        "pair_ids": sorted({r["pair_id"] for r in selected}),
        "pair_restrictions": {r["pair_id"]: {"decision": r["decision"], "allowed": r["allowed_claims_zh"],
                             "prohibited": r["prohibited_claims_zh"], "uncertainty": r["remaining_uncertainty_zh"]} for r in reviews},
        "restrictions_must_be_retained": True, "formal_test_authorized": False,
    })
    summary = {"created_at_utc": stamp(), "user_instruction": "可填写的人审工作表由你作为专家帮我评审",
        "review_type": "AI-assisted expert-style structural audit, not a human expert signature",
        "pairs_reviewed": len(reviews), "decision_counts": dict(Counter(r["decision"] for r in reviews)),
        "excluded_question_ids": excluded, "held_pair_ids": held_pairs,
        "recommended_development_questions": len(selected), "recommended_development_pairs": len({r["pair_id"] for r in selected}),
        "human_fields_preserved": True, "human_approvals_created_by_AI": 0,
        "formal_test_authorization_changed": False, "electron_density_refinement_performed": False,
        "working_form_path": FORM.relative_to(ROOT).as_posix(), "working_form_sha256_at_merge": sha256(FORM)}
    dump(OUT / "summary.json", summary)
    labels = {"accept_geometry_only": "接受几何用途", "accept_with_restrictions": "附条件接受",
              "exclude_specific_questions": "隔离指定题后使用", "needs_more_evidence": "证据不足", "exclude_pair": "排除整对"}
    def prose(value):
        return "；".join(value) if isinstance(value, list) else str(value)
    lines = ["# 原30对逐对AI结构评审", "", "按用户要求完成的AI辅助审查；不代表具有人类专家身份或真人签字。范围为给定沉积坐标的几何理解任务，未进行电子密度重新精修。", "",
             "**30对均已有逐对意见。** 审查结合原始结构元数据、序列/原子映射、327题自动复算与逐题质量证据，并实际查看汇总图及重点单对图。图中叠合只作展示，不作为原始距离计算的坐标。", "",
             "决策计数：" + "；".join(f"{labels[k]} {v} 对" for k, v in summary["decision_counts"].items()) + "。", "",
             f"推荐的坐标开发索引含 {len(selected)} 题 / {summary['recommended_development_pairs']} 对，须连同每对限制使用。它不替代原冻结327题，也不是生物功能标签批准。", "",
             "入口：[已填AI意见的工作表](../week1_user_review_20261023/review_form.tsv)、[完整结构化评审](pair_assessments.jsonl)、[开发索引及限制](recommended_development_index.json)、[统一质量敏感性子集](../week1_quality_followup_20261023/sensitivity_subsets.json)。", "",
             "默认仅隔离低占有率的 pair_0014_q01/q09；B值、特殊构建及晶体语境通过分层和敏感性报告处理。更严格的300题局部主链子集、289题相对B子集另有统一规则，不能选择性只删除不利变化题。", ""]
    for row in sorted(reviews, key=lambda r: r["pair_id"]):
        lines += [f"## {row['pair_id']} — {labels[row['decision']]}", "", row["reason_zh"], "",
                  "- 可用范围：" + prose(row["allowed_claims_zh"]),
                  "- 不支持的结论：" + prose(row["prohibited_claims_zh"]),
                  "- 剩余不确定性：" + prose(row["remaining_uncertainty_zh"]),
                  "- 默认隔离题：" + ("、".join(row["excluded_question_ids"]) or "无"),
                  "- 已查看图像：" + "、".join(f"[{p.split('/')[-1]}](../../{p})" for p in row["panels_viewed"]), ""]
    (OUT / "ai_review_report.md").write_text("\n".join(lines), encoding="utf-8")
    assignment = load(USER_OUT / "assignment.json")
    assignment.update(latest_user_instruction=summary["user_instruction"], assigned_role="AI_assistant_for_expert_style_review",
                      status="AI_review_completed_human_signature_not_provided", updated_at_utc=stamp(),
                      scope="Requested AI structural assessment; human fields remain available for genuine later researcher review")
    dump(USER_OUT / "assignment.json", assignment)
    completion = validate(read_form(FORM), expected)
    completion.update(checked_at_utc=stamp(), form_sha256=sha256(FORM))
    dump(USER_OUT / "completeness_check.json", completion)
    dump(OUT / "review.lock.json", {"created_at_utc": stamp(), "script_sha256": sha256(__file__),
        "files": {p.name: sha256(p) for p in OUT.iterdir() if p.is_file() and p.name != "review.lock.json"}})
    print(summary)


if __name__ == "__main__":
    main()
