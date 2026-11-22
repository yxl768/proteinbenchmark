"""Prepare an editable user review and validate its completeness, never release data."""
from __future__ import annotations

import argparse
import csv
from datetime import date

from .io import ROOT, dump, sha256, stamp
from .week1_audit import check, write_tsv

OUT = ROOT / "review/week1_user_review_20261023"
TEMPLATE = ROOT / "review/week1_quality_followup_20261023/pair_review_form.tsv"
FORM = OUT / "review_form.tsv"
DECISIONS = {"accept": "accept", "接受": "accept", "exclude": "exclude", "排除": "exclude",
             "needs_review": "needs_review", "待复核": "needs_review"}


def read_form(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def prepare():
    check(not FORM.exists(), "Editable form exists; never overwrite user work")
    rows = read_form(TEMPLATE)
    for row in rows:
        row.update(evidence_sources="", reviewer_confirmation="",
                   review_scope="unblinded_user_review_not_external_double_review")
    OUT.mkdir(parents=True, exist_ok=True)
    write_tsv(FORM, rows)
    dump(OUT / "assignment.json", {
        "created_at_utc": stamp(), "user_instruction": "由我按表逐对审查",
        "assigned_role": "current_user", "identity_not_inferred": True,
        "status": "awaiting_user_entries", "template_path": TEMPLATE.relative_to(ROOT).as_posix(),
        "template_sha256": sha256(TEMPLATE), "editable_form": FORM.name,
        "scope": "User research review, not an externally independent two-reviewer signoff",
        "no_AI_approvals": True, "formal_test_authorization_changed": False,
    })


def validate(rows, expected):
    ids = [r.get("pair_id", "") for r in rows]
    check(len(ids) == len(set(ids)) and set(ids) == set(expected), "Pair IDs missing, duplicated or unexpected")
    output = []
    for r in rows:
        raw = r.get("human_decision", "").strip()
        decision = DECISIONS.get(raw)
        errors = []
        if not raw:
            output.append({"pair_id": r["pair_id"], "status": "pending", "decision": None})
            continue
        if decision is None:
            errors.append("decision must be 接受/排除/待复核 or accept/exclude/needs_review")
        for field in ("human_reviewer", "reason", "date", "evidence_sources", "reviewer_confirmation"):
            if not r.get(field, "").strip():
                errors.append("missing " + field)
        try:
            date.fromisoformat(r.get("date", ""))
        except ValueError:
            errors.append("date must be YYYY-MM-DD")
        if r.get("reviewer_confirmation", "").strip() not in ("本人确认", "confirmed_by_me"):
            errors.append("reviewer must explicitly enter 本人确认 or confirmed_by_me")
        output.append({"pair_id": r["pair_id"], "decision": decision, "errors": errors,
                       "status": "incomplete_entry" if errors else "recorded_user_decision"})
    return {"rows": output, "pending": sum(r["status"] == "pending" for r in output),
            "incomplete": sum(r["status"] == "incomplete_entry" for r in output),
            "recorded_accept": sum(r["status"] == "recorded_user_decision" and r["decision"] == "accept" for r in output),
            "recorded_exclude": sum(r["status"] == "recorded_user_decision" and r["decision"] == "exclude" for r in output),
            "recorded_needs_review": sum(r["status"] == "recorded_user_decision" and r["decision"] == "needs_review" for r in output),
            "identity_authentication": "File entries only; identity and expertise not independently authenticated",
            "formal_test_authorization_changed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    result = validate(read_form(FORM), [r["pair_id"] for r in read_form(TEMPLATE)])
    result.update(checked_at_utc=stamp(), form_sha256=sha256(FORM))
    dump(OUT / "completeness_check.json", result)
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()
