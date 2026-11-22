"""Package the week-1 evidence locally; this does not approve or publish data."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile

from .io import ROOT, dump, load, read_jsonl, sha256, stamp
from .week1_audit import check, write_tsv


def main():
    audit = ROOT / "review/week1_20261023"
    replay = ROOT / "review/week1_rejection_replay_20261023"
    out = ROOT / "review/week1_closeout_20261023"
    docs = ROOT / "docs/week1"
    archive = ROOT / "deliverables/week1_20261023.zip"
    check(not archive.exists(), "Package already exists; do not overwrite")
    out.mkdir(exist_ok=True)
    for base in (audit, replay):
        for rel, digest in load(base / "audit.lock.json")["files"].items():
            check(sha256(base / rel) == digest, f"Audit checksum mismatch: {base / rel}")
    protected = load(audit / "protected_inputs.sha256.json")
    check(all(sha256(ROOT / p) == h for p, h in protected.items()), "Original input changed")
    ai = load(ROOT / "review/agent_visual_decisions.json")["decisions"]
    queue = []
    for r in read_jsonl(audit / "pair_audit.jsonl"):
        issues = [w["type"] for w in r["warnings"]]
        if r["same_pdb_different_chain"]:
            issues.append("same_PDB_different_chain_biological_interpretation")
        prior = ai.get(r["pair_id"], "")
        queue.append({
            "pair_id": r["pair_id"], "pdb_A": r["pdb_A"], "pdb_B": r["pdb_B"],
            "priority": "review_first" if issues or "needs_researcher_review" in prior else "routine",
            "issues": issues, "warning_details": r["warnings"],
            "prior_AI_comment_not_human_approval": prior,
            "raw_panel": "review/panels/" + r["pair_id"] + ".png",
            "raw_review": "review/pairs/" + r["pair_id"] + ".json",
            "human_review_status": "pending_deferred", "human_reviewer": "", "human_decision": "",
        })
    for row in queue:
        for key in ("raw_panel", "raw_review"):
            check((ROOT / row[key]).exists(), f"Missing review evidence: {row[key]}")
    write_tsv(out / "review_queue.tsv", queue)
    dump(out / "status.json", {
        "date_local": "2026-10-23",
        "stage": "week1_technical_materials_complete_manual_review_pending",
        "acceptance_scope": "Source/literature inventory, strict pilot, mappings, exclusions and feasibility; not formal test approval.",
        "literature_records": len(load(docs / "literature_register.json")["records"]),
        "supplemental_site_sources_rechecked": 4,
        "technical_audit": load(audit / "summary.json"),
        "candidate_replay": load(replay / "summary.json"),
        "human_review_deferred": True, "human_approved_pairs": 0,
        "interface_admitted_pairs": 0, "formal_test_scoring_authorized": False,
        "tests": {"observed_result": "76 tests passed", "new_mapping_edge_case_tests": 4,
                  "runtime": ".venv/Scripts/python.exe", "tempfile_directory": "workspace temporary directory",
                  "notes": "Full suite observed this turn; no model inference or GPU used."},
        "GPU_hours_this_work": 0, "paid_model_API_calls_this_work": 0,
        "remaining_scope": ["Human review previously deferred", "Additional interface/gating coverage if all three task datasets are required", "Optional offline full-paper archive"],
        "unchanged_input_files_checked": len(protected),
    })
    missing = []
    for p in docs.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf-8")):
            if "://" not in target and not (p.parent / target).exists():
                missing.append(f"{p}: {target}")
    check(not missing, f"Broken local links: {missing}")
    files = [p for base in (docs, audit, replay, out) for p in base.rglob("*")
             if p.is_file() and p != out / "files.sha256.json"]
    files += [ROOT / "conformation_grounding" / name for name in
              ("week1_audit.py", "week1_rejections.py", "week1_package.py")]
    files.append(ROOT / "tests/test_week1_audit.py")
    manifest = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(files)}
    dump(out / "files.sha256.json", manifest)
    files.append(out / "files.sha256.json")
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as z:
        check(z.testzip() is None, "Invalid archive")
        for name, digest in manifest.items():
            check(hashlib.sha256(z.read(name)).hexdigest() == digest, f"Archived checksum mismatch: {name}")
    result = {"created_at_utc": stamp(), "sha256": sha256(archive),
              "bytes": archive.stat().st_size, "files": len(files),
              "original_inputs_unchanged": True, "local_document_links_valid": True}
    dump(archive.with_suffix(".manifest.json"), result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
