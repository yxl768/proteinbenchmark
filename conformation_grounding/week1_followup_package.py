"""Verify and package week-1 supplements without changing frozen benchmark data."""
from __future__ import annotations

import hashlib
import re
import zipfile

from .io import ROOT, dump, load, sha256, stamp
from .week1_audit import check


def main():
    out = ROOT / "review/week1_followup_closeout_20261023"
    archive = ROOT / "deliverables/week1_gap_followup_20261023.zip"
    check(not archive.exists(), "Completed package exists; never overwrite")
    out.mkdir(parents=True, exist_ok=True)
    bases = [ROOT / name for name in (
        "review/week1_quality_followup_20261023",
        "experiments/week1_gating_followup_20261023",
        "experiments/week1_interface_followup_20261023",
        "resources/week1_literature_fulltext_20261023",
        "review/week1_ai_review_20261023",
    )]
    verified = {}
    for base in bases:
        for lock in base.rglob("*lock.json"):
            record = load(lock)
            for name, digest in record.get("files", {}).items():
                path = (lock.parent / name).resolve()
                check(path.is_relative_to(ROOT), "Unexpected audit path")
                check(sha256(path) == digest, f"Locked artifact changed: {path}")
                verified[path.relative_to(ROOT).as_posix()] = digest
    protected = load(ROOT / "review/week1_20261023/protected_inputs.sha256.json")
    for base in bases:
        for extra in base.rglob("protected_inputs.sha256.json"):
            for name, digest in load(extra).items():
                check(name not in protected or protected[name] == digest, "Conflicting original snapshot")
                protected[name] = digest
    for name, digest in protected.items():
        check(sha256(ROOT / name) == digest, "Protected original changed: " + name)
    for directory in ("runs/pilot_v1", "datasets/expanded_v2/runs/pilot_v1", "splits/family_holdout_v2"):
        base = ROOT / directory
        for lock in base.glob("*.lock.json"):
            for name, digest in load(lock).get("files", {}).items():
                if directory.startswith("datasets"):
                    path = ROOT / "datasets/expanded_v2" / name
                elif directory.startswith("runs"):
                    path = ROOT / name
                else:
                    path = base / name
                check(sha256(path) == digest, "Frozen dataset/split changed: " + str(path))
    tests = load(out / "tests.json")
    check(tests["success"], "Test suite has not passed")
    user_review = load(ROOT / "review/week1_user_review_20261023/completeness_check.json")
    dump(out / "status.json", {
        "created_at_utc": stamp(), "date_local": "2026-10-23",
        "scope": "Week-1 technical gap follow-up and requested AI structural assessment; not human expert signoff",
        "quality": load(bases[0] / "summary.json"),
        "gating": load(bases[1] / "summary.json"),
        "interface_initial": load(bases[2] / "summary.json"),
        "interface_expansion": load(bases[2] / "additional_sources/summary.json"),
        "interface_export": load(bases[2] / "exports/summary.json"),
        "literature_fulltexts": load(bases[3] / "manifest.json")["verified_fulltexts"],
        "ai_review": load(bases[4] / "summary.json"),
        "tests": tests,
        "human_review": {"assigned_role": load(ROOT / "review/week1_user_review_20261023/assignment.json")["assigned_role"], "pending_rows": user_review["pending"],
                         "recorded_accept": user_review["recorded_accept"],
                         "recorded_exclude": user_review["recorded_exclude"]},
        "protected_original_files_unchanged": len(protected), "verified_locked_files": len(verified),
        "formal_test_authorization_changed": False, "new_model_runs": 0, "GPU_hours": 0,
    })
    dump(out / "verified_artifacts.sha256.json", verified)
    docs = ROOT / "docs/week1"
    for path in list(docs.glob("*.md")) + [ROOT / "review/week1_user_review_20261023/README.md"]:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if "://" not in target and not target.startswith("#"):
                check((path.parent / target).exists(), f"Broken local document link: {path}: {target}")
    files = []
    omitted = {}
    for base in bases + [docs, out, ROOT / "review/week1_user_review_20261023"]:
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if "source_cache" in path.parts:
                omitted[path.relative_to(ROOT).as_posix()] = sha256(path)
            else:
                files.append(path)
    files += list((ROOT / "conformation_grounding").glob("week1_*.py"))
    files += list((ROOT / "tests").glob("test_week1_*.py"))
    files.append(ROOT / "configs/week1_gating_followup_20261023.json")
    dump(out / "external_cache_dependencies.sha256.json", omitted)
    files.append(out / "external_cache_dependencies.sha256.json")
    files = sorted(set(files))
    manifest = {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}
    dump(out / "package_files.sha256.json", manifest)
    files.append(out / "package_files.sha256.json")
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as z:
        check(z.testzip() is None, "Archive CRC failure")
        for name, digest in manifest.items():
            check(hashlib.sha256(z.read(name)).hexdigest() == digest, "Archive content mismatch: " + name)
    result = {"created_at_utc": stamp(), "bytes": archive.stat().st_size, "sha256": sha256(archive),
              "files": len(files), "omitted_source_cache_files": len(omitted),
              "scope": "Supplement evidence/code and user form snapshot. Full recomputation also needs original workspace data and the separately hashed local source caches. Mutable user form may change after this snapshot."}
    dump(archive.with_suffix(".manifest.json"), result)
    print(result)


if __name__ == "__main__":
    main()
