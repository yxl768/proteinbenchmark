"""Collect Slurm receipts and archive original shard results."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from zipfile import ZIP_DEFLATED, ZipFile


GUIDE_RUNS = (
    ("native_completion_20261116", ("0", "1", "2")),
    ("aperture_distance_20261116", ()),
)
PROFILES = {
    "guide-original": (GUIDE_RUNS, "guide_completion_snapshot.zip", True),
    "guide-512": (
        GUIDE_RUNS + (("aperture512_20261116", ("0", "1", "2")),),
        "guide_completion_512_snapshot.zip",
        True,
    ),
    "native-completion": (
        (("native_completion_20261116", None),),
        "native_completion_snapshot.zip",
        False,
    ),
    "native-supplement": (
        (("native_controls_20261115", None), ("native_family_qa_20261115", None)),
        "native_supplement_snapshot.zip",
        False,
    ),
}


def collect_snapshot(base, runs, archive_name, *, report_completion=False):
    """Collect each (directory, shards) pair.

    None discovers shard directories, an empty tuple reads flat results, and
    explicit shard names include missing directories in the progress report.
    """
    entries = []
    for name, shards in runs:
        root = base / name
        receipt = root / "submission.json"
        if not receipt.exists():
            if report_completion:
                print("NOT_SUBMITTED", root.name)
            continue

        job = json.loads(receipt.read_text())["job"].split(";")[0]
        assert job.isdecimal()
        accounting = subprocess.check_output(
            [
                "sacct", "-X", "-n", "-P", "-j", job,
                "--format=JobIDRaw,JobID,State,ExitCode,ElapsedRaw,AllocCPUS,End",
            ],
            universal_newlines=True,
        ).strip()
        print("JOB", root.name, job, accounting)

        results = root / "results"
        if shards is None:
            locations = sorted(path for path in results.glob("*") if path.is_dir())
        else:
            locations = [results / shard for shard in shards] or [results]
        count = 0
        for location in locations:
            status_path = location / "status.json"
            audit_path = location / "input_audit.json"
            failure_path = location / "failure.json"
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
            failure = json.loads(failure_path.read_text()) if failure_path.exists() else None
            responses = len(list((location / "responses").glob("*.json")))
            count += responses
            fields = (root.name, location.name, responses, status.get("status"), audit.get("passed"))
            if report_completion:
                fields += ((location / "completion.json").exists(),)
            print("RESULT", *fields, failure)
        entries.append(dict(root=root.name, job=job, responses=count, sacct=accounting))

    monitor = dict(epoch=time.time(), entries=entries)
    output = base / archive_name
    with ZipFile(str(output), "w", ZIP_DEFLATED) as archive:
        archive.writestr("monitor.json", json.dumps(monitor))
        for name, _ in runs:
            root = base / name
            paths = (
                list(root.glob("*.json")) + list(root.glob("*.jsonl"))
                + list(root.glob("*.py")) + list(root.glob("*.log"))
                + list((root / "results").rglob("*.json"))
            )
            for path in paths:
                if path.is_file():
                    archive.write(str(path), name + "/" + path.relative_to(root).as_posix())

    raw = output.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    print("EXPORT", output.name, len(raw))
    print("SHA256_FIRST32", digest[:32])
    print("SHA256_LAST32", digest[32:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES, help="Archived set of jobs to inspect.")
    args = parser.parse_args()
    runs, filename, report_completion = PROFILES[args.profile]
    collect_snapshot(Path.home(), runs, filename, report_completion=report_completion)


if __name__ == "__main__":
    main()
