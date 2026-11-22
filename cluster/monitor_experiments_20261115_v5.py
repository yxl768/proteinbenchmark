"""Read combined experiment receipts and export their original JSON and logs."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
from zipfile import ZIP_DEFLATED, ZipFile


RUNS = (
    "fab_pocket_qa_20261115", "fab_pocket_retry_20261115",
    "fab_pocket_retry2_20261115", "native_evolllama_20261115",
)
RESULT_DIRECTORIES = ("results", "qa_results", "qa_results_v2")
DOWNLOAD_DIRECTORIES = (
    "download_status", "download_errors", "download_status_stage3", "download_errors_stage3",
)


def collect_snapshot(base):
    receipts = (
        "submission.json", "stage_submission.json", "stage2_submission.json",
        "stage3_submission.json", "stage4_environment_submission.json",
        "stage4_verify_submission.json", "stage5_submission.json", "qa_submission.json",
        "qa_v2_submission.json",
    )

    record = {"observed_epoch": time.time(), "runs": {}}
    for name in RUNS:
        root = base / name
        if not root.exists():
            continue
        run = {"jobs": {}, "results": {}}
        record["runs"][name] = run

        for filename in receipts:
            path = root / filename
            if not path.exists():
                continue
            job = json.loads(path.read_text())["job"].split(";")[0]
            assert job.isdecimal()
            commands = (
                ("queue", ["squeue", "-h", "-j", job, "-o", "%i|%T|%M|%R"]),
                ("accounting", ["sacct", "-n", "-P", "-X", "-j", job, "-o",
                                "JobIDRaw,JobID,State,ExitCode,ElapsedRaw,AllocCPUS,End"]),
            )
            result = {}
            for key, command in commands:
                process = subprocess.run(
                    command, universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
                result[key] = dict(returncode=process.returncode, stdout=process.stdout, stderr=process.stderr)
            run["jobs"][filename] = result
            state = result["queue"]["stdout"].strip() or result["accounting"]["stdout"].strip()
            print("JOB", name, filename, job, state)

        for directory in RESULT_DIRECTORIES:
            for shard in sorted((root / directory).glob("*")):
                if not shard.is_dir():
                    continue
                status_path = shard / "status.json"
                completion_path = shard / "completion.json"
                failure_path = shard / "failure.json"
                status = json.loads(status_path.read_text()) if status_path.exists() else {}
                completion = json.loads(completion_path.read_text()) if completion_path.exists() else None
                failure = json.loads(failure_path.read_text()) if failure_path.exists() else None
                count = len(list((shard / "responses").glob("*.json")))
                run["results"][directory + "/" + shard.name] = dict(
                    status=status, completion=completion, failure=failure, responses=count
                )
                print("RESULT", name, shard.name, count, status.get("status"), status.get("condition"),
                      bool(completion), "FAILED" if failure else "")

        if name == "native_evolllama_20261115":
            run["stage"] = {path.name: json.loads(path.read_text()) for path in root.glob("stage*.json")}
            lock = json.loads((root / "model_manifest.json").read_text())
            downloads = [root / "models" / item["path"] for item in lock["files"]]
            done = sum(path.stat().st_size for path in downloads if path.exists())
            partial = sum(path.stat().st_size for path in (root / "models").rglob("*.partial"))
            print("STAGE_BYTES", done, partial, "OF", sum(item["bytes"] for item in lock["files"]),
                  "COMPLETE", (root / "stage_completion.json").exists(),
                  "FAIL", (root / "stage_failure.json").exists())

    snapshot = base / "experiments_snapshot_v5.zip"
    temporary = snapshot.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
        archive.writestr("monitor.json", json.dumps(record, indent=2) + "\n")
        for name in RUNS:
            root = base / name
            paths = set(root.glob("*.json")) | set(root.glob("*.log"))
            for directory in RESULT_DIRECTORIES + DOWNLOAD_DIRECTORIES:
                paths.update((root / directory).rglob("*.json"))
            for path in sorted(paths):
                archive.write(path, name + "/" + path.relative_to(root).as_posix())
    temporary.replace(snapshot)
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    print("EXPORT", snapshot.name, snapshot.stat().st_size)
    print("SHA256_FIRST32", digest[:32])
    print("SHA256_LAST32", digest[32:])


if __name__ == "__main__":
    collect_snapshot(Path.home())
