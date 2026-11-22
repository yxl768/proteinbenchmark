"""Read Slurm status and export result archives for the CPU prefill retries."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from zipfile import ZIP_STORED, ZipFile


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def collect_snapshot(base, directory, prefix, *, bundle=False):
    root = base / directory
    output = base / "remaining_monitor_20261113"
    report = dict(
        time_utc=datetime.now(timezone.utc).isoformat(),
        submission=read_json(root / "submission.json"),
        shards={},
    )
    shards = range(3)
    for index in shards:
        shard = root / "results" / str(index)
        report["shards"][str(index)] = dict(
            status=read_json(shard / "status.json"),
            responses=len(list((shard / "responses").glob("*.json"))),
            validation=read_json(shard / "prefill_validation.json"),
            completion=read_json(shard / "completion.json"),
            failure=read_json(shard / "failure.json"),
        )
    if report["submission"]:
        job = report["submission"]["job"].split(";")[0]
        commands = (
            ("queue", ["squeue", "-h", "-j", job, "-o", "%i|%T|%M|%R"]),
            ("accounting", ["sacct", "-n", "-P", "-j", job,
                            "--format=JobID,State,ExitCode,Elapsed,AllocCPUS,AllocTRES"]),
        )
        for label, command in commands:
            process = subprocess.run(command, capture_output=True, text=True, timeout=20)
            report[label] = dict(code=process.returncode, stdout=process.stdout, stderr=process.stderr)

    raw = json.dumps(report, allow_nan=False)
    (output / (prefix + "_progress.json")).write_text(raw + "\n")
    print(raw, flush=True)
    if not bundle:
        return

    destination = output / (prefix + "_results.zip")
    temporary = destination.with_suffix(".tmp")
    receipts = []
    with ZipFile(temporary, "w", ZIP_STORED) as archive:
        for index in shards:
            shard_name = f"shard_{index}_results.zip"
            path = root / shard_name
            if path.exists():
                data = path.read_bytes()
                member = "pocket_" + shard_name
                archive.writestr(member, data)
                receipts.append(dict(
                    shard=index, name=member, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
                ))
        archive.writestr("progress.json", raw)
        archive.writestr("archive_receipts.json", json.dumps(receipts))
    temporary.replace(destination)
    print("POCKET_BUNDLE", destination.stat().st_size, hashlib.sha256(destination.read_bytes()).hexdigest(),
          flush=True)
