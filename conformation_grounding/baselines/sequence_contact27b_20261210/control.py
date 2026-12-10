"""Execute the frozen 27B contact S diagnostic through its original backend."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RUN = "qwen35_27b_bf16_sequence"
JOB = "pb_seq_contact27b_20261210"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify(root=ROOT):
    spec = read(root / "packet.lock.json")
    for name, digest in spec["files"].items():
        require(sha((root / name).read_bytes()) == digest, "packet_changed:" + name)
    protocol = read(root / "protocol.json")
    for name, digest in protocol["inherited_files"].items():
        data = (root / name).read_bytes()
        if name.endswith("extension_runner_20261027.py"):
            data = data.replace(b"'input_track': 'sequence_only'", b"'input_track': 'text_local_CA'")
        require(sha(data) == digest, "inherited_code_changed:" + name)
    require((spec["max_input_tokens"], spec["max_new_tokens"], spec["thinking"]) == (4096, 512, False), "budget_changed")
    requests = rows(root / "requests.jsonl")
    selected = rows(root / "selection.jsonl")
    mapping = {r["request_id"]: r for r in selected}
    require(len(requests) == len(mapping) == 264, "request_denominator")
    require(len({r["question_id"] for r in requests}) == 132, "question_denominator")
    require(len({r["homology_component_id"] for r in requests}) == 132, "original_group_denominator")
    require(spec["runs"][RUN]["request_ids"] == [r["request_id"] for r in requests], "run_selection")
    pair_prompts = {}
    for row in requests:
        info = mapping[row["request_id"]]
        require(row["condition"] == "sequence_only" and row["protocol"] == "single" and row["pool"] == "main_heldout", "wrong_condition")
        require(sha(row["prompt"].encode()) == row["prompt_sha256"], "prompt_hash")
        prefix, raw = row["prompt"].split("\nInput:\n", 1)
        data = json.loads(raw)
        require(set(data) == {"task", "sequence", "query_atoms", "contact_cutoff_angstrom"}, "structure_or_target_in_payload")
        require(sha(prefix.encode()) == info["instruction_sha256"], "instruction_changed")
        require(data["query_atoms"] == info["query_atoms"] and sha(data["sequence"].encode()) == info["sequence_sha256"], "sequence_or_query_changed")
        require(data["task"] == "ca_contact" and data["contact_cutoff_angstrom"] == 8.0, "task_changed")
        pair_prompts.setdefault(row["question_id"], []).append((row["state"], row["prompt_sha256"]))
    require(all(len(v) == 2 and {x[0] for x in v} == {"A", "B"} and len({x[1] for x in v}) == 1 for v in pair_prompts.values()), "A_B_pair_mismatch")
    response_file = root / "runs" / RUN / "responses.jsonl"
    observed = len(rows(response_file)) if response_file.exists() else 0
    return dict(status="prepared_not_executed" if observed == 0 else "response_records_present", observed_model_responses=observed, questions=132, original_homology_groups=132, planned_calls=264,
                checks="all hashes, inherited inference bytes, original budgets, payload allowlist, same-sequence A/B pairing and parent mappings passed")


def submit(minutes, resume):
    import fcntl
    verify()
    with (ROOT / "submission.flock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        active = subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"], "--name=" + JOB, "-o", "%i"], text=True).strip()
        receipt = ROOT / "latest_submission.json"
        if active or (receipt.exists() and not resume):
            print("ALREADY_SUBMITTED", active or read(receipt)["job"])
            return
        if receipt.exists():
            states = subprocess.check_output(["sacct", "-X", "-nP", "-j", read(receipt)["job"], "-o", "State"], text=True).splitlines()
            terminal = {"COMPLETED", "TIMEOUT", "FAILED", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL"}
            require(bool(states) and all(s.strip("|").split()[0] in terminal for s in states if s.strip()), "previous_job_not_terminal")
        command = [str(Path.home() / "proteinvlm_smoke/.venv/bin/python"), "-B", "-u", str(ROOT / "control.py"), "run", "--minutes", str(minutes)]
        args = ["sbatch", "--parsable", "--account=free", "--partition=gpu2Q,gpu4Q,gpu8Q", "--qos=gpuq", "--nodes=1", "--ntasks=1",
                "--cpus-per-task=8", "--gres=gpu:tesla:2", "--mem=96G", "--time=" + str(minutes), "--job-name=" + JOB,
                "--chdir=" + str(ROOT), "--output=" + str(ROOT / "slurm-%j.log"), "--wrap=" + shlex.join(command)]
        job = subprocess.check_output(args, text=True).strip().split(";")[0]
        require(job.isdecimal(), "no_scheduler_job")
        record = dict(job=job, arguments=args, packet_sha256=sha((ROOT / "packet.lock.json").read_bytes()), submitted_at=time.time())
        save(ROOT / ("job-" + job + ".json"), record)
        save(receipt, record)
        print("SUBMITTED", job)


def run(minutes):
    verify()
    require(os.environ.get("SLURM_JOB_NAME") == JOB and os.environ.get("SLURM_JOB_ID", "").isdigit(), "requires_own_Slurm_allocation")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8")
    import torch
    import transformers
    from conformation_grounding import extension_runner_20261027 as runner
    require((str(torch.__version__), transformers.__version__) == ("2.6.0+cu118", "5.19.0"), "environment_differs_from_parent")
    require(torch.cuda.device_count() == 2 and torch.cuda.is_bf16_supported(), "requires_two_GPU_BF16")
    class AuditedBF16Backend(runner.HFBackend):
        def __init__(self, config):
            super().__init__(config)
            require({str(p.device) for p in self.model.parameters()} == {"cuda:0", "cuda:1"}, "model_placement_changed")
            require({str(p.dtype) for p in self.model.parameters()} == {"torch.bfloat16"}, "model_dtype_changed")
    runner.HFBackend = AuditedBF16Backend
    runner.execute(ROOT, RUN, Path.home() / "qwen35_27b_20261027", minutes * 60 - 150)


def collect():
    verify()
    complete = read(ROOT / "runs" / RUN / "completion.json")
    require(complete.get("completed") and complete.get("attempt_records") == 264, "incomplete_run")
    from conformation_grounding import extension_runner_20261027 as runner
    runner.export(ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "submit", "run", "collect"))
    parser.add_argument("--minutes", type=int, default=180)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 3 <= args.minutes <= 1440:
        parser.error("--minutes must be between 3 and 1440")
    if args.action == "verify":
        print(json.dumps(verify(), ensure_ascii=False))
    elif args.action == "submit":
        submit(args.minutes, args.resume)
    elif args.action == "run":
        run(args.minutes)
    else:
        collect()
