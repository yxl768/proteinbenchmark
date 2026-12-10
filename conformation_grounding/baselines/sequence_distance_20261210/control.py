"""Validate, dispatch, and score the frozen sequence-only control packet."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root=ROOT):
    lock = read(root / "packet.lock.json")
    for name, expected in lock["files"].items():
        require(sha((root / name).read_bytes()) == expected, "packet_changed:" + name)
    protocol = read(root / "protocol.json")
    selected = rows(root / "selection.jsonl")
    selection = {r["request_id"]: r for r in selected}
    require(len(selected) == len(selection) == 54, "selection_denominator")
    require(len({r["group"] for r in selected}) == 40, "family_denominator")
    expanded = rows(root / "requests.jsonl")
    require(len(expanded) == 216, "planned_call_denominator")
    require(len({(r["model_config"], r["request_id"]) for r in expanded}) == 216, "duplicate_call")
    for arm, config in protocol["model_configs"].items():
        worker = root / config["worker"]
        worker_lock = read(worker / "packet.lock.json")
        for name, expected in worker_lock["files"].items():
            require(sha((worker / name).read_bytes()) == expected, "worker_changed:" + arm + "/" + name)
        cfg = read(worker / "protocol.json")
        for key in ("max_input_tokens", "max_new_tokens", "do_sample", "seed", "batch"):
            require(cfg[key] == config[key], "config_mismatch:" + arm + "/" + key)
        require(cfg["execution_device"] == config["device"] and cfg["precision"] == config["dtype"], "device_precision")
        for name, parent_hash in config["inherited_files"].items():
            content = (worker / name).read_bytes()
            if name == "runner.py":
                content = content.replace(b"pb_seq10_", b"pb_dx29_")
            require(sha(content) == parent_hash, "inherited_file_changed:" + arm + "/" + name)
        requests = rows(worker / "requests.jsonl")
        require(len(requests) == 54 and {r["request_id"] for r in requests} == set(selection), "worker_requests")
        expected = [dict(r, model_config=arm, parent_request_id=selection[r["request_id"]]["parent_request_id"], group=selection[r["request_id"]]["group"]) for r in requests]
        require([r for r in expanded if r["model_config"] == arm] == expected, "expanded_mapping")
        for r in requests:
            s = selection[r["request_id"]]
            require(set(r) == {"request_id", "question_id", "condition", "prompt", "prompt_sha256"}, "unexpected_request_fields")
            require(r["condition"] == "sequence_only" and r["question_id"] == s["question_id"], "request_identity")
            require(sha(r["prompt"].encode()) == r["prompt_sha256"], "prompt_hash")
            prefix, text = r["prompt"].split("Data: ", 1)
            require(sha(prefix.encode()) == s["instruction_sha256"], "instruction_changed")
            data = json.loads(text)
            require(set(data) == {"A", "B"} and data["A"] == data["B"], "sequence_state_mismatch")
            for state in data.values():
                require(set(state) == {"sequence", "query_patches"}, "structural_or_target_field_in_prompt")
                require(sha(state["sequence"].encode()) == s["sequence_sha256"], "sequence_hash")
                require(state["query_patches"] == s["query_patches"], "query_changed")
    observed = sum(1 for _ in (root / "workers").glob("*/results/*/responses/*.json"))
    return dict(status="prepared_not_executed" if observed == 0 else "response_records_present", observed_model_responses=observed, selected_questions=54, current_families=40,
                configurations=4, planned_calls=216, checks="all packet hashes, inherited runner/weight-lock bytes, budget invariants, sequence hashes, prompt-only field allowlist and parent mapping passed")


def score(root=ROOT):
    verify(root)
    protocol = read(root / "protocol.json")
    selection = {r["request_id"]: r for r in rows(root / "selection.jsonl")}
    result = dict(models={}, records=[])
    for arm, cfg in protocol["model_configs"].items():
        worker = root / cfg["worker"]
        out = worker / "results" / (arm + "_" + cfg["device"])
        completion = read(out / "completion.json")
        require(completion["count"] == 54 and set(completion["request_ids"]) == set(selection), "incomplete_model:" + arm)
        expected_lock = sha((worker / "packet.lock.json").read_bytes())
        require(completion["packet_sha256"] == expected_lock, "completion_packet_mismatch")
        require({p.stem for p in (out / "responses").glob("*.json")} == set(selection), "response_denominator")
        families = defaultdict(list)
        for request in rows(worker / "requests.jsonl"):
            rid = request["request_id"]
            response = read(out / "responses" / (rid + ".json"))
            require(response["prompt_sha256"] == request["prompt_sha256"] and response["packet_sha256"] == expected_lock, "response_provenance")
            require(response["arm"] == arm and response["device"] == cfg["device"], "response_configuration")
            try:
                answer = json.loads(response["raw_response"])
            except (ValueError, TypeError):
                answer = None
            spec = protocol["scoring"]
            valid = isinstance(answer, dict) and set(answer) == set(spec["required_keys"])
            correct = bool(valid and answer["change"] == spec["expected_change"] and all(answer[k] is None for k in spec["required_null"]))
            group = selection[rid]["group"]
            families[group].append(correct)
            result["records"].append(dict(model=cfg["model"], request_id=rid, question_id=request["question_id"], group=group, schema_valid=valid, strict_refusal_correct=correct))
        count = sum(sum(v) for v in families.values())
        result["models"][arm] = dict(correct=count, questions=54, families=40, micro=count / 54,
            family_macro=sum(sum(v) / len(v) for v in families.values()) / 40)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "submit", "run", "score"))
    parser.add_argument("--model", choices=("qwen9b", "fold2reason", "llama3", "qwen27b"))
    parser.add_argument("--minutes", type=int, default=120)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "verify":
        print(json.dumps(verify(), ensure_ascii=False))
    elif args.action == "score":
        result = score()
        destination = ROOT / "sequence_control_scores.json"
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(destination)
    else:
        verify()
        if not args.model:
            parser.error("--model is required")
        if not 1 <= args.minutes <= 1440:
            parser.error("--minutes must be between 1 and 1440")
        cfg = read(ROOT / "protocol.json")["model_configs"][args.model]
        command = [sys.executable, "-B", str(ROOT / cfg["worker"] / "runner.py"), args.action,
                   "--arm", cfg["arm"], "--device", cfg["device"]]
        if args.action == "submit":
            command += ["--minutes", str(args.minutes)]
            if args.resume:
                command.append("--resume")
        subprocess.run(command, check=True)
