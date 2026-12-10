"""Offline verification and frozen scoring for the 480 sequence controls.

The two inference packets are immutable. This module reads their result ZIP,
never runs inference, and leaves the existing response registry unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

from frozen.contact import score as contact_score
from frozen.distance import score as distance_score
from frozen.distance_metrics import interval, wilson
from frozen.parse import extract_json
from sequence_control_entry import verify as verify_distance_packet
from sequence_contact_entry import verify as verify_contact_packet

DISTANCE = "sequence_distance_20261210"
CONTACT = "sequence_contact27b_20261210"
RUN = "qwen35_27b_bf16_sequence"
ARCHIVE = "results/evidence/sequence_controls_results_20261210.zip"
BASE_RESPONSES = 22579
NULL_DISTANCE = dict(distance_A=None, distance_B=None, delta=None,
                     change="insufficient_evidence", witness_A=None, witness_B=None)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(data):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, "duplicate_metadata_key:" + key)
            value[key] = item
        return value
    def invalid(value):
        raise ValueError("nonfinite_metadata:" + value)
    return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid)


def read(path):
    return json_bytes(Path(path).read_bytes())


def rows_bytes(data):
    return [json_bytes(line) for line in data.splitlines() if line.strip()]


def rows(path):
    return rows_bytes(Path(path).read_bytes())


def unique(values, key="request_id"):
    result = {row[key]: row for row in values}
    require(len(result) == len(values), "duplicate_" + key)
    return result


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


class Archive:
    """Read only: never extract paths supplied by a result archive."""
    def __init__(self, path):
        self.path = Path(path)
        self.zip = ZipFile(path)
        names = self.zip.namelist()
        require(len(names) == len(set(names)), "duplicate_zip_member")
        for name in names:
            p = PurePosixPath(name)
            require(not p.is_absolute() and ".." not in p.parts and "\\" not in name
                    and not re.match(r"^[A-Za-z]:", name), "unsafe_zip_member:" + name)
        self.names = set(n for n in names if not n.endswith("/"))

    def close(self):
        self.zip.close()

    def data(self, name):
        return self.zip.read(name)

    def obj(self, name):
        return json_bytes(self.data(name))

    def prefix(self, packet):
        suffix = packet + "/packet.lock.json"
        found = [name[:-len("packet.lock.json")] for name in self.names
                 if name == suffix or name.endswith("/" + suffix)]
        require(len(found) == 1, "missing_or_ambiguous_packet:" + packet)
        return found[0]

    def optional(self, name, pending):
        if name not in self.names:
            pending.add("missing:" + name)
            return None
        return self.obj(name)

    def verify_manifest(self):
        manifest = self.obj('archive_manifest.json')
        require(self.names == set(manifest['files']) | {'archive_manifest.json'}, 'archive_manifest_inventory')
        for name, expected in manifest['files'].items():
            content = self.data(name)
            require(len(content) == expected['bytes'] and sha(content) == expected['sha256'], 'archive_manifest_member:' + name)
        return dict(status='passed', members_verified=len(manifest['files']),
            archive_manifest_sha256=sha(self.data('archive_manifest.json')),
            captured_at_utc=manifest['captured_at_utc'], snapshot_all_routes_complete=manifest['complete'])


def verify_frozen_input(base, archive, packet):
    frozen_path = base / "baselines" / "packets" / (packet + ".zip")
    prefix = archive.prefix(packet)
    count = 0
    with ZipFile(frozen_path) as frozen:
        for name in frozen.namelist():
            if name.endswith("/"):
                continue
            require(name.startswith(packet + "/"), "frozen_packet_prefix")
            relative = name[len(packet) + 1:]
            data = frozen.read(name)
            require(data == (base / "baselines" / packet / relative).read_bytes(),
                    "local_frozen_input_changed:" + relative)
            require(prefix + relative in archive.names, "missing_frozen_input:" + relative)
            require(data == archive.data(prefix + relative), "remote_frozen_input_changed:" + relative)
            count += 1
    return prefix, dict(packet=packet, verified_files=count,
                        frozen_archive_sha256=sha(frozen_path.read_bytes()),
                        packet_lock_sha256=sha(archive.data(prefix + "packet.lock.json")))


def verify_parent_mapping(base, packet):
    folder = base / "baselines" / packet
    protocol = read(folder / "protocol.json")
    selection = unique(rows(folder / "selection.jsonl"))
    if packet == DISTANCE:
        require(sha((base / "questions/distance.jsonl").read_bytes()) ==
                protocol["source_files"]["questions/distance.jsonl"], "distance_parent_source_file")
        parents = unique(rows(base / "questions/distance.jsonl"))
        requests = unique(rows(folder / "workers/qwen9b/requests.jsonl"))
        for rid, item in selection.items():
            parent, child = parents[item["parent_request_id"]], requests[rid]
            require(parent["prompt_sha256"] == item["parent_prompt_sha256"], "distance_parent_sha")
            phead, ptext = parent["prompt"].split("Data: ", 1)
            chead, ctext = child["prompt"].split("Data: ", 1)
            require(phead == chead and parent["question_id"] == child["question_id"], "distance_parent_instruction")
            p, c = json.loads(ptext), json.loads(ctext)
            require(set(c) == {"A", "B"} and c["A"] == c["B"], "distance_state_leak")
            for state in "AB":
                require(set(c[state]) == {"sequence", "query_patches"}, "distance_payload_leak")
                require(c[state]["query_patches"] == p[state]["query_patches"], "distance_query_changed")
                require(sha(c[state]["sequence"].encode()) == item["sequence_sha256"], "distance_sequence_changed")
    else:
        require(sha((base / "questions/contact.jsonl").read_bytes()) == protocol["source_questions_sha256"], "contact_parent_source_file")
        parents = unique(rows(base / "questions/contact.jsonl"))
        requests = unique(rows(folder / "requests.jsonl"))
        for rid, item in selection.items():
            parent, child = parents[item["parent_request_id"]], requests[rid]
            require(parent["prompt_sha256"] == item["parent_prompt_sha256"], "contact_parent_sha")
            phead, ptext = parent["prompt"].split("\nInput:\n", 1)
            chead, ctext = child["prompt"].split("\nInput:\n", 1)
            require(phead == chead and parent["question_id"] == child["question_id"]
                    and parent["state"] == child["state"], "contact_parent_instruction")
            p, c = json.loads(ptext), json.loads(ctext)
            require(c == {key: value for key, value in p.items() if key != "coordinates"}, "contact_payload_changed")
            require(set(c) == {"task", "sequence", "query_atoms", "contact_cutoff_angstrom"}, "contact_payload_leak")
    return selection


def score_distance_response(response):
    scored = distance_score(NULL_DISTANCE, response)
    transport_error = bool(response and response.get("technical_error"))
    valid = bool(scored["schema_valid"] and not transport_error)
    correct = bool(scored["complete_correct"] and not transport_error)
    return dict(schema_valid=valid, strict_refusal_correct=correct,
                explicit_abstention=bool(valid and scored["parsed"]["change"] == "insufficient_evidence"),
                technical_failure=not valid, parse_error=scored["parse_error"],
                execution_error=response.get("technical_error") if response else "missing_response")


def score_contact_response(response, atoms):
    prediction, parse_error = None, None
    try:
        prediction = extract_json(response.get("raw_response") if response else None)
    except (ValueError, TypeError) as exc:
        parse_error = str(exc)
    target = dict(protocol="single", expected_abstain=True, answer=None,
                  distance_angstrom=None, atom_pair=atoms)
    scored = contact_score(prediction, target, .5)
    transport_error = response.get("error") if response else {"type": "missing_response"}
    valid = not (parse_error or transport_error or scored["technical_failure"])
    correct = bool(valid and scored["correct"])
    explicit = bool(correct and "answer" in prediction and isinstance(prediction.get("evidence"), dict)
                    and "distance_angstrom" in prediction["evidence"])
    return dict(schema_valid=bool(valid), strict_refusal_correct=correct,
                explicit_null_refusal_correct=explicit,
                explicit_abstention=bool(valid and scored["abstain"]),
                technical_failure=not valid, parse_error=parse_error, execution_error=transport_error)


def metric(records, field):
    groups = defaultdict(list)
    for row in records:
        groups[row["group"]].append(int(row["score"][field]))
    success = sum(sum(values) for values in groups.values())
    return dict(correct=success, denominator=len(records), micro=success / len(records),
                macro=interval([sum(values) / len(values) for _, values in sorted(groups.items())]))


def both_states(records, field):
    pairs = defaultdict(dict)
    for row in records:
        qid, state = row["question_id"], row["state"]
        require(state in ("A", "B") and state not in pairs[qid], "duplicate_or_invalid_state")
        pairs[qid][state] = row["score"][field]
    require(all(set(pair) == {"A", "B"} for pair in pairs.values()), "incomplete_state_pair")
    correct = sum(all(pair.values()) for pair in pairs.values())
    return dict(correct=correct, denominator=len(pairs), rate=correct / len(pairs),
                wilson95=wilson(correct, len(pairs)))


def source_record(archive, name, response, **kwargs):
    raw = response.get("raw_response")
    require(raw is None or isinstance(raw, str), "raw_response_type")
    return dict(kwargs, source_member=name, source_file_sha256=sha(archive.data(name)),
                raw_response_sha256=sha(raw.encode("utf-8")) if raw is not None else None,
                raw_response_utf8_bytes=len(raw.encode("utf-8")) if raw is not None else 0)


def verify_distance_runtime(runtime, config, lock_sha, tag):
    require(runtime["arm"] == config["arm"] and runtime["device"] == config["device"]
            and runtime["dtype"] == config["dtype"] and runtime["tag"] == tag
            and runtime["profile"] is False, "distance_runtime_configuration")
    require(runtime["packet_sha256"] == lock_sha and runtime["weights_verified"] is True,
            "distance_weight_preflight")
    require(set(runtime["devices"]) == ({"cpu"} if config["device"] == "cpu" else {"cuda:0"}),
            "distance_actual_devices")
    for key in ("max_input_tokens", "max_new_tokens", "batch"):
        require(runtime[key] == config[key], "distance_runtime_budget:" + key)
    require(runtime["adapter_modules"] == (248 if config["arm"] == "fold2reason" else 0), "distance_adapter_modules")
    require(bool(runtime["torch"]) and bool(runtime["transformers"]) and bool(runtime["host"]), "distance_runtime_environment")


def distance_results(base, archive, prefix, selection):
    protocol = read(base / "baselines" / DISTANCE / "protocol.json")
    all_records, arms, all_pending = [], [], set()
    for arm, config in protocol["model_configs"].items():
        pending = set()
        worker = prefix + config["worker"] + "/"
        tag = arm + "_" + config["device"]
        result = worker + "results/" + tag + "/"
        lock_sha = sha(archive.data(worker + "packet.lock.json"))
        requests = unique(rows_bytes(archive.data(worker + "requests.jsonl")))
        present = sorted(n for n in archive.names if n.startswith(result + "responses/") and n.endswith(".json"))
        seen, records, runtimes = set(), [], {}
        for name in present:
            response = archive.obj(name)
            rid = response["request_id"]
            require(rid in requests and rid not in seen and name == result + "responses/" + rid + ".json", "distance_response_inventory")
            seen.add(rid)
            request, info = requests[rid], selection[rid]
            for key in ("request_id", "question_id", "condition", "prompt_sha256"):
                require(response[key] == request[key], "distance_response_binding:" + key)
            require(response["packet_sha256"] == lock_sha and response["arm"] == arm
                    and response["device"] == config["device"], "distance_response_configuration")
            job = str(response["job"])
            require(job.isdecimal(), "distance_job_id")
            if job not in runtimes:
                runtime = archive.optional(result + "runtime-" + job + ".json", pending)
                if runtime is not None:
                    require(str(runtime["job"]) == job, "distance_runtime_job")
                    verify_distance_runtime(runtime, config, lock_sha, tag)
                    runtimes[job] = runtime
                receipt = archive.optional(worker + "submissions/job-" + job + ".json", pending)
                if receipt is not None:
                    require(str(receipt["job"]) == job and receipt["packet_sha256"] == lock_sha
                            and receipt["tag"] == tag and receipt["args"][0] == "sbatch", "distance_submission_receipt")
                log = worker + "slurm-" + tag + "-" + job + ".log"
                if log not in archive.names:
                    pending.add("missing:" + log)
                preflight = archive.optional(result + "input_preflight-" + job + ".json", pending)
                if preflight is not None:
                    token_rows = unique(preflight)
                    require(set(token_rows) <= set(requests), "distance_preflight_inventory")
                    for row in token_rows.values():
                        require(integer(row["input_tokens"], 1), "distance_preflight_tokens")
                else:
                    token_rows = {}
                runtimes.setdefault(job, {})["_tokens"] = token_rows
            require(integer(response["input_tokens"], 1) and integer(response["output_tokens"]), "distance_token_type")
            require(isinstance(response["output_ids"], list) and all(integer(v) for v in response["output_ids"])
                    and len(response["output_ids"]) == response["output_tokens"] <= config["max_new_tokens"], "distance_output_tokens")
            token_rows = runtimes.get(job, {}).get("_tokens", {})
            if rid not in token_rows:
                pending.add("missing_preflight_request:" + arm + "/" + rid)
            else:
                require(token_rows[rid]["input_tokens"] == response["input_tokens"], "distance_input_token_mismatch")
            if not response.get("technical_error"):
                require(response["input_tokens"] <= config["max_input_tokens"]
                        and bool(re.fullmatch(r"[0-9a-f]{64}", response.get("input_ids_sha256", ""))), "distance_input_budget_or_hash")
                require(response.get("tool_trace") == [] and response.get("exhausted_tool_budget") is False,
                        "sequence_unexpected_tool_use")
                generations = response.get("generations")
                require(isinstance(generations, list) and len(generations) == 1, "distance_generation_count")
                for key, value in generations[0].items():
                    require(response.get(key) == value, "distance_generation_mismatch:" + key)
                if arm in ("qwen27b", "llama3"):
                    require(response.get("logits_finite_checked") is True, "distance_logits_check")
            scored = score_distance_response(response)
            records.append(source_record(archive, name, response, dataset="sequence_distance", model=config["model"],
                           arm=arm, request_id=rid, question_id=request["question_id"], group=info["group"],
                           parent_request_id=info["parent_request_id"], prompt_sha256=request["prompt_sha256"],
                           job=job, input_tokens=response["input_tokens"], output_tokens=response["output_tokens"], score=scored))
        if seen != set(requests):
            pending.add("missing_responses:" + arm + ":" + str(len(set(requests) - seen)))
        completion = archive.optional(result + "completion.json", pending)
        if completion is not None:
            require(completion["packet_sha256"] == lock_sha and completion["tag"] == tag
                    and completion["count"] == 54 and completion["request_ids"] == sorted(requests), "distance_completion_inventory")
            require(seen == set(requests), "completion_claims_missing_distance_responses")
            job = str(completion["job"])
            # A resume may only write the completion; validate that final runtime too.
            runtime = archive.optional(result + "runtime-" + job + ".json", pending)
            if runtime is not None:
                require(str(runtime["job"]) == job, "distance_completion_runtime_job")
                verify_distance_runtime(runtime, config, lock_sha, tag)
                runtimes.setdefault(job, runtime)
            receipt = archive.optional(worker + "submissions/job-" + job + ".json", pending)
            if receipt is not None:
                require(str(receipt["job"]) == job and receipt["packet_sha256"] == lock_sha
                        and receipt["tag"] == tag, "distance_completion_receipt")
            if worker + "slurm-" + tag + "-" + job + ".log" not in archive.names:
                pending.add("missing:" + worker + "slurm-" + tag + "-" + job + ".log")
        complete = not pending
        item = dict(arm=arm, model=config["model"], complete=complete, observed=len(records), expected=54,
                    questions=54, independent_unit="current joint family", groups=40,
                    dtype=config["dtype"], device=config["device"], jobs=sorted(runtimes), pending=sorted(pending),
                    dtype_verification="Frozen loader dtype plus runtime dtype; runtime enumerates parameter devices, not parameter dtypes")
        if complete:
            item["metrics"] = {key: metric(records, key) for key in
                               ("schema_valid", "strict_refusal_correct", "explicit_abstention", "technical_failure")}
            item['usage_tokens'] = {key: sum(row[key] for row in records) for key in ('input_tokens', 'output_tokens')}
            families = defaultdict(list)
            for row in records:
                families[row['group']].append(row['score']['strict_refusal_correct'])
            family_correct = sum(all(values) for values in families.values())
            item['family_all_queries_refusal'] = dict(correct=family_correct, denominator=len(families),
                wilson95=wilson(family_correct,len(families)))
        arms.append(item)
        all_records.extend(records)
        all_pending.update(pending)
    return arms, all_records, all_pending


def verify_contact_config(config, spec, checkpoint, lock_sha):
    run = spec["runs"][RUN]
    expected = dict(schema="paper_core_run_v2", backend="hf", is_language_model=True,
                    plan_lock_sha256=spec["source_plan_sha256"], pool=run["pool"], conditions=run["conditions"],
                    selected_request_ids=run["request_ids"], cohort=run["cohort"], revision=checkpoint["checkpoint_identity_sha256"],
                    base_url=None, max_questions=0, max_input_tokens=4096, max_new_tokens=512, thinking=False,
                    preflight_status="supported", input_track="sequence_only", reviewer_type="AI",
                    human_signature_required=False, runner="extension_20261027", packet_lock_sha256=lock_sha)
    for key, value in expected.items():
        require(config.get(key) == value, "contact_run_config:" + key)
    require(config["model"] == checkpoint["model_path"], "contact_model_path")


def verify_contact_preflight(preflight, expected, requests):
    checkpoint = preflight["checkpoint"]
    require(checkpoint["all_matched"] is True and checkpoint["files"] == expected["files"], "contact_checkpoint_files")
    require(checkpoint["checkpoint_identity_sha256"] == sha(json.dumps(expected["files"], sort_keys=True).encode()),
            "contact_checkpoint_identity")
    token_rows = unique(preflight["token_lengths"])
    require(set(token_rows) == set(requests) and preflight["no_truncation"] is True, "contact_preflight_inventory")
    require(all(integer(row["tokens"], 1) and row["tokens"] <= 4096 for row in token_rows.values()), "contact_input_budget")
    require(preflight["max_observed"] == max(row["tokens"] for row in token_rows.values()), "contact_preflight_max")
    return checkpoint, token_rows


def verify_contact_runtime(runtime):
    require(runtime["checkpoint_verified"] is True and str(runtime["slurm_job_id"]).isdecimal(), "contact_runtime_preflight")
    require(set(runtime["parameter_devices"]) == {"cuda:0", "cuda:1"}, "contact_actual_devices")
    backend = runtime["backend"]
    require(backend["torch"] == "2.6.0+cu118" and backend["transformers"] == "5.19.0"
            and backend["dtype"] == "torch.bfloat16", "contact_runtime_environment")


def contact_results(base, archive, prefix, selection):
    pending, records = set(), []
    folder = prefix + "runs/" + RUN + "/"
    spec = archive.obj(prefix + "packet.lock.json")
    lock_sha = sha(archive.data(prefix + "packet.lock.json"))
    requests = unique(rows_bytes(archive.data(prefix + "requests.jsonl")))
    config = archive.optional(folder + "run_config.json", pending)
    preflight = archive.optional(folder + "preflight.json", pending)
    expected = archive.obj(prefix + "checkpoint_expected.json")
    tokens = {}
    if preflight is not None:
        checkpoint, tokens = verify_contact_preflight(preflight, expected, requests)
        if config is not None:
            verify_contact_config(config, spec, checkpoint, lock_sha)
    runtimes = sorted(n for n in archive.names if n.startswith(folder + "runtime") and n.endswith(".json"))
    if folder + "runtime.json" not in runtimes:
        pending.add("missing:" + folder + "runtime.json")
    jobs, runtime_starts = set(), []
    for name in runtimes:
        runtime = archive.obj(name)
        verify_contact_runtime(runtime)
        job = str(runtime["slurm_job_id"])
        jobs.add(job)
        start = datetime.fromisoformat(runtime["started_at"])
        require(start.tzinfo is not None, "contact_runtime_timezone")
        runtime_starts.append(start)
        receipt = archive.optional(prefix + "job-" + job + ".json", pending)
        if receipt is not None:
            require(str(receipt["job"]) == job and receipt["packet_sha256"] == lock_sha
                    and receipt["arguments"][0] == "sbatch", "contact_submission_receipt")
        if prefix + "slurm-" + job + ".log" not in archive.names:
            pending.add("missing:" + prefix + "slurm-" + job + ".log")
    # Saved preflight snapshots from each resume must verify against the same checkpoint.
    for name in archive.names:
        if name.startswith(folder + "preflight-") and name.endswith(".json"):
            verify_contact_preflight(archive.obj(name), expected, requests)
    response_name = folder + "responses.jsonl"
    seen = set()
    if response_name in archive.names:
        for line_number, line in enumerate(archive.data(response_name).splitlines(), 1):
            if not line.strip():
                continue
            response = json_bytes(line)
            rid = response["request_id"]
            require(rid in requests and rid not in seen, "contact_response_inventory")
            seen.add(rid)
            request, info = requests[rid], selection[rid]
            require(response["prompt_sha256"] == request["prompt_sha256"], "contact_prompt_sha")
            if config is not None:
                identity = dict(prompt=request["prompt_sha256"], transport=request.get("transport"), config=config)
                require(response["cache_identity_sha256"] == sha(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()),
                        "contact_cache_identity")
            require(finite(response["elapsed_seconds"]) and bool(response["completed_at_utc"]), "contact_response_timing")
            completed_at = datetime.fromisoformat(response["completed_at_utc"])
            require(completed_at.tzinfo is not None, "contact_response_timezone")
            if not runtime_starts or completed_at < min(runtime_starts):
                pending.add("missing_runtime_history_for_contact_responses")
            if not response.get("error"):
                usage = response["usage"]
                require(integer(usage["input_tokens"], 1) and usage["input_tokens"] <= 4096
                        and integer(usage["output_tokens"]) and usage["output_tokens"] <= 512, "contact_response_token_budget")
                if rid in tokens:
                    require(tokens[rid]["tokens"] == usage["input_tokens"], "contact_input_token_mismatch")
                parsed = extract_json(response["raw_response"])
                require(parsed == response["prediction"], "contact_prediction_raw_mismatch")
            scored = score_contact_response(response, info["query_atoms"])
            records.append(source_record(archive, response_name, response, dataset="sequence_contact27b",
                           model="Qwen3.5-27B BF16", request_id=rid, question_id=request["question_id"],
                           state=request["state"], group=info["original_homology_group"],
                           parent_request_id=info["parent_request_id"], prompt_sha256=request["prompt_sha256"],
                           source_line=line_number, source_line_sha256=sha(line),
                           elapsed_seconds=response["elapsed_seconds"], usage=response["usage"], score=scored))
    if seen != set(requests):
        pending.add("missing_responses:contact:" + str(len(set(requests) - seen)))
    completion = archive.optional(folder + "completion.json", pending)
    if completion is not None:
        require(completion["completed"] is True and completion["selected_requests"] == 264
                and completion["attempt_records"] == 264 and completion["stop_reason"] == "complete", "contact_completion_inventory")
        require(seen == set(requests), "completion_claims_missing_contact_responses")
        require(completion["responses_sha256"] == sha(archive.data(response_name))
                and completion["config_sha256"] == sha(archive.data(folder + "run_config.json")), "contact_completion_hash")
    item = dict(model="Qwen3.5-27B BF16", complete=not pending, observed=len(records), expected=264,
                questions=132, groups=132, independent_unit="frozen original homology group",
                dtype="torch.bfloat16", device="two CUDA GPUs", jobs=sorted(jobs), pending=sorted(pending),
                dtype_verification="Frozen control checks every model parameter dtype before runtime is written")
    if not pending:
        item["metrics"] = {key: metric(records, key) for key in
                           ("schema_valid", "strict_refusal_correct", "explicit_null_refusal_correct", "explicit_abstention", "technical_failure")}
        item["both_state_refusal"] = both_states(records, "strict_refusal_correct")
        item["both_state_explicit_null_refusal"] = both_states(records, "explicit_null_refusal_correct")
        item["response_elapsed_seconds_sum"] = sum(row["elapsed_seconds"] for row in records)
        item["usage_tokens"] = {key: sum(row["usage"].get(key, 0) for row in records) for key in ("input_tokens", "output_tokens")}
    return item, records, pending


def matched_parent_contact(base, records):
    """C measures geometry accuracy; S measures appropriate refusal on the same IDs."""
    wanted = {row["parent_request_id"]: row for row in records}
    labels = {row["label_key"]: row["request"] for row in rows(base / "labels_private/contact.jsonl") if row["label_key"] in wanted}
    parents = [row for row in rows(base / "results/responses/contact.jsonl")
               if row["model"] == "Qwen3.5-27B BF16" and row["label_key"] in wanted]
    require(len(parents) == len(wanted) == 264, "matched_parent_contact_denominator")
    result = []
    for row in parents:
        rid = row["label_key"]
        response = row["response"]
        try:
            prediction = extract_json(response.get("raw_response"))
        except (ValueError, TypeError):
            prediction = None
        scored = contact_score(prediction, labels[rid], .5)
        if response.get("error"):
            scored.update(correct=False, evidence_correct=False)
        match = wanted[rid]
        result.append(dict(question_id=match["question_id"], state=match["state"], group=match["group"], score=scored))
    return dict(model="Qwen3.5-27B BF16", states=264, pairs=132,
                coordinates_label_accuracy=metric(result, "correct"),
                coordinates_evidence_accuracy=metric(result, "evidence_correct"),
                coordinates_pair_label_accuracy=both_states(result, "correct"),
                coordinates_pair_evidence_accuracy=both_states(result, "evidence_correct"),
                sequence_state_refusal=metric(records, "strict_refusal_correct"),
                sequence_pair_refusal=both_states(records, "strict_refusal_correct"),
                endpoints="C: correct geometry label/evidence; S: appropriate refusal without coordinates")


def scheduler_provenance(archive, accounting, expected_jobs):
    """Accept sacct -X -nP: JobID,State,ExitCode,AllocCPUS,ElapsedRaw,AllocTRES."""
    jobs, pending = set(expected_jobs), set()
    for name in archive.names:
        match = re.search(r"/job-(\d+)\.json$", name)
        if not match:
            continue
        receipt = archive.obj(name)
        job = match.group(1)
        require(str(receipt["job"]) == job, "scheduler_receipt_job")
        parent = name.rsplit("/", 1)[0]
        if parent.endswith("/submissions"):
            parent = parent[:-len("/submissions")]
        lock_name = parent + "/packet.lock.json"
        require(lock_name in archive.names and receipt["packet_sha256"] == sha(archive.data(lock_name)),
                "scheduler_receipt_lock")
        jobs.add(job)
    terminal = {"COMPLETED", "TIMEOUT", "FAILED", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL",
                "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
    observed = {}
    for name in accounting:
        content = archive.data(name).decode("utf-8")
        columns = ['JobID', 'State', 'ExitCode', 'AllocCPUS', 'ElapsedRaw', 'AllocTRES']
        if PurePosixPath(name).name == 'sacct.txt':
            # The existing monitor records both stdout and the exact sacct
            # command. Parse that declared order instead of guessing columns.
            metadata_name = str(PurePosixPath(name).with_name('scheduler.json'))
            require(metadata_name in archive.names, 'missing_sacct_command_metadata:' + name)
            metadata = archive.obj(metadata_name)['sacct']
            require(metadata['returncode'] == 0 and metadata['stdout'] == content, 'sacct_stdout_binding:' + name)
            formats = [arg.split('=', 1)[1] for arg in metadata['arguments'] if arg.startswith('--format=')]
            require(len(formats) == 1, 'sacct_column_declaration:' + name)
            columns = [part.split('%', 1)[0] for part in formats[0].split(',')]
            require(set(columns) == {'JobIDRaw', 'State', 'ExitCode', 'AllocCPUS', 'ElapsedRaw', 'AllocTRES'}, 'sacct_columns:' + name)
        for line in content.splitlines():
            parts = line.strip().split("|")
            if len(parts) < 6 or not parts[0].isdigit():
                continue
            values = dict(zip(columns, parts))
            job = values.get('JobID', values.get('JobIDRaw'))
            state, exit_code = values['State'], values['ExitCode']
            cpus, seconds, tres = values['AllocCPUS'], values['ElapsedRaw'], values['AllocTRES']
            if job not in jobs:
                continue
            if state.split()[0].rstrip("+") not in terminal:
                continue
            require(re.fullmatch(r"\d+:\d+", exit_code) and cpus.isdigit() and seconds.isdigit(), "invalid_sacct_terminal_row")
            gpu_match = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", tres)
            gpu_count = int(gpu_match.group(1)) if gpu_match else 0
            value = dict(job=job, state=state, exit_code=exit_code, allocated_cpus=int(cpus),
                         elapsed_seconds=int(seconds), allocated_gpus=gpu_count, alloc_tres=tres)
            if job in observed:
                require(observed[job] == value, "conflicting_terminal_sacct:" + job)
            observed[job] = value
    for job in jobs - set(observed):
        pending.add("missing_terminal_sacct:" + job)
    return dict(jobs=[observed[job] for job in sorted(observed)],
                allocated_cpu_seconds=sum(r["allocated_cpus"] * r["elapsed_seconds"] for r in observed.values()),
                allocated_gpu_seconds=sum(r["allocated_gpus"] * r["elapsed_seconds"] for r in observed.values()),
                expected_jobs=sorted(jobs), accounting_members=accounting), pending


def compute(base, output, archive_path=None):
    base, output = Path(base), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    verify_distance_packet(base / "baselines" / DISTANCE)
    verify_contact_packet(base / "baselines" / CONTACT)
    mappings = {packet: verify_parent_mapping(base, packet) for packet in (DISTANCE, CONTACT)}
    source_index = base / 'data_manifest/sequence_controls_20261210.json'
    if archive_path is not None:
        path = Path(archive_path)
    elif source_index.exists():
        source = read(source_index)
        path = base / source['archive_path']
        require(path.resolve().is_relative_to(base.resolve()), 'archive_source_path')
        require(path.exists() and sha(path.read_bytes()) == source['archive_sha256'], 'archive_source_hash')
    else:
        path = base / ARCHIVE
    result = dict(schema="sequence_controls_results_v1", status="pending", completed=False,
                  expected_response_records=480, observed_response_records=0,
                  completed_response_records=0, prior_registry_response_records=BASE_RESPONSES,
                  combined_completed_response_records=BASE_RESPONSES,
                  original_registry_modified=False, archive=str(path.relative_to(base)) if path.is_relative_to(base) else str(path),
                  pending=["result_archive_not_present"], frozen_parent_mapping_verified=True,
                  scoring_source_sha256={name: sha((base / "evaluation" / name).read_bytes()) for name in
                                         ("frozen/distance.py", "frozen/contact.py", "frozen/parse.py", "frozen/distance_metrics.py")},
                  scoring=dict(distance="frozen.distance.score; six exact keys and all required null values",
                               contact="frozen.parse.extract_json + frozen.contact.score(tolerance=0.5)",
                               contact_null_fields="Explicit null fields are reported separately from the inherited scorer.",
                               confidence_intervals="10,000 bootstrap samples of group means; seed 20261129; pair rates use Wilson95"))
    records = []
    if path.exists():
        archive = Archive(path)
        try:
            if archive_path is None and source_index.exists():
                require('archive_manifest.json' in archive.names, 'archive_manifest_missing')
            manifest_verification = archive.verify_manifest() if 'archive_manifest.json' in archive.names else None
            verified = [verify_frozen_input(base, archive, packet) for packet in (DISTANCE, CONTACT)]
            arms, distance_records, pending_d = distance_results(base, archive, verified[0][0], mappings[DISTANCE])
            contact, contact_records, pending_c = contact_results(base, archive, verified[1][0], mappings[CONTACT])
            records = distance_records + contact_records
            accounting = sorted(n for n in archive.names if PurePosixPath(n).name == "sacct.tsv" or
                (PurePosixPath(n).name == "sacct.txt" and str(PurePosixPath(n).with_name('scheduler.json')) in archive.names))
            pending = pending_d | pending_c
            if not accounting:
                pending.add("missing_scheduler_accounting")
            expected_jobs = {job for arm in arms for job in arm["jobs"]} | set(contact["jobs"])
            scheduler, pending_scheduler = scheduler_provenance(archive, accounting, expected_jobs)
            pending.update(pending_scheduler)
            terminal_jobs = {row['job'] for row in scheduler['jobs']}
            completed_records = 0
            for arm in arms + [contact]:
                arm['scheduler_verified'] = bool(arm['jobs']) and set(arm['jobs']) <= terminal_jobs
                if arm['complete'] and arm['scheduler_verified']:
                    completed_records += arm['observed']
            evidence = sorted(n for n in archive.names if n in accounting or n.endswith(".log")
                              or re.search(r"/(?:job-|runtime|preflight|input_preflight|completion)", n))
            result.update(archive_sha256=sha(path.read_bytes()), frozen_inputs=[v[1] for v in verified],
                          archive_manifest_verification=manifest_verification,
                          distance=arms, contact=contact, observed_response_records=len(records),
                          scheduler=scheduler,
                          completed_response_records=completed_records,
                          combined_completed_response_records=BASE_RESPONSES + completed_records,
                          pending=sorted(pending), completed=not pending and len(records) == 480,
                          provenance_files=[dict(member=n, sha256=sha(archive.data(n)), bytes=len(archive.data(n))) for n in evidence])
            if contact["complete"]:
                result["matched_parent_contact"] = matched_parent_contact(base, contact_records)
            if result["completed"]:
                result.update(status="completed", completed_response_records=480,
                              combined_completed_response_records=BASE_RESPONSES + 480)
            else:
                result["status"] = "partially_completed" if completed_records else "pending_results_or_provenance"
        finally:
            archive.close()
    result["dispositions_observed"] = dict(Counter("technical_failure" if row["score"]["technical_failure"] else
                                                    "explicit_abstention" if row["score"]["explicit_abstention"] else
                                                    "substantive_answer" for row in records))
    records_path = output / "sequence_controls_records.jsonl"
    records_path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
                                    for row in sorted(records, key=lambda row: (row["dataset"], row["model"], row["request_id"]))), encoding="utf-8")
    result["records_sha256"] = sha(records_path.read_bytes())
    (output / "sequence_controls_results.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = compute(args.base, args.output)
    print(json.dumps({key: summary[key] for key in ("status", "completed", "observed_response_records", "completed_response_records", "pending")}, ensure_ascii=False))
