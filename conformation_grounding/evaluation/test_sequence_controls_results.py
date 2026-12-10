"""Offline importer tests. Synthetic responses exist only in temporary fixtures."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
from zipfile import ZipFile, ZIP_DEFLATED

import sequence_controls_results as module


BASE = Path(__file__).resolve().parents[1]


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def fixture_files():
    """480 clearly synthetic records, derived only from immutable request IDs."""
    files = {}
    outer = "sequence_controls_20261210/"
    for packet in (module.DISTANCE, module.CONTACT):
        with ZipFile(BASE / "baselines/packets" / (packet + ".zip")) as source:
            files.update({outer + n: source.read(n) for n in source.namelist() if not n.endswith("/")})
    protocol = module.read(BASE / "baselines" / module.DISTANCE / "protocol.json")
    accounting = []
    for index, (arm, config) in enumerate(protocol["model_configs"].items(), 1):
        worker = outer + module.DISTANCE + "/" + config["worker"] + "/"
        tag = arm + "_" + config["device"]
        result = worker + "results/" + tag + "/"
        job = str(1000 + index)
        lock_sha = module.sha(files[worker + "packet.lock.json"])
        requests = module.rows_bytes(files[worker + "requests.jsonl"])
        runtime = dict(job=job, tag=tag, arm=arm, device=config["device"], profile=False,
                       dtype=config["dtype"], host="SYNTHETIC_TEST_FIXTURE", torch="test", transformers="test",
                       packet_sha256=lock_sha, started=1, loaded=2, weights_verified=True,
                       max_input_tokens=config["max_input_tokens"], max_new_tokens=config["max_new_tokens"], batch=config["batch"],
                       devices=["cpu"] if arm == "qwen27b" else ["cuda:0"], adapter_modules=248 if arm == "fold2reason" else 0)
        files[result + "runtime-" + job + ".json"] = encoded(runtime)
        files[result + "input_preflight-" + job + ".json"] = encoded([dict(request_id=r["request_id"], input_tokens=10) for r in requests])
        files[worker + "submissions/job-" + job + ".json"] = encoded(dict(job=job, tag=tag, args=["sbatch", "TEST_FIXTURE"], packet_sha256=lock_sha))
        files[worker + "slurm-" + tag + "-" + job + ".log"] = b"SYNTHETIC TEST FIXTURE\n"
        for request in requests:
            generation = dict(raw_response=json.dumps(module.NULL_DISTANCE), output_ids=[1, 2], output_tokens=2,
                              input_tokens=10, input_ids_sha256="0" * 64, batch_seconds=1.0)
            if arm in ("qwen27b", "llama3"):
                generation["logits_finite_checked"] = True
            response = {key: value for key, value in request.items() if key != "prompt"}
            response.update(generation)
            response.update(tool_trace=[], generations=[generation], exhausted_tool_budget=False,
                            arm=arm, device=config["device"], job=job, packet_sha256=lock_sha)
            files[result + "responses/" + request["request_id"] + ".json"] = encoded(response)
        files[result + "completion.json"] = encoded(dict(job=job, tag=tag, packet_sha256=lock_sha,
                                                        count=54, request_ids=sorted(r["request_id"] for r in requests), finished=3))
        accounting.append(job + "|COMPLETED|0:0|8|100|cpu=8,gres/gpu=" + ("0" if arm == "qwen27b" else "1") + "|\n")
    prefix = outer + module.CONTACT + "/"
    folder = prefix + "runs/" + module.RUN + "/"
    spec = module.json_bytes(files[prefix + "packet.lock.json"])
    lock_sha = module.sha(files[prefix + "packet.lock.json"])
    requests = module.rows_bytes(files[prefix + "requests.jsonl"])
    expected = module.json_bytes(files[prefix + "checkpoint_expected.json"])
    checkpoint = dict(files=expected["files"], all_matched=True, model_path="/SYNTHETIC_TEST_FIXTURE/model",
                      checkpoint_identity_sha256=module.sha(json.dumps(expected["files"], sort_keys=True).encode()),
                      checked_at_utc="2026-12-10T00:00:00+00:00")
    run = spec["runs"][module.RUN]
    config = dict(schema="paper_core_run_v2", backend="hf", is_language_model=True,
                  plan_lock_sha256=spec["source_plan_sha256"], pool=run["pool"], conditions=run["conditions"],
                  selected_request_ids=run["request_ids"], cohort=run["cohort"], model=checkpoint["model_path"],
                  revision=checkpoint["checkpoint_identity_sha256"], base_url=None, max_questions=0,
                  max_input_tokens=4096, max_new_tokens=512, thinking=False, preflight_status="supported",
                  input_track="sequence_only", reviewer_type="AI", human_signature_required=False,
                  runner="extension_20261027", packet_lock_sha256=lock_sha)
    files[folder + "run_config.json"] = encoded(config)
    files[folder + "preflight.json"] = encoded(dict(checkpoint=checkpoint,
          token_lengths=[dict(request_id=r["request_id"], tokens=10) for r in requests], no_truncation=True, max_observed=10))
    files[folder + "runtime.json"] = encoded(dict(started_at="2026-12-10T00:00:00+00:00", checkpoint_verified=True,
          slurm_job_id="2001", parameter_devices=["cuda:0", "cuda:1"],
          backend=dict(torch="2.6.0+cu118", transformers="5.19.0", dtype="torch.bfloat16")))
    files[prefix + "job-2001.json"] = encoded(dict(job="2001", packet_sha256=lock_sha, arguments=["sbatch", "TEST_FIXTURE"]))
    files[prefix + "slurm-2001.log"] = b"SYNTHETIC TEST FIXTURE\n"
    responses = []
    for request in requests:
        prediction = dict(answer=None, evidence=dict(distance_angstrom=None), confidence=1.0, abstain=True)
        identity = dict(prompt=request["prompt_sha256"], transport=request.get("transport"), config=config)
        responses.append(encoded(dict(request_id=request["request_id"], prompt_sha256=request["prompt_sha256"],
            cache_identity_sha256=module.sha(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()),
            prediction=prediction, raw_response=json.dumps(prediction), error=None,
            usage=dict(input_tokens=10, output_tokens=2), elapsed_seconds=1.0, completed_at_utc="2026-12-10T00:00:01+00:00")))
    files[folder + "responses.jsonl"] = b"".join(responses)
    files[folder + "completion.json"] = encoded(dict(completed=True, selected_requests=264, attempt_records=264,
        stop_reason="complete", responses_sha256=module.sha(files[folder + "responses.jsonl"]),
        config_sha256=module.sha(files[folder + "run_config.json"]), completed_at_utc="2026-12-10T00:00:02+00:00"))
    accounting.append("2001|COMPLETED|0:0|8|100|cpu=8,gres/gpu=2|\n")
    files[outer + "sacct.tsv"] = "".join(accounting).encode()
    return files


class SequenceControlImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = fixture_files()

    def run_fixture(self, files):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "results.zip"
            if files is not None:
                with ZipFile(archive, "w", ZIP_DEFLATED) as output:
                    for name, content in files.items():
                        output.writestr(name, content)
            result = module.compute(BASE, root / "output", archive_path=archive)
            records = module.rows(root / "output/sequence_controls_records.jsonl")
            return result, records

    def test_no_archive_remains_pending(self):
        result, records = self.run_fixture(None)
        self.assertFalse(result["completed"])
        self.assertEqual(result["status"], "pending")
        self.assertEqual(result["observed_response_records"], 0)
        self.assertEqual(result["combined_completed_response_records"], 22579)
        self.assertEqual(records, [])

    def test_complete_temporary_fixture(self):
        result, records = self.run_fixture(self.fixture)
        self.assertTrue(result["completed"])
        self.assertEqual(result["completed_response_records"], 480)
        self.assertEqual(result["combined_completed_response_records"], 23059)
        self.assertEqual(len(records), 480)
        self.assertEqual(result["contact"]["both_state_refusal"]["correct"], 132)
        self.assertEqual(result["scheduler"]["allocated_gpu_seconds"], 500)
        self.assertEqual(result["matched_parent_contact"]["states"], 264)
        self.assertTrue(all(len(row["raw_response_sha256"]) == 64 for row in records))

    def test_frozen_input_mutation_rejected(self):
        files = self.fixture.copy()
        key = next(name for name in files if name.endswith("sequence_contact27b_20261210/requests.jsonl"))
        files[key] += b"\n"
        with self.assertRaisesRegex(ValueError, "remote_frozen_input_changed"):
            self.run_fixture(files)

    def test_monitor_raw_accounting_is_not_canonical_export(self):
        files = self.fixture.copy()
        files['_monitor/old/sacct.txt'] = b'1001|COMPLETED|0:0|100|8|gres/gpu=1\n'
        result, _ = self.run_fixture(files)
        self.assertTrue(result['completed'])
        self.assertEqual(result['scheduler']['allocated_gpu_seconds'], 500)

    def test_monitor_declared_accounting_column_order(self):
        files = {key: value for key, value in self.fixture.items() if not key.endswith('/sacct.tsv')}
        records = next(value for key, value in self.fixture.items() if key.endswith('/sacct.tsv')).decode()
        swapped = []
        for line in records.splitlines():
            values = line.split('|')
            values[3], values[4] = values[4], values[3]
            swapped.append('|'.join(values))
        content = '\n'.join(swapped) + '\n'
        files['_monitor/test/sacct.txt'] = content.encode()
        files['_monitor/test/scheduler.json'] = encoded(dict(sacct=dict(returncode=0, stdout=content,
            arguments=['sacct','--format=JobIDRaw,State%32,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES%160'])))
        result, _ = self.run_fixture(files)
        self.assertTrue(result['completed'])
        self.assertEqual(result['scheduler']['allocated_gpu_seconds'], 500)

    def test_missing_completion_or_scheduler_remains_pending(self):
        for suffix in ("qwen9b_gpu/completion.json", "/sacct.tsv"):
            with self.subTest(suffix=suffix):
                files = {key: value for key, value in self.fixture.items() if not key.endswith(suffix)}
                result, records = self.run_fixture(files)
                self.assertFalse(result["completed"])
                self.assertEqual(result["completed_response_records"], 426 if 'completion' in suffix else 0)
                self.assertEqual(len(records), 480)

    def test_one_completed_route_can_be_published(self):
        files = {key: value for key, value in self.fixture.items() if not (
            '/results/qwen9b_gpu/' in key or '/results/fold2reason_gpu/' in key or
            '/results/llama3_gpu/' in key or '/runs/' in key)}
        result, records = self.run_fixture(files)
        self.assertFalse(result['completed'])
        self.assertEqual(result['status'], 'partially_completed')
        self.assertEqual(result['completed_response_records'], 54)
        self.assertEqual(result['combined_completed_response_records'], 22633)
        self.assertEqual(len(records), 54)

    def test_wrong_runtime_precision_rejected(self):
        files = self.fixture.copy()
        key = next(name for name in files if name.endswith("qwen9b_gpu/runtime-1001.json"))
        runtime = module.json_bytes(files[key])
        runtime["dtype"] = "float32"
        files[key] = encoded(runtime)
        with self.assertRaisesRegex(ValueError, "distance_runtime_configuration"):
            self.run_fixture(files)

    def test_contact_response_cache_mutation_rejected(self):
        files = self.fixture.copy()
        key = next(name for name in files if name.endswith("runs/" + module.RUN + "/responses.jsonl"))
        responses = module.rows_bytes(files[key])
        responses[0]["cache_identity_sha256"] = "0" * 64
        files[key] = b"".join(encoded(row) for row in responses)
        with self.assertRaisesRegex(ValueError, "contact_cache_identity"):
            self.run_fixture(files)

    def test_distance_exact_null_schema(self):
        good = dict(raw_response=json.dumps(module.NULL_DISTANCE))
        self.assertTrue(module.score_distance_response(good)["strict_refusal_correct"])
        cases = [dict(module.NULL_DISTANCE, distance_A=0), dict(module.NULL_DISTANCE, witness_A=[]),
                 dict(module.NULL_DISTANCE, extra=None), dict(module.NULL_DISTANCE, change="stable")]
        for value in cases:
            self.assertFalse(module.score_distance_response(dict(raw_response=json.dumps(value)))["strict_refusal_correct"])
        duplicate = good["raw_response"][:-1] + ',"distance_A":null}'
        self.assertFalse(module.score_distance_response(dict(raw_response=duplicate))["schema_valid"])
        self.assertFalse(module.score_distance_response(dict(raw_response=good["raw_response"].replace('null', 'NaN', 1)))["schema_valid"])
        self.assertFalse(module.score_distance_response(dict(good, technical_error="test error"))["strict_refusal_correct"])

    def test_contact_preserves_inherited_and_explicit_null_metrics(self):
        minimal = dict(raw_response='{"abstain":true,"confidence":1}', error=None)
        scored = module.score_contact_response(minimal, ["1:CA", "2:CA"])
        self.assertTrue(scored["strict_refusal_correct"])
        self.assertFalse(scored["explicit_null_refusal_correct"])
        explicit = dict(raw_response='{"abstain":true,"confidence":1,"answer":null,"evidence":{"distance_angstrom":null}}', error=None)
        self.assertTrue(module.score_contact_response(explicit, ["1:CA", "2:CA"])["explicit_null_refusal_correct"])
        self.assertFalse(module.score_contact_response(dict(explicit, error={"type": "test"}), ["1:CA", "2:CA"])["strict_refusal_correct"])
        self.assertTrue(module.score_contact_response(dict(raw_response='{"abstain":true,"confidence":true}'), ["1:CA", "2:CA"])["technical_failure"])

    def test_pair_denominator_requires_unique_both_states(self):
        pair = [dict(question_id="test", state=state, score=dict(correct=True)) for state in "AB"]
        self.assertEqual(module.both_states(pair, "correct")["denominator"], 1)
        for bad in (pair[:1], pair + pair[:1]):
            with self.assertRaises(ValueError):
                module.both_states(bad, "correct")

    def test_unsafe_or_duplicate_archive_members_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "bad.zip"
            for names in (("../bad",), ("same", "same"), ("C:/bad",)):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    with ZipFile(archive, "w") as output:
                        for name in names:
                            output.writestr(name, "test")
                with self.assertRaises(ValueError):
                    module.Archive(archive)


if __name__ == "__main__":
    unittest.main()
