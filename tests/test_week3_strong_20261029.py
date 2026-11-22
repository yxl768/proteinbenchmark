import copy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from conformation_grounding import week3_strong_20261029 as m
from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256
from conformation_grounding.prompts import SINGLE_INSTRUCTION, parse_payload
from conformation_grounding.baselines import solve
from conformation_grounding.tool_backend import ToolBackend


class Processor:
    def apply_chat_template(self, messages, **kwargs):
        assert not kwargs['enable_thinking']
        assert 'truncation' not in kwargs
        return {'input_ids': [ord(c) for c in json.dumps(messages)[:100]]}


class FakeModel:
    metadata = {'kind': 'CPU-test-double-not-a-model-result', 'torch': 'TEST',
        'transformers': 'TEST', 'model_class': 'TestDouble', 'cuda': 'TEST',
        'gpu': 'TEST-NOT-A-REAL-ALLOCATION', 'dtype': 'TEST', 'local_checkpoint': '/test/weights'}
    multimodal = False
    processor = Processor()
    model = SimpleNamespace(parameters=lambda: [SimpleNamespace(device='cuda:0')], buffers=lambda: [])

    def __init__(self): self.calls = 0; self.system_instruction = None

    def __call__(self, prompt):
        self.calls += 1
        if self.system_instruction:
            if 'Verified tool result:\n' not in prompt:
                p = parse_payload(prompt)
                result = {'action': 'call_tool', 'tool': 'measure_distance', 'arguments': {'atom_pair': p['query_atoms']}}
            else:
                event = json.loads(prompt.rsplit('Verified tool result:\n', 1)[1].split('\nNow return')[0])
                result = {'answer': 'contact' if event['result']['distance_angstrom'] < 8 else 'no_contact',
                    'evidence': event['result'], 'confidence': 1, 'abstain': False}
        else:
            result = solve(prompt)
        tokens = m.encode_audit(self.processor, prompt, False, self.system_instruction)['input_tokens']
        return json.dumps(result), {'input_tokens': tokens, 'output_tokens': 10}


class StrongWeek3Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'review')
        self.root = Path(self.temp.name)
        self.packet = self.root / 'packet'
        m.prepare(self.packet)
        self.spec, self.mapping = m.verify_development(self.packet)
        self.rows = [r for r in self.mapping.values() if r['condition'] == 'coordinates'][:2]
        self.checkpoint = {'checkpoint_identity_sha256': m.hashlib.sha256(
            json.dumps(load(self.packet / 'checkpoint_expected.json')['files'], sort_keys=True).encode()).hexdigest()}

    def tearDown(self): self.temp.cleanup()

    def config(self, mode='hf_agent'):
        return m.run_config(self.packet, self.spec, mode, '/test/weights', self.checkpoint)

    def backend(self, mode='hf_agent'):
        model = FakeModel(); audited = m.AuditedModel(model)
        tool = audited if mode == 'hf' else ToolBackend(audited, m.extract_json,
            'fixed' if mode == 'hf_fixed_tools' else 'agent', protocol='legacy' if mode == 'hf_fixed_tools' else 'strict_json_v2')
        return model, m.RequestAuditedBackend(tool, audited)

    def bind_runtime(self, out, config, backend, job='123456'):
        out.mkdir(parents=True, exist_ok=True)
        with patch.dict(m.os.environ, {'SLURM_JOB_ID': job}):
            backend.runtime_session_id = m.record_runtime(out, config, backend.metadata,
                {'parameter_devices': ['cuda:0'], 'buffer_devices': []}, 100)

    def write_preflight(self, out, config):
        checkpoint = {**load(self.packet / 'checkpoint_expected.json'),
            'checkpoint_identity_sha256': config['revision'], 'all_matched': True}
        dump(out / 'preflight.json', {'checkpoint': checkpoint, 'no_truncation': True,
            'token_audits': [{'request_id': rid, **m.encode_audit(FakeModel.processor, self.mapping[rid]['prompt'])}
                for rid in config['selected_request_ids']]})

    def test_packet_development_only_all_controls_and_backend_modes(self):
        self.assertEqual(len(self.mapping), 456)
        self.assertTrue(all(r['pool'] == 'main_development' for r in self.mapping.values()))
        self.assertEqual([len(self.spec['runs'][m.name_for(x)]['request_ids']) for x in m.MODES], [456, 48, 48])
        self.assertTrue(load(self.packet / 'input_audit.json')['all_checks_passed'])
        self.assertFalse(any('target' in p.name or 'label' in p.name for p in self.packet.rglob('*')))

    def test_cache_binds_backend_checkpoint_and_protocol(self):
        a = self.config(); b = self.config('hf_fixed_tools')
        self.assertNotEqual(m.cache_key(self.rows[0], a), m.cache_key(self.rows[0], b))
        b = copy.deepcopy(a); b['max_rounds'] = 2
        self.assertNotEqual(m.cache_key(self.rows[0], a), m.cache_key(self.rows[0], b))

    def test_agent_real_tool_dispatch_and_context_audit_no_system_leak(self):
        model, backend = self.backend()
        raw, usage = backend(self.rows[0]['prompt'])
        self.assertEqual(usage['tool_calls'], 1)
        self.assertEqual(usage['model_calls'], 2)
        self.assertEqual(len(usage['token_trace']), 2)
        self.assertEqual(usage['input_tokens'], sum(t['input_tokens'] for t in usage['token_trace']))
        self.assertIsNone(model.system_instruction)
        self.assertEqual(m.extract_json(raw), solve(self.rows[0]['prompt']))

    def test_fixed_real_tool_dispatch_and_token_audit(self):
        model, backend = self.backend('hf_fixed_tools')
        _, usage = backend(self.rows[0]['prompt'])
        self.assertEqual(usage['tool_calls'], 1)
        self.assertEqual(len(usage['token_trace']), 1)

    def test_resume_skips_records_and_rejects_cache_tamper(self):
        model, backend = self.backend(); out = self.root / 'run'; config = self.config()
        self.bind_runtime(out, config, backend)
        m.run_rows(out, self.rows, config, backend, time.monotonic() + 100)
        self.assertEqual(model.calls, 4)
        original = (out / 'responses.jsonl').read_bytes()
        m.run_rows(out, self.rows, config, backend, time.monotonic() + 100)
        self.assertEqual(model.calls, 4)
        self.assertEqual(original, (out / 'responses.jsonl').read_bytes())
        records = read_jsonl(out / 'responses.jsonl'); records[0]['cache_identity_sha256'] = 'bad'
        m.write_jsonl(out / 'responses.jsonl', records)
        with self.assertRaises(ValueError): m.validate_resume(out, self.rows, config)

    def test_context_overflow_fails_before_model_call(self):
        model = FakeModel(); audited = m.AuditedModel(model, max_input_tokens=1)
        with self.assertRaisesRegex(ValueError, 'input_too_long'): audited(self.rows[0]['prompt'])
        self.assertEqual(model.calls, 0)

    def test_interrupted_run_keeps_partial_status_and_can_resume(self):
        model, backend = self.backend(); out = self.root / 'run'
        self.bind_runtime(out, self.config(), backend)
        self.assertFalse(m.run_rows(out, self.rows, self.config(), backend, time.monotonic() - 1))
        self.assertFalse(load(out / 'progress.json')['completed'])
        self.assertFalse((out / 'completion.json').exists())
        self.assertTrue(m.run_rows(out, self.rows, self.config(), backend, time.monotonic() + 100))

    def test_import_tool_backend_with_frozen_score_and_hash_authentication(self):
        mode = 'hf_agent'; config = self.config(mode)
        rows = [self.mapping[rid] for rid in config['selected_request_ids']]
        out = self.packet / 'runs' / m.name_for(mode)
        model, backend = self.backend(mode)
        self.bind_runtime(out, config, backend)
        m.run_rows(out, rows, config, backend, time.monotonic() + 100)
        self.write_preflight(out, config)
        m.export(self.packet)
        archive = self.packet / 'results.zip'; manifest = self.packet / 'results.manifest.json'
        reports = m.import_results(self.packet, archive, manifest, sha256(archive), self.root / 'imported')
        self.assertEqual(reports[m.name_for(mode)]['results']['contact/coordinates']['attempt_records'], 48)
        with self.assertRaises(ValueError):
            m.import_results(self.packet, archive, manifest, '0' * 64, self.root / 'bad_import')

    def test_runtime_sessions_preserve_resume_provenance_and_reject_checkpoint_change(self):
        _, backend = self.backend(); out = self.root / 'run'; config = self.config()
        self.bind_runtime(out, config, backend, '123456'); first = backend.runtime_session_id
        self.bind_runtime(out, config, backend, '123457')
        runtime = load(out / 'runtime.json')
        self.assertEqual(set(m.validate_runtime(runtime, config)), {first, backend.runtime_session_id})
        runtime['checkpoint_identity_sha256'] = '0' * 64
        with self.assertRaises(ValueError): m.validate_runtime(runtime, config)

    def test_import_rejects_missing_runtime_before_scoring(self):
        mode = 'hf'; config = self.config(mode); rows = self.rows
        out = self.packet / 'runs' / m.name_for(mode); _, backend = self.backend(mode)
        # Explicitly incomplete mock fixture: no runtime metadata is supplied.
        m.run_rows(out, rows, config, backend, time.monotonic() + 100)
        self.write_preflight(out, config); m.export(self.packet)
        with self.assertRaisesRegex(ValueError, 'runtime and CPU preflight'):
            m.import_results(self.packet, self.packet/'results.zip', self.packet/'results.manifest.json',
                sha256(self.packet/'results.zip'), self.root/'no_runtime')
        self.assertFalse((self.root/'no_runtime').exists())

    def test_replay_rejects_changed_second_round_context_and_prediction(self):
        config = self.config(); row = self.rows[0]; _, backend = self.backend()
        raw, usage = backend(row['prompt'])
        record = {'usage': usage, 'prediction': m.extract_json(raw), 'raw_response': raw, 'error': None}
        preflight = m.encode_audit(FakeModel.processor, row['prompt'])
        self.assertTrue(m.replay_context(record, row, config, preflight)['prompt_and_tool_context_replayed'])
        wrong = copy.deepcopy(record); wrong['usage']['token_trace'][1]['prompt_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'context differs'): m.replay_context(wrong, row, config, preflight)
        wrong = copy.deepcopy(record); wrong['prediction']['answer'] = 'fabricated'
        with self.assertRaisesRegex(ValueError, 'Prediction/raw'): m.replay_context(wrong, row, config, preflight)

    def test_plain_token_digest_must_match_separate_preflight(self):
        config = self.config('hf'); row = self.rows[0]; _, backend = self.backend('hf')
        raw, usage = backend(row['prompt'])
        record = {'usage': usage, 'prediction': m.extract_json(raw), 'raw_response': raw, 'error': None}
        audit = m.encode_audit(FakeModel.processor, row['prompt']); audit['input_ids_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'CPU preflight'): m.replay_context(record, row, config, audit)

    def test_fixed_context_replay_and_system_leak_rejection(self):
        config = self.config('hf_fixed_tools'); row = self.rows[0]; _, backend = self.backend('hf_fixed_tools')
        raw, usage = backend(row['prompt'])
        record = {'usage': usage, 'prediction': m.extract_json(raw), 'raw_response': raw, 'error': None}
        audit = m.encode_audit(FakeModel.processor, row['prompt'])
        self.assertTrue(m.replay_context(record, row, config, audit)['prompt_and_tool_context_replayed'])
        wrong = copy.deepcopy(record)
        wrong['usage']['token_trace'][0]['system_instruction_sha256'] = m.hashlib.sha256(m.STRICT_SYSTEM.encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'context differs'): m.replay_context(wrong, row, config, audit)
        wrong = copy.deepcopy(record); wrong['usage']['tool_trace'][0]['result']['distance_angstrom'] += 1
        with self.assertRaisesRegex(ValueError, 'Tool/model trace'): m.replay_context(wrong, row, config, audit)

    def test_archived_distance_spelling_replays_without_loosening_input_hash(self):
        from evaluation.week3_paired_controls import read_experiment
        _, _, _, archive, _ = read_experiment()
        rid = 'b45419107a8999a3e8838336f6d58d3e'
        row, config = self.mapping[rid], self.config('hf_fixed_tools')
        record = copy.deepcopy(archive['hf_fixed_tools'][rid])  # A genuine 9B measurement, never a 27B result.
        event = record['usage']['tool_trace'][0]
        self.assertEqual(event['result']['distance_angstrom'], 4.593385352874278)
        payload = parse_payload(row['prompt'])
        def fixture_token_audit():
            facts = {k:v for k,v in payload.items() if k != 'coordinates'}
            facts['distance_fact'] = event['result']
            prompt = SINGLE_INSTRUCTION + json.dumps(facts, separators=(',', ':'))
            # A test tokenizer supplies the new audit field absent in the old 9B archive.
            audit = m.encode_audit(FakeModel.processor, prompt)
            record['usage'].update(token_trace=[audit], input_tokens=audit['input_tokens'])
        for exact in (4.593385352874278, 4.593385352874279):
            event['result']['distance_angstrom'] = exact
            fixture_token_audit()
            self.assertTrue(m.replay_context(record, row, config, None)['prompt_and_tool_context_replayed'])
        event['result']['distance_angstrom'] = 4.593385352874285  # Within 1e-12, but not reproducible.
        fixture_token_audit()
        with self.assertRaises(ValueError): m.replay_context(record, row, config, None)
        event['result']['distance_angstrom'] = 4.593385352874278
        fixture_token_audit()
        record['usage']['token_trace'][0]['prompt_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'context differs'): m.replay_context(record, row, config, None)
        fixture_token_audit()
        event['arguments']['atom_pair'] = list(reversed(payload['query_atoms']))
        with self.assertRaisesRegex(ValueError, 'Tool/model trace|context differs'):
            m.replay_context(record, row, config, None)

    def test_tool_runtime_failure_stops_run_and_is_replayable_as_failure(self):
        class FailingModel(FakeModel):
            def __call__(self, prompt): raise RuntimeError('test synthetic CUDA failure')
        config = self.config('hf_fixed_tools'); model = FailingModel(); audited = m.AuditedModel(model)
        backend = m.RequestAuditedBackend(ToolBackend(audited, m.extract_json, 'fixed'), audited)
        out = self.root/'failed'; self.bind_runtime(out, config, backend)
        self.assertFalse(m.run_rows(out, self.rows, config, backend, time.monotonic()+100))
        records = read_jsonl(out/'responses.jsonl'); self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['error']['type'], 'RuntimeError')
        self.assertTrue(m.replay_context(records[0], self.rows[0], config,
            m.encode_audit(FakeModel.processor, self.rows[0]['prompt']))['prompt_and_tool_context_replayed'])


if __name__ == '__main__': unittest.main()
