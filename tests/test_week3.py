import copy
import json
from pathlib import Path
import tempfile
import unittest
from conformation_grounding.week3 import (input_identity, checked_rows, audit_requests, verify_checkpoint,
                                         run_one, token_count)
from conformation_grounding.paper_protocol import make_contact_requests
from conformation_grounding.io import ROOT, dump, sha256
from conformation_grounding.run import extract_json
from conformation_grounding.tool_backend import ToolBackend


class Week3Tests(unittest.TestCase):
    def rows(self):
        pair = {'sequence': 'AAAAAAAA', 'sequence_group_id': 's'}
        n = {'sequence': pair['sequence'], 'positions': list(range(1, 9))}
        q = {'question_id': 'q', 'positions': [1, 7], 'contact_A': True, 'contact_B': False, 'change': 'lost',
             'distances': {'A': 2., 'B': 10.}, 'atom_witnesses': {}}
        for state, distance in [('A', 2.), ('B', 10.)]:
            n['coordinates_' + state] = {str(p): [float(p), 0., 0.] for p in n['positions']}
            n['coordinates_' + state]['1'] = [0., 0., 0.]
            n['coordinates_' + state]['7'] = [distance, 0., 0.]
            q['atom_witnesses'][state] = [{'position': p, 'xyz': n['coordinates_' + state][str(p)]} for p in q['positions']]
        route = {'question_id': 'q', 'pair_id': 'p', 'tier': 'intrachain_CA_contact', 'pool': 'main_development',
                 'homology_component_id': 'h', 'dependency_group_id': 'd'}
        return make_contact_requests(pair, q, n, route)[0]

    def test_all_control_audits_and_cache_separate_same_sequence_conformations(self):
        rows = self.rows(); result = audit_requests(rows)
        self.assertTrue(result['all_checks_passed'])
        a, b = [r for r in rows if r['condition'] == 'coordinates']
        self.assertNotEqual(input_identity(a['prompt'], 'm', 'hf'), input_identity(b['prompt'], 'm', 'hf'))
        self.assertNotEqual(input_identity(a['prompt'], 'm', 'hf'), input_identity(a['prompt'], 'm2', 'hf'))
        self.assertNotEqual(input_identity(a['prompt'], 'm', 'hf'), input_identity(a['prompt'], 'm', 'hf_agent'))

    def test_tampered_replacement_or_duplicate_or_holdout_rejected(self):
        rows = self.rows(); bad = copy.deepcopy(rows)
        bad.append(bad[0])
        with self.assertRaises(ValueError): checked_rows(bad)
        bad = copy.deepcopy(rows); bad[0]['pool'] = 'main_heldout'
        with self.assertRaises(ValueError): checked_rows(bad)
        bad = copy.deepcopy(rows); bad[0]['prompt'] += 'changed'
        with self.assertRaises(ValueError): checked_rows(bad)

    def test_checkpoint_hash_inventory_and_bytes_checked(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'review') as directory:
            root = Path(directory); p = root / 'model.safetensors'; p.write_bytes(b'abc')
            expected = {'files': {p.name: {'bytes': 3, 'sha256': sha256(p)}}}
            self.assertTrue(verify_checkpoint(root, expected)['all_matched'])
            p.write_bytes(b'abd')
            with self.assertRaises(ValueError): verify_checkpoint(root, expected)
            p.write_bytes(b'abc'); (root / 'extra.safetensors').write_bytes(b'a')
            with self.assertRaises(ValueError): verify_checkpoint(root, expected)

    def test_chat_template_uses_real_multimodal_shape_without_truncation(self):
        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                assert messages[0]['content'] == [{'type': 'text', 'text': 'hello'}]
                assert not kwargs['enable_thinking']
                assert 'truncation' not in kwargs
                return {'input_ids': [[1, 2, 3]]}
        self.assertEqual(token_count(Processor(), 'hello', True), 3)

    def test_fixed_tool_adapter_is_usable_and_uses_supplied_geometry(self):
        class Model:
            metadata = {'model': 'test-double'}
            def __call__(self, prompt):
                from conformation_grounding.baselines import solve
                return json.dumps(solve(prompt)), {'input_tokens': 10, 'output_tokens': 20}
        backend = ToolBackend(Model(), extract_json, 'fixed', protocol='legacy')
        raw, usage = backend(self.rows()[0]['prompt'])
        self.assertEqual(usage['tool_calls'], 1)
        self.assertTrue(extract_json(raw)['answer'] in ('contact', 'no_contact'))

    def test_completed_resume_is_idempotent_and_rejects_tampered_cache(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'review') as directory:
            root = Path(directory); dump(root / 'packet.lock.json', {'test': True})
            spec = {'plan_lock_sha256': 'p', 'max_input_tokens': 4096, 'max_new_tokens': 512,
                    'resource_policy': {'between_request_launch_limit_seconds': 4500}}
            rows = self.rows(); record = {'checkpoint': {'checkpoint_identity_sha256': None}}
            out = run_one(root, spec, rows, 'geometry', None, record)
            before = (out / 'responses.jsonl').read_bytes()
            run_one(root, spec, rows, 'geometry', None, record)
            self.assertEqual(before, (out / 'responses.jsonl').read_bytes())
            (out / 'responses.jsonl').write_bytes(before.replace(b'cache_identity_sha256', b'wrong_identity_sha256'))
            with self.assertRaises((ValueError, KeyError)): run_one(root, spec, rows, 'geometry', None, record)


if __name__ == '__main__': unittest.main()
