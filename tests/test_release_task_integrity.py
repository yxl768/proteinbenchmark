import copy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from conformation_grounding.io import ROOT,read_jsonl,sha256
from conformation_grounding import release_task_recompute as verifier


class PublicTaskIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=ROOT/'review/release_completion_20261025/public_exports/tasks_v2'
        cls.question=read_jsonl(cls.source/'questions.jsonl')[0]
        cls.pair=next(p for p in read_jsonl(cls.source/'pairs.jsonl') if p['pair_id']==cls.question['pair_id'])
        cls.pocket_candidate=read_jsonl(cls.source/'pocket_candidates.jsonl')[0]
        cls.pocket_protocol=next(q for q in read_jsonl(cls.source/'pocket_quarantine.jsonl') if q['pair_id']==cls.pocket_candidate['pair_id'])

    def run_case(self,change=lambda rows:None,pocket=False):
        rows=copy.deepcopy({'pairs.jsonl':[self.pair],'questions.jsonl':[self.question],
            'distance_quarantine.jsonl':[],
            'pocket_candidates.jsonl':[self.pocket_candidate],
            'pocket_quarantine.jsonl':[self.pocket_protocol]})
        change(rows)
        with TemporaryDirectory(dir=ROOT/'review') as temporary:
            root=Path(temporary)
            states=list(self.pair['states'].values())
            if pocket:states+=list(self.pocket_candidate['states'].values())
            for state in states:
                target=root/state['path'];target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(self.source/state['path'],target)
            shutil.copyfile(Path(verifier.__file__),root/'recompute.py')
            if pocket:shutil.copyfile(self.source/'pocket_numeric.py',root/'pocket_numeric.py')
            for name,records in rows.items():
                (root/name).write_text(''.join(json.dumps(row)+'\n' for row in records),encoding='utf8')
            # Re-lock each test input so semantic validation, not a stale hash,
            # must reject malformed data received in a self-consistent package.
            lock={p.relative_to(root).as_posix():sha256(p) for p in root.rglob('*') if p.is_file()}
            (root/'manifest.sha256.json').write_text(json.dumps(lock),encoding='utf8')
            return verifier.run(root,pocket=pocket)

    def test_valid_two_parser_task_recomputes(self):
        result=self.run_case()
        self.assertTrue(result['passed'])
        self.assertEqual(result['questions_recomputed'],1)

    def test_nonfinite_expected_distances_fail_after_relocking(self):
        for state in ('A','B'):
            for value in (float('nan'),float('inf'),-float('inf')):
                with self.subTest(state=state,value=value),self.assertRaisesRegex(ValueError,'nonfinite_json_number'):
                    self.run_case(lambda rows:rows['questions.jsonl'][0]['distances_angstrom'].__setitem__(state,value))
        with self.assertRaisesRegex(ValueError,'nonfinite_json_number'):
            verifier.strict_json('{"distance":1e999}')

    def test_duplicate_pair_and_question_ids_fail_after_relocking(self):
        for name in ('pairs.jsonl','questions.jsonl'):
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'duplicate_'):
                self.run_case(lambda rows:rows[name].append(copy.deepcopy(rows[name][0])))
        with self.assertRaisesRegex(ValueError,'duplicate_question_identity'):
            self.run_case(lambda rows:rows['distance_quarantine.jsonl'].append(copy.deepcopy(rows['questions.jsonl'][0])))

    def test_raw_pdb_and_author_chain_identities_fail_after_relocking(self):
        changes={
            'pdb':lambda rows:rows['pairs.jsonl'][0]['states']['A'].__setitem__('pdb_id','XXXX'),
            'author_chain':lambda rows:rows['pairs.jsonl'][0]['states']['A']['chains'][0].__setitem__('auth_chain','nonexistent'),
        }
        for name,change in changes.items():
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'raw_.*mismatch'):
                self.run_case(change)

    def test_pocket_identity_and_duplicate_protocols_fail_after_relocking(self):
        changes={
            'pair':lambda rows:rows['pocket_candidates.jsonl'].append(copy.deepcopy(rows['pocket_candidates.jsonl'][0])),
            'protocol':lambda rows:rows['pocket_quarantine.jsonl'].append(copy.deepcopy(rows['pocket_quarantine.jsonl'][0])),
            'pdb':lambda rows:rows['pocket_candidates.jsonl'][0]['states']['A'].__setitem__('pdb_id','XXXX'),
            'author_chain':lambda rows:rows['pocket_candidates.jsonl'][0]['states']['A'].__setitem__('auth_chain','nonexistent'),
        }
        for name,change in changes.items():
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'duplicate_|raw_.*mismatch'):
                self.run_case(change,pocket=True)
