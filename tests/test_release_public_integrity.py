import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from conformation_grounding.io import ROOT,read_jsonl,write_jsonl,dump,sha256
from conformation_grounding.release_contact_verify import verify,strict_jsonl
from conformation_grounding.release_public_bundle import verify_frozen_tree
from conformation_grounding.release_contact_export import verify_hashes,copy_raw


class PublicContactIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=ROOT/'review/release_completion_20261025/public_exports/contact_hardened'
        cls.pair=read_jsonl(cls.source/'contact/manifest.jsonl')[0]
        cls.question=next(q for q in read_jsonl(cls.source/'contact/labels.jsonl') if q['pair_id']==cls.pair['pair_id'])

    def run_case(self,change,duplicate_pair=False):
        with TemporaryDirectory(dir=ROOT/'review') as tmp:
            out=Path(tmp);(out/'contact').mkdir()
            p,q=copy.deepcopy(self.pair),copy.deepcopy(self.question)
            p['questions']=1;p['has_changed_and_stable']=False
            for r in p['raw_states'].values():
                dest=out/r['path'];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(self.source/r['path'],dest)
            change(p,q)
            write_jsonl(out/'contact/manifest.jsonl',[p,p] if duplicate_pair else [p]);write_jsonl(out/'contact/labels.jsonl',[q])
            return verify(out,out/'verified.json')

    def test_valid_raw_sample_recomputes(self):
        self.assertEqual(self.run_case(lambda p,q:None)['questions'],1)

    def test_label_atom_and_sequence_tampering_fail_closed(self):
        changes={
            'distance':lambda p,q:q['distances'].__setitem__('A',q['distances']['A']+1),
            'atom_id':lambda p,q:q['atom_witnesses']['A'][0]['primary'].__setitem__('atom_site_id','nonexistent'),
            'empty_witnesses':lambda p,q:q.__setitem__('atom_witnesses',{'A':[],'B':[]}),
            'coordinates':lambda p,q:q['atom_witnesses']['A'][0].__setitem__('primary_xyz',[999.,999.,999.]),
            'sequence':lambda p,q:(p.__setitem__('sequence','AAAA'),p.__setitem__('sequence_group_id','0'*64)),
            'query_order':lambda p,q:q.__setitem__('positions',list(reversed(q['positions']))),
            'count':lambda p,q:p.__setitem__('questions',999),
            'closed_loop':lambda p,q:p.__setitem__('has_changed_and_stable',True),
            'escape':lambda p,q:p['raw_states']['A'].__setitem__('path',str(self.source/p['raw_states']['A']['path'])),
            'pdb_identity':lambda p,q:p['raw_states']['A'].__setitem__('pdb_id','invalid'),
        }
        for name,change in changes.items():
            with self.subTest(name=name),self.assertRaises((AssertionError,ValueError)):
                self.run_case(change)

    def test_duplicate_pairs_cannot_inflate_counts(self):
        with self.assertRaisesRegex(AssertionError,'Duplicate pair_id'):
            self.run_case(lambda p,q:None,duplicate_pair=True)

    def test_optimized_python_cannot_disable_checks(self):
        code='from conformation_grounding.release_contact_verify import verify; verify("missing", "unused")'
        r=subprocess.run([sys.executable,'-O','-c',code],cwd=ROOT,capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0)
        self.assertIn('without -O',r.stderr)


class FrozenExportIntegrity(unittest.TestCase):
    def test_raw_copy_requires_expected_source_and_target_hash(self):
        with TemporaryDirectory(dir=ROOT/'review') as tmp:
            root=Path(tmp);source=root/'source.cif';source.write_text('original',encoding='utf8')
            expected=sha256(source);dump(source.with_suffix('.cif.source.json'),{'sha256':expected})
            with self.assertRaisesRegex(ValueError,'source changed'):
                copy_raw(source,root/'source_mismatch','0'*64)
            def corrupt(src,dst):Path(dst).write_text('corrupted',encoding='utf8')
            with patch('conformation_grounding.release_contact_export.shutil.copyfile',side_effect=corrupt):
                with self.assertRaisesRegex(ValueError,'hash mismatch'):
                    copy_raw(source,root/'bad_copy',expected)
            relative,digest=copy_raw(source,root/'good_copy',expected)
            self.assertEqual(sha256(root/'good_copy'/relative),digest)

    def test_nonfinite_json_cannot_hide_inside_max_error(self):
        with TemporaryDirectory(dir=ROOT/'review') as tmp:
            path=Path(tmp)/'labels.jsonl'
            for value in ('NaN','Infinity','-Infinity'):
                path.write_text('{"distances":{"A":'+value+',"B":6.0}}\n',encoding='utf8')
                with self.subTest(value=value),self.assertRaisesRegex(ValueError,'Nonfinite JSON'):
                    strict_jsonl(path)

    def test_source_hash_tampering_cannot_be_reendorsed(self):
        with TemporaryDirectory(dir=ROOT/'review') as tmp:
            root=Path(tmp);f=root/'asset.json';f.write_text('original',encoding='utf8')
            expected={'asset.json':sha256(f)};dump(root/'manifest.json',expected)
            verify_frozen_tree(root,'manifest.json',False)
            f.write_text('changed',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'changed'):verify_frozen_tree(root,'manifest.json',False)
            with self.assertRaisesRegex(ValueError,'changed'):verify_hashes(root,expected)

    def test_unknown_asset_is_rejected_even_if_other_hashes_match(self):
        with TemporaryDirectory(dir=ROOT/'review') as tmp:
            root=Path(tmp);f=root/'asset.json';f.write_text('original',encoding='utf8')
            dump(root/'manifest.json',{'asset.json':sha256(f)})
            (root/'unreviewed.json').write_text('unreviewed',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'Unexpected files'):verify_frozen_tree(root,'manifest.json',False)

    def test_lock_cannot_reference_outside_export(self):
        with TemporaryDirectory(dir=ROOT/'review') as tmp:
            with self.assertRaisesRegex(ValueError,'Unsafe'):verify_hashes(Path(tmp),{'../outside':'0'*64})
