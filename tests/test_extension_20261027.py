import json
import tempfile
from pathlib import Path
import unittest
from conformation_grounding.extension_runner_20261027 import verify, cache_key
from conformation_grounding.extension_native_20261027 import pdb_text
from conformation_grounding.io import ROOT, dump, write_jsonl
import hashlib


class ExtensionTests(unittest.TestCase):
    def packet(self, root, states=('A','B'), pools=('main_heldout','main_heldout')):
        rows=[{'request_id':str(i),'question_id':'q','condition':'coordinates','state':s,
               'pool':p,'protocol':'single','prompt':'x','prompt_sha256':hashlib.sha256(b'x').hexdigest()}
              for i,(s,p) in enumerate(zip(states,pools))]
        write_jsonl(root/'requests.jsonl',rows)
        dump(root/'packet.lock.json',{'files':{},'runs':{'r':{'request_ids':['0','1'],
             'pool':'main_heldout','conditions':['coordinates']}}})
    def test_pair_and_split_routing(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'review') as t:
            p=Path(t); assert p.resolve().is_relative_to((ROOT/'review').resolve())
            self.packet(p); verify(p)
            self.packet(p,states=('A','A'))
            with self.assertRaises(ValueError):verify(p)
            self.packet(p,pools=('main_heldout','main_development'))
            with self.assertRaises(ValueError):verify(p)
    def test_cache_binds_structure_and_checkpoint(self):
        a={'prompt_sha256':'same_sequence_prompt','transport':{'pdb_sha256':'A'}}
        b={**a,'transport':{'pdb_sha256':'B'}}
        self.assertNotEqual(cache_key(a,{'revision':'r'}),cache_key(b,{'revision':'r'}))
        self.assertNotEqual(cache_key(a,{'revision':'r'}),cache_key(a,{'revision':'s'}))
    def test_native_se3_preserves_ca_distance(self):
        from Bio.PDB import PDBParser
        from io import StringIO
        atoms={(1,'CA'):('ALA',(1.,2.,3.)),(2,'CA'):('GLY',(4.,6.,3.))}
        distances=[]
        for se3 in (False,True):
            structure=PDBParser(QUIET=True).get_structure('s',StringIO(pdb_text(atoms,se3)))
            a,b=list(structure.get_atoms()); distances.append(float(a-b))
        self.assertAlmostEqual(distances[0],5)
        self.assertAlmostEqual(distances[0],distances[1])
    def test_dual_unit_requires_correct_order(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'review') as t:
            p=Path(t);assert p.resolve().is_relative_to((ROOT/'review').resolve())
            self.packet(p)
            rows=[{'request_id':'0','question_id':'q','condition':'dual_swapped','state':'BA',
                   'protocol':'dual','pool':'main_heldout','prompt':'x','prompt_sha256':hashlib.sha256(b'x').hexdigest()}]
            write_jsonl(p/'requests.jsonl',rows)
            dump(p/'packet.lock.json',{'files':{},'runs':{'r':{'request_ids':['0'],'pool':'main_heldout','conditions':['dual_swapped']}}})
            verify(p);rows[0]['state']='AB';write_jsonl(p/'requests.jsonl',rows)
            with self.assertRaises(ValueError):verify(p)
    def test_unrun_native_is_null_not_zero(self):
        from conformation_grounding.extension_import_20261027 import native_score
        packet=ROOT/'deliverables/native_evaluation_20261027'
        spec=json.loads((packet/'packet.lock.json').read_text())
        with tempfile.TemporaryDirectory(dir=ROOT/'review') as t:
            p=Path(t);assert p.resolve().is_relative_to((ROOT/'review').resolve())
            run=spec['runs']['prot2chat_heldout_native']
            dump(p/'run_config.json',{**run,'selected_request_ids':run['request_ids']})
            result=native_score(packet,p)['results']
            self.assertEqual(result['native_structure']['status'],'not_run')
            self.assertIsNone(result['native_structure']['accuracy'])
            self.assertEqual(result['pocket_opening']['status'],'not_evaluated')
            self.assertIsNone(result['pocket_opening']['accuracy'])
    def test_import_rejects_path_escape(self):
        from zipfile import ZipFile
        from conformation_grounding.extension_import_20261027 import import_results
        from conformation_grounding.io import sha256
        packet=ROOT/'deliverables/formal_coordinates_20261027_v2'
        with tempfile.TemporaryDirectory(dir=ROOT/'review') as t:
            p=Path(t);assert p.resolve().is_relative_to((ROOT/'review').resolve())
            archive=p/'unsafe.zip';member='../unexpected.json'
            with ZipFile(archive,'w') as z:z.writestr(member,'{}')
            digest=sha256(archive)
            dump(p/'manifest.json',{'archive_sha256':digest,'bytes':archive.stat().st_size,
                 'packet_lock_sha256':sha256(packet/'packet.lock.json'),'files':{member:hashlib.sha256(b'{}').hexdigest()}})
            with self.assertRaises(ValueError):import_results(packet,archive,p/'manifest.json',digest,p/'imported')
            self.assertFalse((p/'imported').exists())

if __name__=='__main__':unittest.main()
