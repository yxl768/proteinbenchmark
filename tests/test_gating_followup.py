import unittest
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from conformation_grounding.io import ROOT, load, read_jsonl
from conformation_grounding.gating import verified_lock, payload_of
from conformation_grounding.domain_release_audit import keys_for

class FollowupAuditTests(unittest.TestCase):
    def test_domain_keys_are_homology_not_fold(self):
        rows = [{'type':'CATH','assignment_version':'v1','annotation_lineage':[{'depth':3,'id':'fold'},{'depth':4,'id':'superfamily'}]},
                {'type':'ECOD','assignment_version':'v2','annotation_lineage':[{'depth':2,'id':'X'},{'depth':3,'id':'H'}]},
                {'type':'SCOP','assignment_version':'v3','annotation_lineage':[{'depth':2,'id':'fold'},{'depth':3,'id':'superfamily'}]}]
        self.assertEqual(keys_for(rows), [('CATH','v1','superfamily'),('ECOD','v2','H'),('SCOP','v3','superfamily')])

    def test_native_input_locked_and_paired(self):
        directory = ROOT/'experiments/gating_native_dev_v1'
        verified_lock(directory, 'dataset.lock.json')
        rows = read_jsonl(directory/'requests.jsonl')
        self.assertEqual(len(rows),44)
        self.assertFalse(any(r['tier']=='literature_gate' for r in rows))
        grouped = {}
        for row in rows:
            self.assertNotIn('coordinates',payload_of(row['prompt']))
            grouped.setdefault((row['question_id'],row['variant']),[]).append(row)
            if row['transport']:
                self.assertLessEqual(row['transport']['sequence_length'],512)
        self.assertTrue(all(len(v)==2 for v in grouped.values()))
        for (qid,variant), values in grouped.items():
            if variant=='sequence_only': self.assertEqual(values[0]['prompt'],values[1]['prompt'])

    def test_domain_audit_preserves_formal_guard(self):
        directory = ROOT/'review/domain_release_audit_v1'
        verified_lock(directory,'audit.lock.json')
        summary = load(directory/'summary.json')
        self.assertEqual(summary['public_instances'],492)
        self.assertFalse(summary['evaluation_authorized'])
        self.assertFalse(load(ROOT/'experiments/holdout_candidate_v2/request_set.lock.json')['evaluation_authorized'])
        rows = read_jsonl(directory/'pair_audit.jsonl')
        exposed = {r['domain_component_id'] for r in rows if r['split'] != 'test_candidate'}
        for row in rows:
            expected = row['split']=='test_candidate' and row['domain_component_id'] in exposed
            self.assertEqual(row['quarantine_cross_split_domain_component'],expected)

    def test_quarantine_registry_never_authorizes_formal_scoring(self):
        directory=ROOT/'splits/family_domain_quarantine_v1'
        verified_lock(directory,'quarantine.lock.json')
        rows=read_jsonl(directory/'candidate_registry.jsonl')
        self.assertEqual(len(rows),155)
        self.assertFalse(any(r['evaluation_authorized'] for r in rows))

    def test_resumed_download_verifies_full_sha(self):
        from conformation_grounding.stage_prot2chat_local import resumable_download
        class Response:
            status=206
            headers={'Content-Range':'bytes 3-5/6'}
            chunks=[b'def',b'']
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,size):return self.chunks.pop(0)
        with TemporaryDirectory() as directory:
            path=Path(directory)/'test.bin'
            partial=path.with_suffix('.bin.download.part');partial.write_bytes(b'abc')
            with patch('urllib.request.urlopen',return_value=Response()):
                resumable_download('https://example.com/test',path,6,hashlib.sha256(b'abcdef').hexdigest())
            self.assertEqual(path.read_bytes(),b'abcdef')
            self.assertFalse(partial.exists())

    def test_geometry_diagnostics_separate_consistency_and_accuracy(self):
        from conformation_grounding.gating_analysis import analyze
        result=analyze(ROOT/'runs/gating_v1/geometry_control_v1')
        self.assertEqual(result['paired_single_state_delta']['coordinates']['both_distances_and_delta_correct_macro_family'],1)
        self.assertAlmostEqual(result['fieldwise_errors']['dual/delta_angstrom']['conditional_MAE_macro_family'],0,places=12)
        self.assertEqual(result['posthoc_domain_component_sensitivity']['coordinates']['families'],1)

if __name__ == '__main__': unittest.main()
