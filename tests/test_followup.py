import copy
import unittest
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from conformation_grounding.extended_metrics import classification_metrics
from conformation_grounding.review import align_ca, update_review_sheet
from conformation_grounding.tool_backend import execute_tool, ToolBackend
from conformation_grounding.run import extract_json
from conformation_grounding.prompts import format_prompt
from conformation_grounding.diagnostics import DUAL_V2

class FollowupTests(unittest.TestCase):
    def test_family_summary_weights_components_not_sequences(self):
        from conformation_grounding.family_statistics import family_rows
        from conformation_grounding.evaluate import macro
        rows=[{'sequence_group_id':'s1','family_component_id':'f1','correct':True},
              {'sequence_group_id':'s2','family_component_id':'f1','correct':True},
              {'sequence_group_id':'s3','family_component_id':'f2','correct':False}]
        self.assertAlmostEqual(macro(rows,'correct'),2/3)
        self.assertEqual(macro(family_rows(rows),'correct'),.5)
        self.assertEqual(rows[0]['sequence_group_id'],'s1')
    def test_missing_family_not_silently_assumed(self):
        from conformation_grounding.family_statistics import family_rows
        with self.assertRaises(ValueError):family_rows([{'sequence_group_id':'s1','correct':True}])
    def test_strict_protocol_retries_keep_cost_and_trace(self):
        from conformation_grounding.tool_backend import ToolBackendError
        class Mock:
            metadata={"type":"unit_test_mock_not_LLM"}
            def __call__(self,prompt): return "invalid prose",{"input_tokens":3,"output_tokens":2}
        model=Mock(); backend=ToolBackend(model,extract_json,"agent",protocol="strict_json_v2")
        with self.assertRaises(ToolBackendError) as caught: backend(format_prompt(self.payload(),"single"))
        self.assertEqual(caught.exception.usage["model_calls"],3)
        self.assertEqual(caught.exception.usage["input_tokens"],9)
        self.assertEqual(len(caught.exception.usage["model_trace"]),3)
        self.assertIn("exactly ONE JSON",model.system_instruction)
    def test_strict_protocol_no_geometry_shortcut(self):
        class Mock:
            metadata={"type":"unit_test_mock_not_LLM"}
            def __call__(self,prompt):
                return '{"answer":"no_contact","evidence":{"atom_pair":["chain_1:1:CA","chain_1:7:CA"],"distance_angstrom":99},"confidence":1,"abstain":false}',{}
        raw,usage=ToolBackend(Mock(),extract_json,"agent",protocol="strict_json_v2")(format_prompt(self.payload(),"single"))
        self.assertEqual(extract_json(raw)["evidence"]["distance_angstrom"],99)
        self.assertEqual(usage["tool_calls"],0)
    def test_paired_bootstrap_uses_matched_clusters(self):
        from conformation_grounding.paired_analysis import bootstrap_difference
        result=bootstrap_difference([.1,.5,.9],[.0,.4,.8],replicates=100)
        self.assertAlmostEqual(result["difference"], .1)
        for bound in result["ci95"]: self.assertAlmostEqual(bound,.1)
    def test_unapproved_holdout_rejected_before_model_loading(self):
        import contextlib, io
        from unittest.mock import patch
        from conformation_grounding.run import main
        with patch("sys.argv",["run","--backend","hf","--model","unused", "--request-set","experiments/holdout_candidate_v2/request_set.lock.json"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error: main()
        self.assertEqual(error.exception.code,2)
    def test_review_refresh_preserves_researcher_decision(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "review.csv"
            rows = update_review_sheet(path, [{"pair_id":"p1", "panel":"old.png"}])
            rows[0].update(human_review_status="approved", notes="signed independent review")
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer=csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
            refreshed = update_review_sheet(path, [{"pair_id":"p1", "panel":"new.png"}])
            self.assertEqual(refreshed[0]["human_review_status"], "approved")
            self.assertEqual(refreshed[0]["notes"], "signed independent review")
            self.assertEqual(refreshed[0]["panel"], "new.png")
    def payload(self):
        return {"task":"ca_contact", "sequence":"A"*8, "query_atoms":["chain_1:1:CA","chain_1:7:CA"],
                "contact_cutoff_angstrom":8., "coordinates":{"chain_1:1:CA":[0,0,0],"chain_1:7:CA":[3,4,0]}}
    def test_distance_tool(self):
        self.assertEqual(execute_tool(self.payload(),"measure_distance",{"atom_pair":self.payload()["query_atoms"]})["distance_angstrom"],5.)
    def test_tool_no_file_access(self):
        with self.assertRaises(ValueError): execute_tool(self.payload(),"read_file",{"path":"labels_private/test.json"})
    def test_tool_no_extra_args(self):
        with self.assertRaises(ValueError): execute_tool(self.payload(),"measure_distance",{"atom_pair":self.payload()["query_atoms"],"path":"x"})
    def test_missing_tool(self):
        p=self.payload(); p["coordinates"].pop("chain_1:7:CA")
        self.assertIsNone(execute_tool(p,"measure_distance",{"atom_pair":p["query_atoms"]})["distance_angstrom"])
    def test_nonfinite_tool(self):
        p=self.payload(); p["coordinates"]["chain_1:1:CA"][0]=float("nan")
        with self.assertRaises(ValueError): execute_tool(p,"measure_distance",{"atom_pair":p["query_atoms"]})
    def test_alignment_preserves_handedness_and_distance(self):
        a=np.array([[0.,0,0],[1,0,0],[0,2,0],[0,0,3]])
        rotation=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
        b=a@rotation+[4,5,6]
        fit,rmsd=align_ca(a,b)
        self.assertLess(rmsd,1e-12)
        self.assertAlmostEqual(np.linalg.norm(fit[1]-fit[2]),np.linalg.norm(b[1]-b[2]))
    def test_invalid_kept_in_confusion(self):
        m=classification_metrics(["contact","no_contact"],[None,"no_contact"],["contact","no_contact"])
        self.assertEqual(m["accuracy"],.5)
        self.assertEqual(m["confusion_with_invalid_column"][0][-1],1)
    def test_all_wrong_f1_zero(self):
        self.assertEqual(classification_metrics(["contact","no_contact"],["no_contact","contact"],["contact","no_contact"])["macro_f1_fixed_classes"],0.)
    def test_dual_definitions_explicit(self):
        for definition in ("gained=no_contact->contact","lost=contact->no_contact","retained=contact->contact","absent=no_contact->no_contact"):
            self.assertIn(definition,DUAL_V2)
    def test_agent_executes_real_tool_then_answers(self):
        class Mock:
            metadata={"type":"unit_test_mock_not_LLM"}
            def __init__(self): self.i=0
            def __call__(self,prompt):
                self.i+=1
                if self.i==1: return '{"action":"call_tool","tool":"measure_distance","arguments":{"atom_pair":["chain_1:1:CA","chain_1:7:CA"]}}',{}
                if '"distance_angstrom": 5.0' not in prompt: raise AssertionError("Actual tool result missing")
                return '{"answer":"contact","evidence":{"atom_pair":["chain_1:1:CA","chain_1:7:CA"],"distance_angstrom":5},"confidence":1,"abstain":false}',{}
        backend=ToolBackend(Mock(),extract_json,"agent")
        _,usage=backend(format_prompt(self.payload(),"single"))
        self.assertEqual(usage["model_calls"],2); self.assertEqual(usage["tool_calls"],1)
        self.assertEqual(usage["tool_trace"][0]["result"]["distance_angstrom"],5.)
    def test_failed_agent_preserves_cost(self):
        from conformation_grounding.tool_backend import ToolBackendError
        class Mock:
            metadata={"type":"unit_test_mock_not_LLM"}
            def __call__(self,prompt):return 'not json',{"input_tokens":123,"output_tokens":7}
        with self.assertRaises(ToolBackendError) as context:
            ToolBackend(Mock(),extract_json,"agent")(format_prompt(self.payload(),"single"))
        self.assertEqual(context.exception.usage["input_tokens"],123)
        self.assertEqual(context.exception.usage["model_calls"],1)
        self.assertEqual(context.exception.raw_response,'not json')

if __name__ == "__main__": unittest.main()
