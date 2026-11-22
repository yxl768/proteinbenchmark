"""Audit Evolla's documented chain selection; execute only the B-factor helper, no LLM."""
import ast
import numpy as np
from Bio.PDB import PDBParser,MMCIFParser
from conformation_grounding.io import ROOT,load,dump,sha256
SRC=ROOT/'resources/remaining_tasks_20261114/native_llm_sources/Evolla'
INPUTS=ROOT/'review/remaining_tasks_20261113/native_qa_applicability/inputs'

def main():
    producer=SRC/'scripts/get_input_files.py';helper=SRC/'utils/foldseek_util.py'
    tree=ast.parse(producer.read_text(encoding='utf8'))
    selections=[n for n in ast.walk(tree) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=='result']
    assert len(selections)==1 and isinstance(selections[0].slice,ast.Constant) and selections[0].slice.value=='A'
    node,=[n for n in ast.parse(helper.read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='extract_plddt']
    ns=dict(np=np,PDBParser=PDBParser,MMCIFParser=MMCIFParser)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(helper),'exec'),ns)
    rows=[]
    for p in sorted(INPUTS.glob('*.pdb')):
        if p.name=='single_chain_control.pdb':continue
        st=PDBParser(QUIET=True).get_structure('x',str(p));counts={c.id:len(list(c.get_residues())) for c in st[0]}
        values=ns['extract_plddt'](str(p));assert len(values)==counts['A']<sum(counts.values())
        rows.append(dict(input=p.relative_to(ROOT).as_posix(),input_sha256=sha256(p),chain_residues=counts,
            official_helper_returned_residues=len(values),official_producer_selected_chain='A'))
    dump(ROOT/'review/remaining_tasks_20261114/evolla_input_audit.json',dict(
        public_revision=load(SRC/'inventory.json'),source_hashes={p.relative_to(SRC).as_posix():sha256(p) for p in (producer,helper)},
        verified_producer_AST_selects_chain_A=True,exact_AST_helper_invocations=len(rows),rows=rows,
        foldseek_executions=0,llm_generations=0,qa_accuracy=None,
        scope='Source audit of official TSV producer plus actual B-factor helper calls on six intact complexes. Not an end-to-end Foldseek run or LLM evaluation. The documented producer selects chain A; a qualifying joint assembly representation was not established. Existing public weights are acknowledged, not described as unavailable.'))
    print('EVOLLA source selects chain A; helper calls=',len(rows),'LLM calls=0')

if __name__=='__main__':main()
