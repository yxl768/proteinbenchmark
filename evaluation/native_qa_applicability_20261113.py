"""Execute the pinned official Prot2Chat parser on intact native assemblies and a control."""
import ast
from pathlib import Path
import gemmi
from biotite.structure import get_chains, filter_amino_acids
from biotite.structure.io import pdb
from conformation_grounding.io import ROOT,dump,sha256,read_jsonl

OUT=ROOT/'review/remaining_tasks_20261113/native_qa_applicability'
SOURCE=ROOT/'resources/prot2chat/upstream/prot2chat/preprocess.py'


def write_assembly(state,path,one_chain=False):
    st=gemmi.Structure();model=gemmi.Model('1')
    chains=state['chains'][:1] if one_chain else state['chains']
    for k,record in enumerate(chains):
        chain=gemmi.Chain(chr(65+k))
        for pos in sorted(record['backbone'],key=int):
            atoms=record['backbone'][pos];res=gemmi.Residue();res.seqid=gemmi.SeqId(int(pos),' ')
            res.name=gemmi.expand_one_letter(record['sequence'][int(pos)-1],gemmi.ResidueKind.AA);res.het_flag='A'
            for name in ('N','CA','C','O'):
                atom=gemmi.Atom();atom.name=name;atom.element=gemmi.Element(name[0])
                atom.pos=gemmi.Position(*atoms[name]);atom.occ=1.;res.add_atom(atom)
            chain.add_residue(res)
        model.add_chain(chain)
    st.add_model(model);path.parent.mkdir(parents=True,exist_ok=True);st.write_pdb(str(path))


def main():
    tree=ast.parse(SOURCE.read_text(encoding='utf8'))
    names={'filter_N_CA_C_O','load_structure'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==names
    # Extract the two exact author function definitions to avoid loading all nine
    # encoders or initializing the author's command-line arguments. No AST edits.
    ns=dict(pdb=pdb,get_chains=get_chains,filter_amino_acids=filter_amino_acids)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),'exec'),ns)
    sources=[ROOT/'review/remaining_tasks_20261110/heteromers/selected_cases.jsonl',
             ROOT/'review/remaining_tasks_20261110/bovine_insulin_AB/selected_cases.jsonl',
             ROOT/'review/remaining_tasks_20261113/atcase/selected_cases.jsonl']
    cases=[c for path in sources for c in read_jsonl(path)]
    rows=[]
    for case in cases:
        for side,state in case['states'].items():
            name=case['group']+'_'+side;path=OUT/'inputs'/(name+'.pdb')
            write_assembly(state,path)
            row=dict(pair_id=case['pair_id'],state=side,native_chains=len(state['chains']),
                input_sha256=sha256(path),source_coordinate_sha256=state['sha256'],source_assembly=state['assembly_id'])
            try:
                result=ns['load_structure'](str(path));row.update(status='accepted',parsed_chains=len(get_chains(result)))
            except (AssertionError,ValueError) as exc:row.update(status='unsupported',error_type=type(exc).__name__,reason=str(exc))
            rows.append(row)
    control=OUT/'inputs/single_chain_control.pdb';write_assembly(cases[0]['states']['A'],control,True)
    parsed=ns['load_structure'](str(control));assert len(get_chains(parsed))==1
    assert len(rows)==6 and all(r['status']=='unsupported' and r['reason']=='single protein only' for r in rows)
    audit=dict(date='2026-11-13',source='https://github.com/wangzc1233/Prot2Chat',parser_source_sha256=sha256(SOURCE),
        exact_function_AST=True,actual_multichain_parser_calls=len(rows),single_chain_control_passed=True,
        native_llm_generations=0,qa_accuracy=None,rows=rows,
        conclusion='Pinned official preprocessing rejects all six intact multichain assemblies before model inference. These are unsupported inputs, not six failed model answers. Do not collapse chains and claim native support.',
        other_model_review=dict(model='BioMatrix',source='https://arxiv.org/html/2606.22138v1',
            evidence='The primary paper describes per-chain PDB structure tokenization (section 3.1.3) and 1D protein-protein interaction tasks (section 8.1.2). No joint multichain QA input contract was verified in this review.',
            conclusion='Not selected as a verified native-multichain QA baseline; this does not prove that every possible implementation is incapable. No weights downloaded and no model run claimed.'))
    dump(OUT/'audit.json',audit)
    print(dict(multichain_parser_calls=len(rows),unsupported=len(rows),single_chain_control_passed=True,native_llm_generations=0))


if __name__=='__main__':main()
