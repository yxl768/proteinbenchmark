"""Audit the author-linked demo's fixed-chain loader, not LLM accuracy."""
import ast,json
from pathlib import Path
from typing import List
import requests,numpy as np,biotite.structure
from biotite.structure import get_chains,filter_backbone
from biotite.structure.residues import get_residues
from biotite.structure.io import pdb,pdbx
from biotite.sequence import ProteinSequence
from conformation_grounding.io import ROOT,load,dump,sha256
from evaluation.native_llm_input_audit_20261113 import functions,INPUTS

def main():
    folder=ROOT/'resources/remaining_tasks_20261114/native_llm_sources/ProteinGPT_space'
    revision=load(folder/'metadata.json')['sha'];assert revision=='236b7d594d60729f1a8349a2088f3d83d92a5429'
    source=folder/'esm__inverse_folding__util.py'
    url='https://huggingface.co/spaces/AI-BIO/ProteinGPT-Llama3/resolve/'+revision+'/esm/inverse_folding/util.py'
    if not source.exists():
        r=requests.get(url,timeout=30);r.raise_for_status();source.write_bytes(r.content)
    tree=ast.parse((folder/'utils.py').read_text(encoding='utf8'))
    encoder=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='encode')
    calls=[n for n in ast.walk(encoder) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='load_coords']
    assert len(calls)==1 and isinstance(calls[0].args[1],ast.Constant) and calls[0].args[1].value=='A'
    ns=functions(source,['load_structure','extract_coords_from_structure','load_coords','get_atom_coords_residuewise'],
        dict(biotite=biotite,pdb=pdb,pdbx=pdbx,get_chains=get_chains,filter_backbone=filter_backbone,get_residues=get_residues,ProteinSequence=ProteinSequence,np=np,List=List))
    rows=[]
    for path in sorted(p for p in INPUTS.glob('*.pdb') if p.name!='single_chain_control.pdb'):
        structure=pdb.get_structure(pdb.PDBFile.read(str(path)),model=1)
        lengths={str(c):len(get_residues(structure[structure.chain_id==c])[0]) for c in get_chains(structure)}
        coords,sequence=ns['load_coords'](str(path),'A')
        assert len(sequence)==lengths['A'] and coords.shape==(lengths['A'],3,3) and len(lengths)>1
        rows.append(dict(input=path.relative_to(ROOT).as_posix(),input_sha256=sha256(path),chain_lengths=lengths,selected_chain='A',
            returned_residues=len(sequence),omitted_residues=sum(lengths.values())-len(sequence),native_complete_assembly=False))
    names={'app.py':'app.py','utils.py':'utils.py','configs__evaluation.yaml':'configs/evaluation.yaml',
        'minigpt4__configs__models__minigpt4.yaml':'minigpt4/configs/models/minigpt4.yaml','esm__inverse_folding__util.py':'esm/inverse_folding/util.py'}
    checkpoint='minigpt4/ft/Meta-Llama-3-8B-Instruct-hf/20240609203/checkpoint_5.pth'
    exists=checkpoint in {s['rfilename'] for s in load(folder/'metadata.json')['siblings']}
    result=dict(date='2026-11-14',revision=revision,author_link='https://yijia-xiao.com/',
        author_link_evidence='ProteinGPT publication entry explicitly links this AI-BIO/ProteinGPT-Llama3 Space.',
        source_files=[dict(path=(folder/n).relative_to(ROOT).as_posix(),sha256=sha256(folder/n),url='https://huggingface.co/spaces/AI-BIO/ProteinGPT-Llama3/resolve/'+revision+'/'+remote) for n,remote in names.items()],
        checkpoint_path=checkpoint,checkpoint_listed_in_space=exists,checkpoint_downloaded_or_loaded=False,
        calls=6,scope='Exact author utility function ASTs called with chain A as hard-coded in the Space encode helper. The helper model.sample and neural encoders were not run. App requires .pt features. Six additional parser calls on the same existing intact assemblies; not six LLM predictions.',
        raw_loader_called=True,rows=rows,native_llm_generations=0,qa_accuracy=None)
    assert len(rows)==6 and exists
    dump(ROOT/'review/remaining_tasks_20261114/proteingpt_space_audit.json',result)
    print(dict(revision=revision,official_demo_confirmed=True,checkpoint_listed=exists,parser_calls=6,all_selected_A=True,native_llm_generations=0))

if __name__=='__main__':main()
