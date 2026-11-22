"""Run the pinned EvoLlama all-chain encoder; never sample amino-acid sequences."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import List

import gemmi
import numpy as np
import torch
import torch.nn as nn

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from evaluation.native_qa_applicability_20261113 import write_assembly
from evaluation.pocket_atom_audit_20261113 import atoms
from evaluation.strict_pocket_audit_20261114 import chemical_sequence

SRC=ROOT/'resources/native_multichain_20261115/evolllama/upstream'
OUT=ROOT/'review/native_multichain_20261115/evolllama'
WEIGHT=ROOT/'resources/remaining_tasks_20261110/proteinmpnn/verified_v_48_020.pt'


def official_encoder():
    path=SRC/'src/model/protein_mpnn_utils.py'
    spec=importlib.util.spec_from_file_location('pinned_evolllama_mpnn',path)
    util=importlib.util.module_from_spec(spec);spec.loader.exec_module(util)
    wrapper=SRC/'src/model/structure_encoder.py'
    node=next(n for n in ast.parse(wrapper.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='ProteinMPNNStructureEncoder')
    ns=dict(torch=torch,nn=nn,copy=copy,List=List,**{n:getattr(util,n) for n in ('ProteinMPNN','parse_PDB','tied_featurize','StructureDatasetPDB')})
    # Exact official class AST; excludes unrelated TorchDrug/GearNet import and its
    # global nn.Module reassignment. No edits inside the selected class.
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(wrapper),'exec'),ns)
    return util,ns['ProteinMPNNStructureEncoder'](str(WEIGHT)).eval()


def from_identity_cif(pdb_id,labels):
    path=ROOT/'resources/remaining_tasks_20261110/pockets'/(pdb_id+'.cif')
    rows=atoms(path);chains=[]
    for label in labels:
        sequence=chemical_sequence(path,label)
        seq=''.join(gemmi.find_tabulated_residue(v).one_letter_code for v in sequence)
        coords={}
        for a in rows:
            if a['label_asym_id']!=label or not a['label_seq_id'].isdigit() or a['label_atom_id'] not in ('N','CA','C','O'):continue
            if a['label_alt_id'] not in ('.','?') or float(a['occupancy'])!=1:continue
            coords.setdefault(a['label_seq_id'],{})[a['label_atom_id']]=a['xyz']
        backbone={k:v for k,v in coords.items() if set(v)=={'N','CA','C','O'}}
        chains.append(dict(sequence=seq,backbone=backbone,label_chain=label))
    return dict(chains=chains,source_path=path.relative_to(ROOT).as_posix(),sha256=sha256(path),assembly_id='1' if pdb_id.startswith('4YH') else 'selected-chain-control')


def tensor_hash(t):return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(20261115)
    OUT.mkdir(parents=True,exist_ok=True);inputs=OUT/'inputs';inputs.mkdir(exist_ok=True)
    util,encoder=official_encoder()
    records=[]
    for file in ('review/remaining_tasks_20261110/heteromers/selected_cases.jsonl',
                 'review/remaining_tasks_20261110/bovine_insulin_AB/selected_cases.jsonl',
                 'review/remaining_tasks_20261113/atcase/selected_cases.jsonl'):
        case,=read_jsonl(ROOT/file)
        for side,state in case['states'].items():records.append(dict(name=case['group']+'_'+side,state=state,group=case['group'],scope='complete_native_assembly'))
    for pdb_id in ('4YHM','4YHL'):
        records.append(dict(name=pdb_id,state=from_identity_cif(pdb_id,['A','B']),group='immunoglobulin',scope='complete_identity_H1L1_assembly'))
    for pdb_id in ('7JJG','7K1P'):
        records.append(dict(name=pdb_id,state=from_identity_cif(pdb_id,['A']),group='PF00439',scope='single_chain_parser_control_not_a_complex_test'))
    assert len(records)==10
    rows=[]
    for record in records:
        path=inputs/(record['name']+'.pdb');state=record['state'];write_assembly(state,path)
        proteins=util.parse_PDB(str(path),ca_only=False);protein,=proteins
        chains=sorted(k[len('seq_chain_'):] for k in protein if k.startswith('seq_chain_'))
        f=util.tied_featurize([copy.deepcopy(protein)],torch.device('cpu'),{protein['name']:(chains,[])},None,None,None,None,None,ca_only=False)
        X,S,mask,lengths,chain_M,chain_encoding,*_=f;residue_idx=f[12]
        chemical=''.join(c['sequence'] for c in state['chains'])
        assert len(chains)==len(state['chains']) and int(chain_encoding.max())==len(chains)
        assert X.shape[1]==sum(len(protein['seq_chain_'+c]) for c in chains)
        # Chain-sensitive graph edges are actually used by the official encoder.
        with torch.inference_mode():
            output=encoder([str(path)])
            _,neighbors=encoder.model.features(X,mask,residue_idx,chain_encoding)
        nbr_chains=chain_encoding[0,neighbors[0]]
        inter=(nbr_chains!=chain_encoding[0,:,None]) & mask[0,:,None].bool() & mask[0,neighbors[0]].bool()
        assert output['representation'].shape[1]==X.shape[1]
        coordinates_by_chain={}
        cursor=0
        for c,source in zip(chains,state['chains']):
            length=len(protein['seq_chain_'+c]);observed_positions=sorted(map(int,source['backbone']))
            coordinates_by_chain[c]=dict(offset=cursor,parser_length=length,first_canonical_position=min(observed_positions),last_canonical_position=max(observed_positions),chemical_length=len(source['sequence']))
            cursor+=length
        sequence_lengths_match=len(chemical)==X.shape[1]
        sequence_content_match=chemical==protein['seq']
        within_default_length=len(chemical)+2<=2048 and X.shape[1]<=2048
        row=dict(name=record['name'],group=record['group'],scope=record['scope'],input=path.relative_to(ROOT).as_posix(),input_sha256=sha256(path),
            source=state['source_path'],source_sha256=state['sha256'],native_chains=len(chains),parser_chains=chains,chain_map=coordinates_by_chain,
            chemical_residues=len(chemical),parsed_rows=int(X.shape[1]),observed_complete_backbone=int(mask.sum()),interchain_neighbor_edges=int(inter.sum()),
            chain_encoding_sha256=tensor_hash(chain_encoding),residue_index_sha256=tensor_hash(residue_idx),coordinates_sha256=tensor_hash(X),
            embedding_sha256=tensor_hash(output['representation']),embedding_shape=list(output['representation'].shape),all_finite=bool(torch.isfinite(output['representation']).all()),
            sequence_lengths_match=sequence_lengths_match,sequence_content_match=sequence_content_match,within_default_length=within_default_length,
            default_fusion_candidate=sequence_lengths_match and sequence_content_match and within_default_length,
            actual_encoder_forward_calls=1)
        if record['group']=='human_hemoglobin':
            moved=copy.deepcopy(state)
            for chain in moved['chains']:
                for bb in chain['backbone'].values():
                    for key,v in bb.items():bb[key]=[-v[1]+10,v[0]-20,v[2]+30]
            mp=inputs/(record['name']+'_se3.pdb');write_assembly(moved,mp)
            with torch.inference_mode():transformed=encoder([str(mp)])
            difference=float((output['representation']-transformed['representation']).abs().max())
            row.update(se3_input=mp.relative_to(ROOT).as_posix(),se3_sha256=sha256(mp),se3_max_abs_difference=difference,
                       se3_within_fixed_002=difference<=.002,actual_encoder_forward_calls=2)
            torch.save(output,OUT/(record['name']+'_features.pt'))
        rows.append(row);print(record['name'],row['native_chains'],row['parsed_rows'],row['chemical_residues'],row['default_fusion_candidate'],flush=True)
    hb=[r for r in rows if r['group']=='human_hemoglobin'];assert len(hb)==2
    assert hb[0]['coordinates_sha256']!=hb[1]['coordinates_sha256'] and hb[0]['embedding_sha256']!=hb[1]['embedding_sha256']
    audit=dict(date='2026-11-15',official_code_revision='d76ecb4ec1fd20f2977c9c0921021d20febcaf79',
        official_hf_revision='59f5ea3eddc4a011ef1f650ef49762a3e9ce711d',variant='projection_tuning/protein_mpnn_esm2_650m',
        encoder_checkpoint_sha256=sha256(WEIGHT),torch=str(torch.__version__),device='cpu',dtype='float32',
        source_sha256={p.relative_to(SRC).as_posix():sha256(p) for p in [SRC/'src/model/protein_mpnn_utils.py',SRC/'src/model/structure_encoder.py',SRC/'src/model/core.py',SRC/'src/model/projection.py']},
        exact_official_encoder_class_AST=True,unrelated_imports_excluded=['TorchDrug','GearNet'],natural_structure_files=10,complete_multichain_files=8,
        single_chain_controls=2,additional_se3_files=2,actual_encoder_forward_calls=sum(r['actual_encoder_forward_calls'] for r in rows),
        native_llm_generations=0,hemoglobin_two_state_inputs_and_representations_differ=True,rows=rows,
        limitation='Encoder audit only. Sequence encoder, projection, LLM checkpoint loading and actual text generation remain to be verified. Longer/misaligned inputs are not silently truncated or relabeled as qualified.')
    dump(OUT/'input_audit.json',audit)


if __name__=='__main__':main()
