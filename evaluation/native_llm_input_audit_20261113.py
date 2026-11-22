"""Execute public preprocessing on intact complexes, without model generation.

Exact author function ASTs are used to avoid unrelated model/CLI initialization.
The tested STELLA ESM3 path calls the installed official ESMProtein.from_pdb;
the dependency version and source hashes are recorded explicitly.
"""
import ast
import dataclasses
import io
import importlib.metadata
from pathlib import Path
from typing import Optional, List
import warnings
import numpy as np
import biotite.structure
from biotite.structure import get_chains, filter_backbone
from biotite.structure.residues import get_residues
from biotite.structure.io import pdb, pdbx
from biotite.sequence import ProteinSequence
from Bio.PDB import PDBParser
from esm.sdk.api import ESMProtein
from conformation_grounding.io import ROOT, dump, load, sha256

SRC = ROOT / 'resources/remaining_tasks_20261113/native_llm_sources'
OUT = ROOT / 'review/remaining_tasks_20261113/native_llm_input_audit'
INPUTS = ROOT / 'review/remaining_tasks_20261113/native_qa_applicability/inputs'


def functions(path, names, ns):
    nodes = [n for n in ast.parse(path.read_text(encoding='utf8')).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return ns


def main():
    gpt_source = SRC / 'OviaLabs_ProteinGPT/src/esm/inverse_folding/util.py'
    gpt = functions(gpt_source, ['load_structure', 'extract_coords_from_structure', 'load_coords', 'get_atom_coords_residuewise'],
        dict(biotite=biotite, pdb=pdb, pdbx=pdbx, get_chains=get_chains, filter_backbone=filter_backbone,
             get_residues=get_residues, ProteinSequence=ProteinSequence, np=np, List=List))
    tex_source = SRC / 'ProtTeX/ProToken/data/pipeline.py'
    constants = SRC / 'ProtTeX/ProToken/common/residue_constants.py'
    ns = dict(dataclasses=dataclasses, np=np, io=io, PDBParser=PDBParser, Optional=Optional, __name__=__name__)
    names = {'atom_types', 'atom_order', 'atom_type_num', 'restypes', 'restype_order', 'restype_num', 'restype_1to3', 'restype_3to1'}
    nodes = [n for n in ast.parse(constants.read_text(encoding='utf8')).body
             if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names]
    assert {n.targets[0].id for n in nodes} == names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(constants), 'exec'), ns)
    tex = functions(tex_source, ['Protein', 'from_pdb_string'], ns)
    stella_source = SRC / 'ocx-lab_STELLA/stella/model/multimodal_encoder/prot_struc_encoder.py'
    assert 'protein = ESMProtein.from_pdb(pdb_path)' in stella_source.read_text(encoding='utf8')
    assert 'prot_pdb = from_pdb_string(f.read())' in tex_source.read_text(encoding='utf8')
    rows = []
    paths = sorted(p for p in INPUTS.glob('*.pdb') if p.name != 'single_chain_control.pdb')
    assert len(paths) == 6
    for path in paths:
        structure = pdb.get_structure(pdb.PDBFile.read(str(path)), model=1)
        native_chains = list(get_chains(structure))
        native_lengths = {str(c): len(get_residues(structure[structure.chain_id == c])[0]) for c in native_chains}
        row = dict(input=path.relative_to(ROOT).as_posix(), input_sha256=sha256(path), native_chain_residues=native_lengths)
        # This generic util is present in ProteinGPT, but its demo only consumes .pt
        # caches. A utility accepting the file does not establish an end-to-end path.
        coords, seq = gpt['load_coords'](str(path), None)
        row['ProteinGPT_bundled_util'] = dict(status='accepted_as_flat_sequence', residues=len(seq),
            coordinate_shape=list(coords.shape), native_chain_count=len(native_chains),
            returned_chain_ids=False, inserted_chain_break_rows=len(coords) - sum(native_lengths.values()),
            native_multichain_contract_verified=False)
        assert len(seq) == sum(native_lengths.values()) and len(coords) == len(seq)
        try:
            tex['from_pdb_string'](path.read_text(encoding='utf8'))
            row['ProtTeX'] = dict(status='accepted')
        except ValueError as exc:
            row['ProtTeX'] = dict(status='unsupported', reason=str(exc))
        protein = ESMProtein.from_pdb(str(path))
        observed = int(np.isfinite(protein.coordinates[:, 1, 0].numpy()).sum())
        row['STELLA_ESM3_input'] = dict(status='selected_first_chain', returned_sequence_length=len(protein.sequence),
            observed_CA=observed, selected_chain=native_chains[0], native_total_observed_residues=sum(native_lengths.values()),
            omitted_observed_residues=sum(native_lengths.values()) - observed,
            end_to_end_STELLA_model_run=False)
        assert observed == native_lengths[native_chains[0]] and observed < sum(native_lengths.values())
        assert row['ProtTeX']['status'] == 'unsupported'
        rows.append(row)
    control = INPUTS / 'single_chain_control.pdb'
    cp = tex['from_pdb_string'](control.read_text(encoding='utf8'))
    assert len(cp.aatype) > 0
    import esm.sdk.api, esm.utils.structure.protein_chain
    source_files = [gpt_source, tex_source, constants, stella_source, Path(esm.sdk.api.__file__), Path(esm.utils.structure.protein_chain.__file__)]
    audit = dict(date='2026-11-13', exact_extracted_AST=True,
        public_revisions=load(SRC / 'inventory.json') + [load(SRC / 'ProtTeX_inventory.json')],
        local_esm_dependency_version=importlib.metadata.version('esm'),
        sources=[dict(path=p.relative_to(ROOT).as_posix(), sha256=sha256(p)) for p in source_files],
        complex_parser_invocations=18, prottex_single_chain_control_passed=True,
        native_llm_generations=0, qa_accuracy=None, rows=rows,
        scope='Input-path audit, not model accuracy. ProteinGPT util flattens without returning chain boundaries; its public demo requires unaudited feature caches. ProtTeX default tokenizer parser rejects multi-chain files. The tested STELLA ESM3 path selects one chain. Other STELLA encoders are not inferred to share this result.',
        checkpoint_notes='ProteinGPT official evaluation YAML points to a local checkpoint. A separate AI-BIO Space lists checkpoints, but provenance correspondence and joint-complex feature pipeline were not verified; no claim that all ProteinGPT weights are unavailable.',
        result='No qualifying complete native-multichain LLM QA path was established by these tests. Keep this experiment missing; no splitting, flattening or custom training is reclassified as an official native baseline.')
    dump(OUT / 'audit.json', audit)
    print(dict(complex_parser_invocations=18, prottex_rejections=6, stella_first_chain_only=6,
               proteingpt_flat_util=6, native_llm_generations=0))


if __name__ == '__main__': main()
