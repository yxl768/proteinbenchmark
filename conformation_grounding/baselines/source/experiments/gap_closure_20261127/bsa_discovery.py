"""Extend the original complete-atom BSA protocol to independent deposited dimers."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from hashlib import sha256 as sha_bytes
import importlib.util
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.spatial import cKDTree

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, fetch, load, sha256, write_jsonl
from conformation_grounding.publication_contact import deposited_chemistry
from evaluation.pocket_family_blind_20261115 import freeze

EXP = ROOT / 'experiments/gap_closure_20261127'
OUT = ROOT / 'review/gap_closure_20261127/bsa'
RES = ROOT / 'resources/gap_closure_20261127/structures'
PARENT = ROOT / 'review/missing_experiments_20261126/bsa26'
NOMINATIONS = (
    ('thermophile_citrate_synthase', '1IOM', '1IXE'),
    ('pig_citrate_synthase', '1CTS', '2CTS'),
    ('lupin_SAHase_Ade_Ado', '3ONE', '3OND'),
    ('lupin_SAHase_Ade_Cor', '3ONE', '3ONF'),
    ('lab_ribokinase', '1RKA', '1RK2'),
    ('lab_ribokinase_second', '1RKA', '1RKS'),
    ('archaeal_nucleoside_kinase', '2C49', '2C4E'),
    ('archaeal_PRPP_ADP_ATP', '3LRT', '3LPN'),
    ('archaeal_PRPP_ADP_R5P', '3LRT', '3MBI'),
    ('archaeal_PRPP_ADP_R5P_repeat', '3NAG', '3MBI'),
    ('thermophile_PEPCK', '1XKV', '1J3B'),
    ('thermophile_hexokinase', '2E2N', '2E2O'),
    ('thermophile_hexokinase_ADP', '2E2P', '2E2Q'),
    ('yeast_OMP_decarboxylase', '1DQW', '1DQX'),
    ('yeast_TIM', '1YPI', '2YPI'),
    ('rabbit_TIM', '1R2R', '1R2S'),
    ('lab_TRP_repressor_apo_bound', '1WRP', '3WRP'),
    ('lab_TRP_repressor_repeat', '1WRP', '2WRP'),
    ('bovine_BLG_pH', '1BSY', '1BSZ'),
    ('bovine_BLG_palmitate', '1BEB', '1B0O'),
    ('bovine_BLG_retinol', '1BSQ', '1GX8'),
    ('yeast_TAL_open_closed', '1UCW', '1UCX'),
    ('yeast_chorismate_mutase', '2CSM', '4CSM'),
    ('yeast_chorismate_mutase_repeat', '1CSM', '3CSM'),
    ('yeast_glutathione_synthase', '1M0T', '1M0W'),
    ('yeast_pyruvate_kinase', '1A3X', '1A3W'),
    ('lab_PFK_unliganded_bound', '2PFK', '1PFK'),
    ('thermophile_PFK_allostery', '4PFK', '6PFK'),
    ('yeast_guanylate_kinase', '1EX6', '1EX7'),
    ('yeast_SOD', '1SDY', '2JCW'),
    ('plant_glutamate_dehydrogenase', '6YEH', '6YEI'),
    ('lactococcus_beta_PGM', '6H8U', '2WF8'),
    ('human_GAC_lid', '7SBN', '7SBO'),
)

def original():
    module = importlib.util.spec_from_file_location('bsa26_surface', PARENT/'prepare.py')
    reference = importlib.util.module_from_spec(module)
    module.loader.exec_module(reference)
    reference.PLAN=load(PARENT/'protocol.selection.json')
    return reference

def assembly_rows(s):
    doc = s['doc']
    selected = []
    for aid, expr, labels in zip(doc.get('_pdbx_struct_assembly_gen.assembly_id', []),
                                 doc.get('_pdbx_struct_assembly_gen.oper_expression', []),
                                 doc.get('_pdbx_struct_assembly_gen.asym_id_list', [])):
        if aid != '1':
            continue
        tokens = re.fullmatch(r'\(?([0-9,\-]+)\)?', expr)
        if tokens is None:
            raise ValueError('operator_product_unresolved')
        ops = []
        for piece in tokens[1].split(','):
            first, sep, last = piece.partition('-')
            ops.extend(map(str, range(int(first), int(last if sep else first)+1)))
        selected.extend((lab, op) for lab in labels.split(',') if lab in s['sequences'] for op in ops)
    if len(selected) not in (2,4) or len(set(selected)) != len(selected):
        raise ValueError(f'assembly1_protein_chain_count:{len(selected)}')
    return selected

def complete_atoms(s, label, op):
    seq = s['sequences'][label]
    doc = s['doc']
    heavy = {(int(pos), name) for ch,pos,name,element,model in zip(
        doc['_atom_site.label_asym_id'],doc['_atom_site.label_seq_id'],doc['_atom_site.label_atom_id'],
        doc['_atom_site.type_symbol'],doc['_atom_site.pdbx_PDB_model_num'])
        if ch == label and pos.isdigit() and element not in ('H','D') and model == '1'}
    expected = {(i, name) for i, aa in enumerate(seq,1)
                for name in ('N CA C O '+geo.SIDE[aa]).split() + (['OXT'] if i==len(seq) else [])}
    if heavy != expected:
        miss, extra = expected-heavy, heavy-expected
        raise ValueError(f'atom_completeness:{label}:missing={len(miss)}:extra={len(extra)}:OXT_present={(len(seq),"OXT") in heavy}')
    atoms = []
    for pos, name in sorted(expected):
        item = geo.atom(s,label,pos,name)
        atoms.append(dict(pos=pos,name=name,resname=seq[pos-1],element=name[0],site=item['atom_site_id'],
            xyz=geo.transformed(s,dict(label_chain=label,operation_id=op),item['xyz'],'1')))
    return atoms

def structure(pdb, path):
    doc = MMCIF2Dict(str(path))
    if doc.get('_entry.id', [''])[0].upper()!=pdb:
        raise ValueError('unexpected_deposited_entry')
    if doc.get('_exptl.method') != ['X-RAY DIFFRACTION']:
        raise ValueError('non_diffraction_or_mixed_method')
    if set(doc['_atom_site.pdbx_PDB_model_num']) != {'1'}:
        raise ValueError('multiple_deposited_models')
    if any(t!='polypeptide(L)' for t in doc.get('_entity_poly.type',[])):
        raise ValueError('nonprotein_assembly_partner')
    raw = geo.read_cif(path)
    copies = assembly_rows(raw)
    chains = []
    for lab, op in copies:
        auth, = {a for x,a in zip(doc['_atom_site.label_asym_id'],doc['_atom_site.auth_asym_id']) if lab==x}
        chemistry = deposited_chemistry(doc,auth,lab)
        if chemistry['quarantine_reasons']:
            raise ValueError('deposited_chemistry:' + ','.join(chemistry['quarantine_reasons']))
        chains.append(dict(label=lab, operation=op, auth=auth, sequence=raw['sequences'][lab],
                           chemistry=chemistry, atoms=complete_atoms(raw,lab,op)))
    provenance = dict(pdb=pdb, sha256=sha256(path), path=path.relative_to(ROOT).as_posix(),
        citation='https://www.rcsb.org/structure/'+pdb, chains=[{k:v for k,v in c.items() if k not in ('atoms','sequence')}|
              dict(length=len(c['sequence']),atoms=len(c['atoms'])) for c in chains],
        parser_coordinate_error_A=raw['parser_error'], crystal_cell={k:v for k,v in doc.items() if k.startswith('_cell.length_')},
        source_resolution_A=doc.get('_refine.ls_d_res_high'), diffraction_date=doc.get('_diffrn_detector.pdbx_collection_date'))
    return chains, provenance

def role(c):
    return tuple(c['sequence'])

def fingerprint(a,b):
    x = np.array([r['xyz'] for r in a['atoms'] if r['name']=='CA'])
    y = np.array([r['xyz'] for r in b['atoms'] if r['name']=='CA'])
    return {(i,j) for i,js in enumerate(cKDTree(x).query_ball_tree(cKDTree(y),8.0)) for j in js}

def match(a,b):
    # Biological dimers need no interface selection. In homotetramers use the
    # most conserved cross-chain contact topology and retain equal mappings.
    if Counter(map(role,a)) != Counter(map(role,b)):
        raise ValueError('complete_assembly_sequences_or_stoichiometry_differ')
    proposals = []
    for k,l in combinations(range(len(a)),2):
        target = fingerprint(a[k],a[l])
        if not target:
            continue
        for i,j in combinations(range(len(b)),2):
            for p,q in ((i,j),(j,i)):
                if (role(a[k]),role(a[l])) != (role(b[p]),role(b[q])):
                    continue
                if any(a[x]['chemistry']['disulfide_topology']!=b[y]['chemistry']['disulfide_topology']
                       for x,y in ((k,p),(l,q))):
                    continue
                candidate = fingerprint(b[p],b[q])
                if not candidate:
                    continue
                similarity = len(target & candidate)/len(target | candidate)
                proposals.append((similarity,len(target),k,l,p,q))
    if not proposals:
        raise ValueError('no_contacting_correspondent_protein_interface')
    proposals.sort(key=lambda x:(-x[0],-x[1],*x[2:]))
    best = proposals[0]
    if len(a)>2 and best[0]<0.5:
        raise ValueError('ambiguous_multimer_interface_topology')
    return best, [q for q in proposals if q[:2]==best[:2]]

def score_geometry(task):
    name, sid, a, b, provenance = task
    ref=original()
    try:
        best, alternatives=match(a,b)
        _,_,k,l,i,j=best
        cs={'A':[a[k]['atoms'],a[l]['atoms']], 'B':[b[i]['atoms'],b[j]['atoms']]}
        sequences=[a[k]['sequence'],a[l]['sequence']]
        targets={}; sensitivity={}
        for state, chains in cs.items():
            base=ref.surface(chains,960)
            verify=ref.surface(chains,960,True)
            if max(abs(verify[key]-base[key]) for key in base)>1e-6:
                raise ValueError('independent_surface_mismatch')
            targets[state]=base
            sensitivity[state]=dict(sample_240=ref.surface(chains,240),sample_3840=ref.surface(chains,3840),
                rigid_960=ref.surface(ref.moved(chains),960),independent_960=verify)
        deltas = {mode:sensitivity['B'][mode]['bsa_total']-sensitivity['A'][mode]['bsa_total'] for mode in sensitivity['A']}
        delta=targets['B']['bsa_total']-targets['A']['bsa_total']
        labels={ref.label(x) for x in [delta,*deltas.values()]}
        if len(labels)!=1:
            return dict(case=name,entry_ids=sid,status='label_sensitive_to_grid_or_rigid_transform',delta=delta,delta_sensitivity=deltas)
        if len(a)>2:
            # The primary result is not sensitive to which symmetry-equivalent
            # best match is chosen. Other tied interface labels must agree.
            for _,_,s,t,u,v in alternatives[1:]:
                alt=ref.surface([b[u]['atoms'],b[v]['atoms']],960)['bsa_total']-ref.surface([a[s]['atoms'],a[t]['atoms']],960)['bsa_total']
                if ref.label(alt)!=ref.label(delta) or abs(alt-delta)>50:
                    raise ValueError('tied_multimer_mappings_disagree')
        return dict(case=name,entry_ids=sid,status='geometry_completed',provenance=provenance,
                    matching={'selected':list(best),'ties':alternatives}, sequences=sequences,
                    coordinates=cs, targets=targets,sensitivity=sensitivity,delta=delta,label=ref.label(delta))
    except ValueError as error:
        return dict(case=name,entry_ids=sid,status=str(error))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    RES.mkdir(parents=True,exist_ok=True)
    freeze(EXP/'bsa_selection.json',dict(cases=NOMINATIONS,
        protocol_sha256=sha256(PARENT/'protocol.selection.json'), source_code_sha256=sha256(PARENT/'prepare.py'),
        implementation_sha256=sha256(__file__), selection='Source nominations before geometry or model output. All complete assembly 1 protein chains, canonical chemical sequence, each heavy atom including OXT at full occupancy, with no ambiguous alternate atoms. Preserve assembly coordinates.',
        comparable='Homo/heterodimers or tetramers of the same sequence composition and copy counts. Match isolated chain pair by physical cross-chain contacts. Resolve tied tetramer topologies by requiring consistent BSA results.',
        label_stability='Require agreement across 240, 960, 3840 points, two independent implementations at 960 points, and proper rigid motion. Report cases whose labels are grid sensitive.',
        no_model_outputs_used=True))
    ids=sorted({entry for _,a,b in NOMINATIONS for entry in (a,b)})
    files={}
    failures={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending={p:pool.submit(fetch,f'https://files.rcsb.org/download/{p}.cif',RES/(p+'.cif')) for p in ids}
        for pdb,future in pending.items():
            try:
                future.result()
                files[pdb]=RES/(pdb+'.cif')
            except Exception as error:
                failures[pdb]=f'download:{error}'
    admitted={}
    for pdb,path in files.items():
        try:
            admitted[pdb]=structure(pdb,path)
        except (ValueError,KeyError,RuntimeError) as error:
            failures[pdb]=str(error)
    audit=dict(nominated=len(NOMINATIONS),nominated_entries=len(ids),downloaded_entries=len(files),
        eligible_entries={p:v[1] for p,v in admitted.items()}, rejected_entries=failures,
        source_files={p:sha256(path) for p,path in files.items()})
    dump(OUT/'entry_audit.json',audit)
    jobs=[];results=[]
    for name,x,y in NOMINATIONS:
        if x not in admitted or y not in admitted:
            results.append(dict(case=name,entry_ids=[x,y],status='entry_ineligible',reasons={p:failures[p] for p in (x,y) if p in failures}))
            continue
        a,ap=admitted[x];b,bp=admitted[y]
        jobs.append((name,[x,y],a,b,[ap,bp]))
    print('Ready for BSA',len(jobs),'pairs from',len(admitted),'eligible entries',flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(score_geometry,jobs):
            results.append(row)
            print(row['case'],row['status'],row.get('delta'),row.get('label'),flush=True)
    write_jsonl(OUT/'full_geometry_private.jsonl',results)
    dump(OUT/'summary.json',dict(foreseen_cases=len(NOMINATIONS),cases=Counter(r['status'] for r in results),
        completed=[{k:r[k] for k in ('case','entry_ids','delta','label')} for r in results if r['status']=='geometry_completed'],
        experimental_scope='protein-only buried solvent-accessible area of an isolated chain pair in deposited assembly',
        geometry_sha256=sha256(OUT/'full_geometry_private.jsonl'),model_outputs=0))

if __name__ == '__main__':
    main()