"""Independent audit of the APObind Fab hit; no changes to frozen screening rules."""
from collections import Counter, defaultdict
import hashlib
import math
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1

from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256
from conformation_grounding.week2_pocket import SIDE, RADII
from evaluation.pocket_atom_audit_20261113 import atoms
from evaluation.strict_pocket_audit_20261114 import independent_grid, chemical_sequence
from evaluation.crossfamily_pockets_20261110 import state
from evaluation.pocket_composite_20261110 import obstructions

OUT = ROOT / 'review/md_reaudit_20261114/fab_pocket_audit'
META = ROOT / 'resources/md_reaudit_20261114/fab_audit'
SOURCE = ROOT / 'review/md_reaudit_20261114/apobind_expansion'


def transform(v, rot, tr):
    return [math.fsum(v[i]*rot[i][j] for i in range(3))+tr[j] for j in range(3)]


def independent_defects(rows, sequence, rot, tr, center):
    """Scalar CIF-column traversal; all polymer partners, no missing atom completion."""
    by_pos = defaultdict(list)
    for a in rows:
        by_pos[int(a['label_seq_id'])].append(a)
    ca, issues = {}, {}
    for pos, mon in enumerate(sequence, 1):
        aa = by_pos[pos]
        names = [a['label_atom_id'] for a in aa]
        expected = set(('N CA C O '+SIDE[mon]).split()) if mon in SIDE else set()
        problems = []
        if not aa:
            problems.append('ALL_ATOMS_UNRESOLVED')
        elif not expected:
            problems.append('UNSUPPORTED_RESIDUE')
        else:
            problems += ['missing:'+x for x in sorted(expected-set(names))]
            optional = {'OXT'} if pos == len(sequence) else set()
            problems += ['unexpected:'+x for x in sorted(set(names)-expected-optional)]
            if any(a['label_comp_id'] != mon for a in aa):
                problems.append('CHEMICAL_COMPONENT_MISMATCH')
            if len(names) != len(set(names)) or any(a['label_alt_id'] not in ('.','?') or float(a['occupancy']) != 1 for a in aa):
                problems.append('ALTERNATE_DUPLICATE_OR_NONUNIT_OCCUPANCY')
        choices = [a for a in aa if a['label_atom_id']=='CA' and a['label_alt_id'] in ('.','?') and float(a['occupancy'])==1]
        if len(choices)==1:
            ca[pos] = transform(choices[0]['xyz'], rot, tr)
        if problems:
            issues[pos] = problems
    records = []
    for pos, problems in issues.items():
        if pos in ca:
            distances = [math.dist(ca[pos],center)]
            near = distances[0] <= 16
            flank = [pos]
        else:
            flank = [p for p in [max((i for i in ca if i<pos),default=0),min((i for i in ca if i>pos),default=0)] if p]
            distances = [math.dist(ca[i],center) for i in flank]
            near = all(d <= 16+3.85*abs(i-pos) for i,d in zip(flank,distances))
        records.append(dict(position=pos, issues=problems, locally_relevant=near,
                            bounding_CA_positions=flank, bounding_CA_distances_A=distances))
    return records


def main():
    row, = [r for r in read_jsonl(SOURCE/'cases.jsonl') if r['classification']!='evidence_insufficient']
    spec = row['candidate']
    assert (spec['holo'],spec['apo'],spec['holo_chain'],spec['apo_chain'],spec['ligand']) == ('4YHM','4YHL','H','H','4CC')
    all_atoms, sequences, family, chain_audits, envs = {}, {}, {}, [], {}
    for side,pdb in [('R','4YHM'),('T','4YHL')]:
        path = ROOT / row['provenance'][side]['path']
        assert sha256(path)==row['provenance'][side]['sha256']
        d = MMCIF2Dict(str(path))
        assert set(d['_atom_site.pdbx_PDB_model_num'])=={'1'}
        rr = atoms(path)
        # Both selected entries use identity assembly 1. Reject rather than silently
        # approximating a nonidentity operation in this targeted independent audit.
        aid, expr, chains = [tuple(d['_pdbx_struct_assembly_gen.'+k]) for k in ['assembly_id','oper_expression','asym_id_list']]
        assert aid==('1',) and expr==('1',)
        ix=d['_pdbx_struct_oper_list.id'].index('1')
        for i in range(1,4):
            assert float(d[f'_pdbx_struct_oper_list.vector[{i}]'][ix])==0
            for j in range(1,4):
                assert float(d[f'_pdbx_struct_oper_list.matrix[{i}][{j}]'][ix])==int(i==j)
        polylabels = sorted({a['label_asym_id'] for a in rr if a['label_seq_id'].isdigit()})
        assert polylabels==['A','B'] and set(polylabels)<=set(chains[0].split(','))
        all_atoms[side] = rr
        sequences[side] = {label:chemical_sequence(path,label) for label in polylabels}
        assert [len(sequences[side][c]) for c in polylabels]==[222,219]
        mapping=load(META/(pdb+'_mappings.json'))[pdb.lower()]
        family[side]={label:sorted(k for k,v in mapping['CATH'].items() if any(m['struct_asym_id']==label for m in v['mappings'])) for label in polylabels}
        for label in polylabels:
            direct=load(META/(pdb+'_'+label+'_instance.json'))
            cath=sorted(a['annotation_id'] for a in direct.get('rcsb_polymer_instance_annotation',[]) if a['type']=='CATH')
            assert cath==family[side][label]==['2.60.40.10']
            aa=[a for a in rr if a['label_asym_id']==label and a['label_seq_id'].isdigit()]
            for fitname,fit in row['fits'].items():
                rot=fit['rotation'] if side=='T' else np.eye(3).tolist()
                tr=fit['translation'] if side=='T' else [0,0,0]
                defects=independent_defects(aa,sequences[side][label],rot,tr,row['center'])
                chain_audits.append(dict(state=side,pdb=pdb,label_chain=label,auth_chain=aa[0]['auth_asym_id'],
                    alignment=fitname,heavy_atoms=len(aa),deposited_residues=len(sequences[side][label]),
                    defects=defects,local_defects=sum(x['locally_relevant'] for x in defects)))
        # Verify every assembly obstacle against raw polymer rows before rerunning grids.
        envs[side]=obstructions(state(pdb,'H'))
        for env,(xyz,radii) in envs[side].items():
            aa=[a for a in rr if a['label_seq_id'].isdigit() and (env!='chain' or a['label_asym_id']=='A')]
            actual=sorted((tuple(x),float(r)) for x,r in zip(xyz,radii))
            independent=sorted((tuple(a['xyz']),RADII[a['type_symbol']]) for a in aa)
            assert actual==independent
    assert sequences['R']==sequences['T']
    assert all(r['local_defects']==0 for r in chain_audits)
    write_jsonl(OUT/'all_partner_atom_audit.jsonl',chain_audits)

    lig=[a for a in all_atoms['R'] if a['label_comp_id']=='4CC' and not a['label_seq_id'].isdigit()]
    assert len({(a['label_asym_id'],a['auth_seq_id']) for a in lig})==1
    ccd_path=ROOT/'resources/remaining_tasks_20261113/ccd/4CC.cif'
    ccd=MMCIF2Dict(str(ccd_path))
    expected={n for n,e in zip(ccd['_chem_comp_atom.atom_id'],ccd['_chem_comp_atom.type_symbol']) if e not in ('H','D')}
    assert {a['label_atom_id'] for a in lig}==expected and len(lig)==len(expected)==row['ligand_atom_count']
    assert all(a['label_alt_id'] in ('.','?') and float(a['occupancy'])==1 for a in lig)
    targets=np.array([a['xyz'] for a in lig])
    assert np.max(abs(targets.mean(0)-row['center']))<1e-8
    apertures={}
    for side in ('R','T'):
        ca={int(a['label_seq_id']):a['xyz'] for a in all_atoms[side] if a['label_asym_id']=='A' and a['label_atom_id']=='CA' and a['label_seq_id'].isdigit()}
        centers=[[math.fsum(ca[p][i] for p in group)/len(group) for i in range(3)] for group in row['aperture_patches']]
        apertures[side]=math.dist(*centers)
        assert abs(apertures[side]-row['aperture'][side])<1e-8

    measures=[m for m in read_jsonl(SOURCE/'measurements.jsonl') if m['candidate_id']==spec['physical_sampling_sha256']]
    cache, grid_records={},[]
    for m in measures:
        if (m['spacing'],m['probe'])!=(.5,1.4):continue
        fit=row['fits'][m['alignment']]
        for side,envkey in [('R','R_env'),('T','T_env')]:
            xyz,radii=envs[side][m[envkey]]
            if side=='T':xyz=xyz@np.array(fit['rotation'])+fit['translation']
            key=(xyz.tobytes(),radii.tobytes())
            if key not in cache:
                cache[key]=independent_grid(xyz,radii,targets)
                print('FAB_INDEPENDENT_GRID',len(cache),side,m['alignment'],m[envkey],flush=True)
            got=cache[key]
            assert got['connected_A3']==m[side]['connected_A3'] and got['endpoints']==m[side]['endpoints']
            grid_records.append(dict(state=side,alignment=m['alignment'],environment=m[envkey],**got,matched=True))
    write_jsonl(OUT/'independent_grid.jsonl',grid_records)
    old=read_jsonl(ROOT/'review/remaining_tasks_20261114/strict_pockets/cases.jsonl')
    oldseq={}
    for r in old:
        p=r['spec'];s=state(p['holo'],p['holo_chain']);oldseq[r['pfam_group']]=seq1(''.join(s['seq']))
    aligner=PairwiseAligner();aligner.mode='global';aligner.match_score=1;aligner.mismatch_score=0;aligner.open_gap_score=-10;aligner.extend_gap_score=-.5
    comparisons=[]
    for label,seq in sequences['R'].items():
        a=seq1(''.join(seq))
        for group,b in oldseq.items():
            aln=aligner.align(a,b)[0]
            matches=sum(sum(x==y for x,y in zip(a[i:j],b[k:l])) for (i,j),(k,l) in zip(*aln.aligned))
            identity=matches/max(len(a),len(b))
            assert identity<.3
            comparisons.append(dict(new_label_chain=label,previous_pfam=group,matches=matches,global_identity_over_longer_sequence=identity))
    result=dict(passed=True,pair_id='4YHM_4YHL',target_chain='H',partner_chain='L',
        classification=row['classification'],label_scope='Strict relative geometry under frozen rules, not absolute biological open/closed state.',
        exact_chemical_sequences_both_partners=True,assembly_stoichiometry='H1L1 in both states, identity assembly 1',
        complete_local_atoms_all_partners=True,remote_missing_atoms_preserved=True,ligand='4CC',ligand_heavy_atoms=len(lig),
        independent_aperture_A=apertures,all_threshold_neighbors_pass=all(row['thresholds'].values()),
        source_sensitivity_measurements=len(measures),independent_grid_calls=len(cache),independent_grid_comparisons=len(grid_records),
        conservative_family='CATH:2.60.40.10',family_label='Immunoglobulin superfamily',pfam_annotation_available=False,
        family_evidence=family,comparison_with_previous_pocket_groups=comparisons,
        independent_from_previous_pocket_families=True,strict_pocket_pairs_total=4,strict_pocket_groups_total=3,
        train_dev_family_disjointness='Not established; not a new blind family holdout. Full immunoglobulin superfamily is one conservative group.',
        biological_scope='Engineered therapeutic Fab against a small-molecule anticoagulant; no wildtype/natural stable-gate claim.',
        human_signatures=0,model_generations_for_this_pair=0,
        source_sha256={side:p['sha256'] for side,p in row['provenance'].items()},
        metadata_sha256={p.name:sha256(p) for p in META.glob('*.json') if not p.name.endswith('source.json')},
        screen_sha256=sha256(SOURCE/'cases.jsonl'),script_sha256=sha256(__file__))
    dump(OUT/'summary.json',result)
    print('FAB_AUDIT_PASSED; STRICT_PAIRS=4; CONSERVATIVE_FAMILIES=3',flush=True)


if __name__=='__main__':main()
