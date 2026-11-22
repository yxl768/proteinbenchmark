"""Independent atom/primary-grid audit and conservative grouping of strict positives."""
from collections import defaultdict
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1
from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation.pocket_atom_audit_20261113 import atoms
from evaluation.crossfamily_pockets_20261110 import state
from evaluation.pocket_composite_20261110 import obstructions

OUT=ROOT/'review/remaining_tasks_20261114/strict_pockets'


def positives():
    old_specs={r['apo']:r for r in load(ROOT/'resources/remaining_tasks_20261110/pocket_source_metadata.json')}
    newer={r['sampling_sha256']:r for r in load(ROOT/'experiments/remaining_tasks_20261113/pocket_sequence_matched_candidates.json')}
    result=[]
    for folder,specs in [('pocket_extension',old_specs),('pocket_sequence_matched',newer)]:
        p=ROOT/'review/remaining_tasks_20261113'/folder
        for row in read_jsonl(p/'cases.jsonl'):
            if row['classification']=='evidence_insufficient':continue
            spec=specs[row['sampling_sha256'] if folder=='pocket_sequence_matched' else row['id']]
            mm=[m for m in read_jsonl(p/'sensitivity.jsonl') if (m.get('sampling_sha256')==row.get('sampling_sha256') if folder=='pocket_sequence_matched' else m['id']==row['id'])]
            result.append(dict(spec=spec,row=row,measurements=mm,source=folder))
    assert len(result)==3
    return result


def chemical_sequence(path,label):
    d=MMCIF2Dict(str(path));lookup=dict(zip(d['_struct_asym.id'],d['_struct_asym.entity_id']))
    return [mon for eid,mon in zip(d['_entity_poly_seq.entity_id'],d['_entity_poly_seq.mon_id']) if eid==lookup[label]]


def independent_grid(xyz,radii,targets):
    """KD-tree distance queries over slabs, instead of painting atom-sized boxes."""
    spacing=.5;probe=1.4;center=targets.mean(0)
    bounds=np.vstack([xyz,targets,center-6,center+6]);margin=max(7.,float(max(radii))+probe+2*np.sqrt(3)*spacing)
    lo=np.floor((bounds.min(0)-center-margin)/spacing).astype(int);hi=np.ceil((bounds.max(0)-center+margin)/spacing).astype(int)
    origin=center+lo*spacing;shape=hi-lo+1
    axes=[origin[k]+np.arange(shape[k])*spacing for k in range(3)]
    yy,zz=np.meshgrid(axes[1],axes[2],indexing='ij');yz=np.column_stack([yy.ravel(),zz.ravel()])
    free=np.ones(tuple(shape),dtype=bool)
    trees=[(radius,cKDTree(xyz[radii==radius])) for radius in np.unique(radii)]
    for i,x in enumerate(axes[0]):
        q=np.column_stack([np.full(len(yz),x),yz]);ok=np.ones(len(q),bool)
        for radius,tree in trees:ok &= tree.query(q)[0]>=radius+probe+spacing*np.sqrt(3)/2
        free[i]=ok.reshape(yy.shape)
    # Flood from all exterior faces independently of the generator's corner seed.
    seed=np.zeros_like(free)
    seed[0]=free[0];seed[-1]=free[-1];seed[:,0]=free[:,0];seed[:,-1]=free[:,-1];seed[:,:,0]=free[:,:,0];seed[:,:,-1]=free[:,:,-1]
    exterior=ndimage.binary_propagation(seed,structure=ndimage.generate_binary_structure(3,1),mask=free)
    offsets=np.stack(np.meshgrid(*[np.arange(-12,13)]*3,indexing='ij'),axis=-1).reshape(-1,3)
    offsets=offsets[(offsets*offsets).sum(1)*spacing**2<=36+1e-8]
    roi=tuple((offsets-lo).T);idx=tuple(np.rint((targets-origin)/spacing).astype(int).T)
    return dict(connected_A3=float(exterior[roi].sum()*spacing**3),endpoints=np.flatnonzero(exterior[idx]).tolist())


def main():
    cases=positives();records=[];sequence_by_group={};grid_calls=0
    for case in cases:
        spec=case['spec'];row=case['row'];rr={};seqs={};meta={};ccd_checks=[]
        for side,pdbid in [('R',spec['holo']),('T',spec['apo'])]:
            provenance=row['provenance'][side];path=ROOT/provenance['path'];assert sha256(path)==provenance['sha256']
            rr[side]=atoms(path);seqs[side]=chemical_sequence(path,provenance['label_chain'])
            mp=ROOT/'resources/remaining_tasks_20261113/pocket_family_metadata'/(pdbid+'.json')
            meta[side]=load(mp)[pdbid.lower()]
        assert seqs['R']==seqs['T']
        protein=[a for a in rr['R'] if a['label_asym_id']==row['provenance']['R']['label_chain'] and a['label_seq_id'].isdigit()]
        instances=defaultdict(list)
        for a in rr['R']:
            if a['label_comp_id'] in spec['ligand'].split(',') and not a['label_seq_id'].isdigit():instances[(a['label_asym_id'],a['auth_seq_id'])].append(a)
        selected={k:aa for k,aa in instances.items() if min(math.dist(a['xyz'],b['xyz']) for a in aa for b in protein)<=4}
        assert len(selected)==len(spec['ligand'].split(','))
        for key,aa in selected.items():
            code=aa[0]['label_comp_id'];p=ROOT/'resources/remaining_tasks_20261113/ccd'/(code+'.cif');d=MMCIF2Dict(str(p))
            expected={n for n,e in zip(d['_chem_comp_atom.atom_id'],d['_chem_comp_atom.type_symbol']) if e not in ('H','D')}
            observed=[a['label_atom_id'] for a in aa]
            assert set(observed)==expected and len(observed)==len(expected)
            assert all(float(a['occupancy'])==1 and a['label_alt_id'] in ('.','?') for a in aa)
            ccd_checks.append(dict(component=code,instance=list(key),heavy_atoms=len(aa),complete=True,ccd_sha256=sha256(p)))
        xyz=[a['xyz'] for aa in selected.values() for a in aa];center=[sum(v[k] for v in xyz)/len(xyz) for k in range(3)]
        assert math.dist(center,row['center'])<1e-8 and len(xyz)==row['ligand_atom_count']
        aperture={}
        for side in ('R','T'):
            ca=defaultdict(list)
            for a in rr[side]:
                if a['label_asym_id']==row['provenance'][side]['label_chain'] and a['label_atom_id']=='CA' and a['label_seq_id'].isdigit():ca[int(a['label_seq_id'])].append(a['xyz'])
            centers=[]
            for patch in row['aperture_patches']:
                assert all(len(ca[p])==1 for p in patch)
                centers.append([sum(ca[p][0][k] for p in patch)/len(patch) for k in range(3)])
            aperture[side]=math.dist(*centers);assert abs(aperture[side]-row['aperture'][side])<1e-8
        famR={k for k,v in meta['R']['Pfam'].items() if any(m['chain_id']==spec['holo_chain'] for m in v['mappings'])}
        famT={k for k,v in meta['T']['Pfam'].items() if any(m['chain_id']==spec['apo_chain'] for m in v['mappings'])}
        assert len(famR)==1 and famR==famT
        family=next(iter(famR));sequence_by_group[family]=seq1(''.join(seqs['R']))
        native={k:state(spec[p],spec[c]) for k,p,c in [('R','holo','holo_chain'),('T','apo','apo_chain')]}
        env={k:obstructions(s) for k,s in native.items()};cache={};comparisons=[]
        # Match generator target order exactly after independently checking its atom set.
        original=[]
        for chain in native['R']['st'][0]:
            for res in chain:
                if res.name not in spec['ligand'].split(','):continue
                aa=[a for a in res if a.element.name not in ('H','D')]
                if aa and min(cKDTree(np.array([v for v,_ in native['R']['inv']['atoms']])).query([list(a.pos) for a in aa])[0])<=4:original.extend([list(a.pos) for a in aa])
        targets=np.array(original);assert len(targets)==len(xyz)
        assert sorted(map(tuple,original))==sorted(map(tuple,xyz))
        for m in case['measurements']:
            if m['spacing']!=.5 or m['probe']!=1.4:continue
            fit=row['fits'][m['alignment']];rot=np.array(fit['rotation']);tr=np.array(fit['translation'])
            for side,envkey in [('R','R_env'),('T','T_env')]:
                coords,radii=env[side][m[envkey]]
                if side=='T':coords=coords@rot+tr
                key=(coords.tobytes(),radii.tobytes())
                if key not in cache:cache[key]=independent_grid(coords,radii,targets);grid_calls+=1
                got=cache[key];expected=m[side]
                assert got['connected_A3']==expected['connected_A3'] and got['endpoints']==expected['endpoints'],(spec,m['alignment'],m[envkey],got,expected)
                comparisons.append(dict(alignment=m['alignment'],state=side,environment=m[envkey],**got,matched=True))
        record=dict(pair_id=spec['holo']+'_'+spec['apo'],source=case['source'],spec=spec,pfam_group=family,
            chemical_sequence_identical=True,sequence_length=len(seqs['R']),independent_aperture_A=aperture,
            complete_ligands=ccd_checks,independent_grid_comparisons=comparisons,classification=row['classification'],
            all_original_checks_pass=all(row['checks'].values()),all_neighbor_thresholds_pass=all(row['thresholds'].values()),
            geometry_source_sha256={k:v['sha256'] for k,v in row['provenance'].items()},
            direct_CATH={k:list(meta[k]['CATH']) for k in meta},human_signatures=0)
        records.append(record);write_jsonl(OUT/'cases.jsonl',records)
        print('INDEPENDENT_AUDIT',record['pair_id'],family,'passed',flush=True)
    groups=sorted(sequence_by_group);assert len(groups)==2
    aligner=PairwiseAligner();aligner.mode='global';aligner.match_score=1;aligner.mismatch_score=0;aligner.open_gap_score=-10;aligner.extend_gap_score=-.5
    a,b=[sequence_by_group[g] for g in groups];aln=aligner.align(a,b)[0]
    matches=sum(sum(x==y for x,y in zip(a[i:j],b[k:l])) for (i,j),(k,l) in zip(*aln.aligned))
    identity=matches/max(len(a),len(b));assert identity<.3
    summary=dict(passed=True,strict_relative_pairs=len(records),conservative_Pfam_groups=groups,
        family_count=len(groups),unique_structures=len({s['spec'][k] for s in records for k in ('holo','apo')}),
        shared_structure='Two TAF1 pairs share 7K1P; they constitute one group.',independent_grid_calls=grid_calls,
        cross_group_sequence_global_matches=matches,cross_group_identity_over_longer_sequence=identity,
        identity_method='Biopython PairwiseAligner global, match 1, mismatch 0, gap-open -10, gap-extend -.5; external Pfam domain mapping also used.',
        limitation='TAF1 entries lack direct CATH mapping in the retrieved API. Grouping uses distinct Pfam domains plus complete-sequence comparison; no assertion of absolute absence of evolutionary relationships. Two families are a small diagnostic, not a broad cross-family generalization estimate.',
        label_scope='Strict relative geometric opening under the frozen protocol; not universal absolute open/closed states.',
        code_sha256=sha256(__file__))
    dump(OUT/'summary.json',summary);print(summary,flush=True)


if __name__=='__main__':main()
