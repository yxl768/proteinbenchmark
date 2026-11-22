"""Verify atomic witnesses for the exclusion of registered pocket candidates in the original CIFs."""
from collections import Counter,defaultdict
from functools import lru_cache
from math import dist

import numpy as np
from scipy.spatial import cKDTree
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from conformation_grounding.week2_pocket import SIDE
from evaluation.crossfamily_pockets_20261110 import RAW
from evaluation.pocket_atom_audit_20261113 import atoms

COHORTS=('strict_animal_proteomes_20261121','strict_apobind_remainder_20261121',
         'strict_apobind_siblings_20261121','strict_alternate_references_20261121')
OUT=ROOT/'review/remaining_units_20261120'


@lru_cache(maxsize=64)
def atom_table(pdb):
    return atoms(RAW/(pdb+'.cif'))


def single(atom):
    return atom['label_alt_id'] in ('.','?') and float(atom['occupancy'])==1.


@lru_cache(maxsize=128)
def protein(pdb,ch):
    by_pos=defaultdict(list)
    for a in atom_table(pdb):
        if a['auth_asym_id']==ch and a['label_seq_id'].isdigit():
            by_pos[int(a['label_seq_id'])].append(a)
    ca={};defects={}
    for pos,aa in by_pos.items():
        names=[a['label_atom_id'] for a in aa];monomers={a['label_comp_id'] for a in aa}
        issues=set()
        if len(monomers)!=1 or not monomers<=SIDE.keys():
            issues.add('UNSUPPORTED_RESIDUE')
        else:
            want=set(('N CA C O '+SIDE[next(iter(monomers))]).split())
            issues.update(want-set(names))
            issues.update(set(names)-want-{'OXT'})
            if len(set(names))!=len(names) or not all(single(a) for a in aa):
                issues.add('ALTERNATE_OR_NONUNIT_OCCUPANCY')
            unique=[a for a in aa if a['label_atom_id']=='CA' and single(a)]
            if len(unique)==1:ca[pos]=np.asarray(unique[0]['xyz'])
        if issues:defects[pos]=issues
    return by_pos,ca,defects


def align(ref,target,positions):
    r,t=(np.array([ca[i] for i in positions]) for ca in (ref,target))
    rc,tc=r.mean(0),t.mean(0)
    u,_,v=np.linalg.svd((t-tc).T@(r-rc))
    d=np.diag([1.,1.,np.linalg.det(u@v)])
    rotation=u@d@v
    return rotation,rc-tc@rotation


def local_witness(pre,states,center,site):
    ref,tar=[s[1] for s in states]
    first,_=max(((i,j) for i in site for j in site if i<j),key=lambda ij:(dist(ref[ij[0]],ref[ij[1]]),-ij[0],-ij[1]))
    shared=sorted(ref.keys()&tar.keys())
    fits={'global':shared,'local_anchor':[i for i in shared if dist(ref[i],ref[first])<=8]}
    for label,defects_by_state in pre['local_defects'].items():
        rot,tr=align(ref,tar,fits[label])
        for ix,side in enumerate(('R','T')):
            positions,ca,issues=states[ix]
            for raw,expected in defects_by_state[side].items():
                pos=int(raw);observed=issues.get(pos,set()) if pos in positions else {'ALL_ATOMS_UNRESOLVED'}
                matching=sorted(observed&set(expected))
                if not matching:continue
                flanks=[pos] if pos in ca else [v for v in (max((i for i in ca if i<pos),default=0),min((i for i in ca if i>pos),default=0)) if v]
                if not flanks:continue
                distances=[dist(ca[i] if ix==0 else ca[i]@rot+tr,center) for i in flanks]
                if all(d<=16+3.85*abs(i-pos)+1e-8 for i,d in zip(flanks,distances)):
                    return dict(state=side,fit=label,position=pos,defect=matching[0],
                                observed_flanks=flanks,distances_to_site_A=distances)
    raise AssertionError('No deposited local defect corroborates the recorded exclusion')


def check(row):
    c=row['candidate'];instance=c['ligand_instance']
    lig=[a for a in atom_table(c['holo']) if (a['label_asym_id'],a['label_comp_id'],a['auth_asym_id'],a['auth_seq_id'])==
         (instance['label_asym_id'],instance['CCD'],instance['auth_chain'],str(instance['auth_seq_id']))]
    assert lig
    reason=row.get('reason','')
    if reason.endswith(':ambiguous_ligand_atoms'):
        a=next(a for a in lig if not single(a))
        return dict(atom=a['label_atom_id'],occupancy=a['occupancy'],alt_location=a['label_alt_id'])
    if reason.endswith(':ligand_heavy_atoms_incomplete_or_duplicated'):
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict
        from evaluation.cryptobench_alternates_20261113 import CCD
        d=MMCIF2Dict(str(CCD/(c['ligand']+'.cif')))
        expected={a for a,e in zip(d['_chem_comp_atom.atom_id'],d['_chem_comp_atom.type_symbol']) if e not in ('H','D')}
        actual=[a['label_atom_id'] for a in lig]
        assert set(actual)!=expected or len(actual)!=len(expected)
        return dict(missing=sorted(expected-set(actual)),extra=sorted(set(actual)-expected),duplicates=sorted(k for k,v in Counter(actual).items() if v>1))
    states=[protein(c['holo'],c['holo_chain']),protein(c['apo'],c['apo_chain'])]
    target=np.array([a['xyz'] for a in lig]);center=target.mean(0);tree=cKDTree(target)
    rp,rc,_=states[0];tc=states[1][1]
    site=sorted(i for i,aa in rp.items() if i in rc and min(tree.query([a['xyz'] for a in aa])[0])<=5)
    if reason.endswith(':unresolved_aperture_CA'):
        absent=[i for i in site if i not in tc];assert absent
        return dict(missing_comparison_CA=absent)
    if reason in ('local_atoms_incomplete_or_ambiguous','aperture_below_frozen_margin'):
        pre=row['preflight'];assert dist(center,pre['center'])<1e-8
        assert set(site)==set().union(*map(set,pre['aperture_patches']))
        values=[dist(*(np.mean([ca[i] for i in g],axis=0) for g in pre['aperture_patches'])) for ca in (rc,tc)]
        assert all(abs(v-pre['aperture'][k])<1e-8 for v,k in zip(values,('R','T')))
        if reason=='local_atoms_incomplete_or_ambiguous':return local_witness(pre,states,center,site)
        assert abs(values[1]-values[0])<=.5+1e-8
        return dict(reference_A=values[0],comparison_A=values[1],absolute_difference_A=abs(values[1]-values[0]))
    if reason.endswith(':insufficient_lining_residues'):
        assert len(site)<4
        return dict(lining_residues=len(site))
    return None


def run():
    verified=[];summaries={};inputs={}
    for cohort in COHORTS:
        folder=ROOT/'review'/cohort;source=folder/'geometry_cases.jsonl'
        if not (folder/'summary.json').is_file():continue
        raw=ROOT/'experiments'/cohort/'raw_inputs.lock.json'
        inputs[cohort]=dict(geometry_sha256=sha256(source),raw_file_manifest_sha256=sha256(raw))
        for p,digest in load(raw)['files'].items():assert sha256(ROOT/p)==digest
        rows=read_jsonl(source);reasons=Counter();unverified=Counter();grid=0
        for r in rows:
            if r.get('checks'):grid+=1;continue
            witness=check(r);reason=r.get('reason','unknown')
            if witness is None:unverified[reason]+=1;continue
            reasons[reason]+=1
            verified.append(dict(cohort=cohort,site=r['candidate']['site_sampling_sha256'],reason=reason,witness=witness))
        summaries[cohort]=dict(sites=len(rows),complete_grids=grid,confirmed_exclusions=sum(reasons.values()),
                               by_exclusion=dict(reasons),unverified=dict(unverified))
    path=OUT/'new_pocket_exclusion_witnesses.jsonl';write_jsonl(path,verified)
    summary=dict(cohorts=summaries,confirmed_exclusions=len(verified),sites=sum(v['sites'] for v in summaries.values()),
                 input_hashes=inputs,witness_file_sha256=sha256(path),implementation_sha256=sha256(__file__))
    dump(OUT/'new_pocket_exclusion_summary.json',summary)
    print('INDEPENDENT_EXCLUSIONS',summary['confirmed_exclusions'],'/',summary['sites'],summaries)


if __name__=='__main__':run()
