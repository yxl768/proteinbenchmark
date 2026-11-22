"""Explicit fixed ligand instances, retaining the original strict geometry equations."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import inspect
import json
import ast

import gemmi
import numpy as np
from scipy.spatial import cKDTree
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding.publication_contact import deposited_chemistry
from evaluation import crossfamily_pockets_20261110 as original
from evaluation import cryptobench_alternates_20261113 as pre
from evaluation.md_reaudit_pockets_20261114 import digest
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_fixed_site_20261119'
EXP,OUT=[ROOT/d/NAME for d in ['experiments','review']]
PARENTS=['strict_broad_taxa_20261119','strict_broad_remaining_20261119','strict_independent_siblings_20261119']


def site_match(chain,residue,site):
    return (chain.name,residue.subchain,residue.seqid.num,residue.seqid.icode,residue.name)==(
        site['auth_chain'],site['label_asym_id'],site['auth_seq_id'],site['insertion_code'],site['CCD'])


@lru_cache(None)
def variants():
    old1=inspect.getsource(pre.preflight);old2=inspect.getsource(original.examine)
    needle1="if residue.name not in codes or str(residue.entity_type) != 'EntityType.NonPolymer': continue"
    replace1="if residue.name not in codes or str(residue.entity_type) != 'EntityType.NonPolymer' or not site_match(chain,residue,spec['ligand_instance']): continue"
    needle2="residues=[rr for cc in r['st'][0] for rr in cc if rr.name in codes and rr.entity_type==gemmi.EntityType.NonPolymer]"
    replace2="residues=[rr for cc in r['st'][0] for rr in cc if rr.name in codes and rr.entity_type==gemmi.EntityType.NonPolymer and site_match(cc,rr,spec['ligand_instance'])]"
    assert old1.count(needle1)==old2.count(needle2)==1
    new1=old1.replace(needle1,replace1);new2=old2.replace(needle2,replace2)
    # Reverting the two explicit-instance predicates must recover exactly the original ASTs.
    assert ast.dump(ast.parse(new1.replace(replace1,needle1)))==ast.dump(ast.parse(old1))
    assert ast.dump(ast.parse(new2.replace(replace2,needle2)))==ast.dump(ast.parse(old2))
    ns1=dict(pre.__dict__,site_match=site_match);ns2=dict(original.__dict__,site_match=site_match)
    exec(compile(new1,'<fixed-instance preflight>','exec'),ns1)
    exec(compile(new2,'<fixed-instance examine>','exec'),ns2)
    return ns1['preflight'],ns2['examine'],dict(preflight=new1,examine=new2,
        original_preflight_sha256=digest(old1),original_examine_sha256=digest(old2),
        derived_preflight_sha256=digest(new1),derived_examine_sha256=digest(new2))


def nominate(spec):
    r=original.state(spec['holo'],spec['holo_chain'])
    codes=spec['ligand'].split(',')
    assert len(codes)==1,'Compound CCD sites need a separate prospective annotation'
    tree=cKDTree(np.array([x for x,_ in r['inv']['atoms']]))
    sites=[]
    for chain in r['st'][0]:
        for residue in chain:
            if residue.name!=codes[0] or residue.entity_type!=gemmi.EntityType.NonPolymer:continue
            aa=[a for a in residue if a.element.name not in ('H','D')]
            if len(aa)<=2:continue
            distance=float(min(tree.query([list(a.pos) for a in aa])[0]))
            if distance>4:continue
            sites.append(dict(auth_chain=chain.name,label_asym_id=residue.subchain,auth_seq_id=residue.seqid.num,
                insertion_code=residue.seqid.icode,CCD=residue.name,atom_names=[a.name for a in aa],
                nearest_target_heavy_atom_A=distance))
    return sites


def select():
    _,_,derived=variants()
    inputs={};parents=[]
    for name in PARENTS:
        path=ROOT/'review'/name/'geometry_cases.jsonl';inputs[path.relative_to(ROOT).as_posix()]=sha256(path)
        rows=read_jsonl(path)
        allowed={r['physical_sampling_sha256'] for r in load(ROOT/'experiments'/name/'ecod_qualified_candidates.json')}
        for r in rows:
            assert r['candidate']['physical_sampling_sha256'] in allowed
            parents.append(r['candidate'])
    assert len(parents)==len({r['physical_sampling_sha256'] for r in parents})==53
    freeze(EXP/'derived_function_sources.json',derived)
    freeze(EXP/'protocol.json',dict(
        original_MD_sha256=sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'),
        source_cases_sha256=inputs,source_parents=53,script_sha256=sha256(__file__),
        derived_function_sha256=sha256(EXP/'derived_function_sources.json'),
        purpose='Separate fixed-site discovery experiment consistent with the MD fixed-target-site task. The previous global-unique-ligand cohort and every old result remain unchanged. Existing source families passed CATH/Pfam, full/local sequence homology, partner coverage and official ECOD isolation; no model QA has been performed on these families.',
        selection='Enumerate every reference nonpolymer instance of the single nominated CCD within4A of the original target protein, using complete raw deposited heavy atoms. Freeze author chain, label_asym_id, author residue/insertion and atom names before any site-specific aperture, volume or model output. Evaluate all instances when1..8 exist; zero or >8 gives a nomination exclusion. No selection by geometric success, model output, ligand occupancy or a preferred cavity rank.',
        geometry='Only the ligand-instance identity predicate is added to the existing preflight and examine functions. Keep CCD atom completeness/full occupancy, whole chemical sequence, local heavy-atom quality, all target assemblies, fixed lining patches/6A ROI, two fits, both grids, all three probes, independent endpoints/MonteCarlo, aperture>0.5A and50A3/20percent volume thresholds plus40/15and60/25 sensitivity unchanged. Original source files are not edited.',
        chemical_review='After geometric calculation, inspect deposited covalent modifications/adducts and disulfide topology in both complete target chains. Geometry-positive chemical exclusions remain explicit and cannot create questions.',
        counting='A site instance is not a new protein or family. Keep parent physical_sampling_sha256; site_sampling_sha256 is a separate refinement. Do not add these child instances to the old distinct53parent count or pool old/new model scores.',
        exposure='Verify no selected parent PDB overlaps the expanded100pair development resource. Inherit the stronger all-prior-benchmark family exclusion, including historical development and heldout candidates.',
        validation='For single associated instances compare old/new preflight results exactly. A previously geometric-positive but chemically excluded207L/1LZ4 is a code-equivalence control, never an eligible model test.',
        resource_limits=load(ROOT/'experiments/strict_broad_taxa_20261119/protocol.json')['resource_limits'],
        stage='Prospective site refinement after the previous zero-positive screens; not an untouched source-discovery claim.',max_instances_per_parent=8,model_generations=0))
    excluded_PDB={((ROOT/f['path']).stem).upper() for r in read_jsonl(ROOT/'datasets/development100_20261119/members.jsonl') for f in r['raw'].values()}
    candidates=[];audit=[];rawfiles={}
    for r in sorted(parents,key=lambda c:c['physical_sampling_sha256']):
        for key in ['apo','holo']:
            p=original.RAW/(r[key]+'.cif');rawfiles[p.relative_to(ROOT).as_posix()]=sha256(p)
        row=dict(parent_id=r['physical_sampling_sha256'],apo=r['apo'],holo=r['holo'],status='eligible')
        if {r['apo'],r['holo']}&excluded_PDB:row['status']='expanded_development_PDB_overlap';audit.append(row);continue
        sites=nominate(r);row['associated_instances']=len(sites)
        if not sites:row['status']='no_associated_instance'
        elif len(sites)>8:row['status']='instance_multiplicity_resource_limit'
        else:
            for site in sites:
                identity={k:site[k] for k in ['auth_chain','label_asym_id','auth_seq_id','insertion_code','CCD']}
                sid=digest(r['physical_sampling_sha256']+'|'+json.dumps(identity,sort_keys=True))
                candidates.append(dict(r,site_sampling_sha256=sid,ligand_instance=site,
                    parent_physical_sampling_sha256=r['physical_sampling_sha256'],parent_associated_instances=len(sites)))
        audit.append(row)
    candidates.sort(key=lambda r:r['site_sampling_sha256'])
    freeze(EXP/'source_parents.json',parents);freeze(EXP/'candidates.json',candidates);freeze(EXP/'raw_inputs.lock.json',dict(files=rawfiles))
    write_jsonl(OUT/'nomination_audit.jsonl',audit)
    result=dict(parent_specs=53,site_specs=len(candidates),retained_parents=sum(r['status']=='eligible' for r in audit),
        associated_instance_counts=dict(Counter(r.get('associated_instances') for r in audit)),
        nomination_reasons=dict(Counter(r['status'] for r in audit)),families_claimed_added=0,model_outputs=0)
    dump(OUT/'selection.json',result);print(json.dumps(result),flush=True)


def attempt(func,spec,limits):
    try:return dict(result=func(spec,limits))
    except (ValueError,KeyError) as e:return dict(error_type=type(e).__name__,reason=str(e))


def equivalence():
    pf,_,_=variants();limits=load(EXP/'protocol.json')['resource_limits'];records=[]
    for r in load(EXP/'candidates.json'):
        if r['parent_associated_instances']!=1:continue
        a=attempt(pre.preflight,r,limits);b=attempt(pf,r,limits);assert a==b,r['site_sampling_sha256']
        records.append(dict(site_id=r['site_sampling_sha256'],matched=True,old_result=a))
    assert records
    write_jsonl(OUT/'single_instance_equivalence.jsonl',records)
    dump(OUT/'equivalence_summary.json',dict(passed=True,single_instance_preflights=len(records),exact_same_result=True,
        original_sources_unchanged=True,derived_function_sha256=sha256(EXP/'derived_function_sources.json')))
    print('PREFLIGHT_EQUIVALENCE_PASSED',len(records),flush=True)


def compute(spec):
    path=OUT/'individual_geometry'/(spec['site_sampling_sha256']+'.json')
    if path.exists():return load(path)
    pf,ex,_=variants();limits=load(EXP/'protocol.json')['resource_limits']
    row=dict(candidate=spec,classification='evidence_insufficient');measures=[]
    try:
        value=pf(spec,limits);row['preflight']=value
        if not value['eligible']:row['reason']=value['reason']
        else:
            rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(1)<=36][:32768]
            assert len(mc)==32768
            result,measures=ex(spec,mc);row.update(result)
            assert row['aperture']==value['aperture'] and row['aperture_patches']==value['aperture_patches']
    except (ValueError,KeyError) as e:row['reason']=type(e).__name__+':'+str(e)
    out=dict(row=row,measurements=measures);dump(path,out);return out


def measure():
    assert load(OUT/'equivalence_summary.json')['passed']
    for p,h in load(EXP/'raw_inputs.lock.json')['files'].items():assert sha256(ROOT/p)==h
    assert sha256(__file__)==load(EXP/'protocol.json')['script_sha256']
    specs=load(EXP/'candidates.json');rows=[];measurements=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,result in enumerate(pool.map(compute,specs),1):
            row=result['row'];rows.append(row)
            measurements.extend(dict(m,site_id=row['candidate']['site_sampling_sha256']) for m in result['measurements'])
            if i%10==0 or row['classification']!='evidence_insufficient':print('FIXED_SITES',i,'/',len(specs),row['classification'],row.get('reason'),flush=True)
    write_jsonl(OUT/'geometry_cases.jsonl',rows);write_jsonl(OUT/'measurements.jsonl',measurements)
    positive=[r for r in rows if r['classification']!='evidence_insufficient'];decisions=[]
    for row in positive:
        s=row['candidate'];chem={}
        for name,p,ch in [('R',s['holo'],s['holo_chain']),('T',s['apo'],s['apo_chain'])]:
            state=original.state(p,ch)
            chem[name]=deposited_chemistry(MMCIF2Dict(str(state['file'])),ch,state['label'])
        reasons=[name+':'+why for name,r in chem.items() for why in r['quarantine_reasons']]
        if chem['R']['disulfide_topology']!=chem['T']['disulfide_topology']:reasons.append('disulfide_topology_mismatch')
        decisions.append(dict(site_id=s['site_sampling_sha256'],geometric_classification=row['classification'],admitted=not reasons,chemical_reasons=reasons,chemistry=chem))
    write_jsonl(OUT/'chemical_admission.jsonl',decisions)
    result=dict(complete=True,site_specs=len(rows),parent_specs=len({r['candidate']['parent_physical_sampling_sha256'] for r in rows}),
        geometric_positive_sites=len(positive),final_admitted_sites=sum(r['admitted'] for r in decisions),
        full_grid_sites=sum(bool(r.get('checks')) for r in rows),sensitivity_measurements=len(measurements),
        reasons=dict(Counter(r.get('reason','measured') for r in rows)),chemical_review=decisions,
        new_model_outputs=0,geometry_thresholds_unchanged=True,old_unique_instance_results_unchanged=True)
    dump(OUT/'summary.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['select','equivalence','measure']);a=p.parse_args()
    {'select':select,'equivalence':equivalence,'measure':measure}[a.step]()
