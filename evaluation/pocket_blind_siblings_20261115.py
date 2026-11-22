"""Additional exact-sequence deposits for already isolated pocket families."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json
from pathlib import Path

import gemmi
import requests
import numpy as np

from conformation_grounding.io import ROOT,load,dump,sha256,write_jsonl
from evaluation import pocket_family_blind_20261115 as family
from evaluation import md_reaudit_pockets_20261114 as original

EXP=ROOT/'experiments/pocket_blind_siblings_20261115'
OUT=ROOT/'review/pocket_blind_siblings_20261115'
RES=ROOT/'resources/pocket_blind_siblings_20261115'


def prepare():
    candidates=load(family.EXP/'qualified_candidates.json')
    protocol=dict(date='2026-11-15',source_family_candidates_sha256=sha256(family.EXP/'qualified_candidates.json'),
        original_exclusion_registry_sha256=sha256(family.EXP/'exclusion_registry.json'),
        discovery='All unique reference PDB/chain/ligand specifications from the135 isolated candidates. Apply the unchanged preflight to reference vs itself solely to certify complete local reference atoms and a unique full ligand. Self-pairs are never natural conformational cases or model questions. First SHA eligible reference per exact sequence.',
        targets='RCSB sequence search identity1.0; first32 distinct nonreference PDB IDs by SHA256 per reference. Exact full chemical identity is rechecked on original mmCIFs. Freeze source snapshot before pair geometry. No source-state opening labels and no outcome-dependent stopping.',
        sampling='New apo field is a storage-schema name, not an apo claim. Both states may have ligands. Protein obstacles and other partners remain those in deposited biological assemblies, as in original protocol.',
        geometry='Unmodified CCD-aware preflight and strict aperture/volume/connectivity/MC/grid/assembly sensitivity criteria. Old insufficient pairs are not promoted.',
        blind_gate='A positive must pass new target and all long partner domain coverage/family-isolation audit before new question freezing. This source expansion itself is not a completed blind model test.',
        strict_geometry_sha256=sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py'),script_sha256=sha256(__file__))
    family.freeze(EXP/'protocol.json',protocol)
    unique={}
    for r in candidates:
        key=r['holo']+'|'+r['holo_chain']+'|'+r['ligand']
        unique.setdefault(key,r)
    records=[];good=defaultdict(list)
    limits=load(family.EXP/'protocol.json')['resource_limits']
    for key,r in sorted(unique.items()):
        spec=dict(r,apo=r['holo'],apo_chain=r['holo_chain'])
        row=dict(reference_key=key,sequence_sha256=original.digest(r['sequence']))
        try:
            check=original.preflight(spec,limits)
            row['reason']=check.get('reason');row['passed']=check.get('reason')=='aperture_below_frozen_margin'
            if row['passed']:good[row['sequence_sha256']].append(r)
        except Exception as exc:row.update(passed=False,reason=type(exc).__name__+':'+str(exc))
        records.append(row)
    selected=[min(rr,key=lambda r:original.digest(r['holo']+'|'+r['holo_chain']+'|'+r['ligand'])) for k,rr in sorted(good.items())]
    family.freeze(EXP/'references.json',selected);write_jsonl(OUT/'reference_suitability.jsonl',records)
    dump(OUT/'reference_summary.json',dict(reference_specs=len(records),qualified_reference_specs=sum(r['passed'] for r in records),selected_sequences=len(selected),
        conservative_families=len({r['conservative_family'] for r in selected}),reasons=dict(Counter(r['reason'] for r in records)),self_pairs_are_quality_checks_only=True))
    print('REFERENCE_CHECK',len(records),'SUITABLE',sum(r['passed'] for r in records),'SEQUENCES',len(selected),flush=True)


def search_one(ref):
    seq=ref['sequence'];key=original.digest(seq);path=RES/'search'/(key+'.json')
    payload=dict(query=dict(type='terminal',service='sequence',parameters=dict(evalue_cutoff=.1,identity_cutoff=1.,sequence_type='protein',value=seq)),return_type='polymer_entity',request_options=dict(return_all_hits=True))
    if not path.exists():
        r=requests.get('https://search.rcsb.org/rcsbsearch/v2/query',params={'json':json.dumps(payload)},timeout=60)
        if r.status_code==204:body=dict(result_set=[])
        else:r.raise_for_status();body=r.json()
        dump(path,body);dump(path.with_suffix('.source.json'),dict(url='https://search.rcsb.org/rcsbsearch/v2/query',query=payload,sha256=sha256(path)))
    entries={r['identifier'].split('_')[0] for r in load(path).get('result_set',[])}-{ref['holo']}
    chosen=sorted(entries,key=original.digest)[:32]
    return dict(reference=ref,all_entry_count=len(entries),selected_pdb_ids=chosen,search_sha256=sha256(path))


def discover():
    refs=load(EXP/'references.json')
    with ThreadPoolExecutor(max_workers=4) as pool:snapshot=list(pool.map(search_one,refs))
    family.freeze(EXP/'source_snapshot.json',snapshot)
    specs=[]
    for record in snapshot:
        for pdb in record['selected_pdb_ids']:
            r=record['reference'];specs.append(dict(r,apo=pdb,apo_chain=None,physical_sampling_sha256=original.digest(pdb+'|'+r['holo']+'|'+r['holo_chain']+'|'+r['ligand']),reference_sampling_id=r['physical_sampling_sha256']))
    family.freeze(EXP/'candidate_deposits.json',specs)
    print('SOURCE_FROZEN',len(specs),'references',len(refs),flush=True)


def compute(spec):
    key=spec['physical_sampling_sha256'];out=OUT/'individual'/(key+'.json')
    if out.exists():return load(out)
    row=dict(candidate=spec,classification='evidence_insufficient');measure=[]
    try:
        path=original.RAW/(spec['apo']+'.cif');original.fetch('https://files.rcsb.org/download/'+spec['apo']+'.cif',path)
        st=gemmi.read_structure(str(path));reference=original.RAW/(spec['holo']+'.cif')
        from evaluation.crossfamily_pockets_20261110 import state
        rstate=state(spec['holo'],spec['holo_chain']);chemical=rstate['seq']
        labels={label for e in st.entities if list(e.full_sequence)==chemical for label in e.subchains}
        chains=sorted({c.name for c in st[0] for rr in c if rr.subchain in labels})
        if not chains:raise ValueError('no_exact_full_chemical_sequence_chain')
        spec=dict(spec,apo_chain=chains[0]);row['candidate']=spec
        pf=original.preflight(spec,load(family.EXP/'protocol.json')['resource_limits']);row['preflight']=pf
        if not pf['eligible']:row['reason']=pf['reason']
        else:
            rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(1)<=36][:32768]
            result,measure=original.examine(spec,mc);row.update(result);row['source']='RCSB exact-sequence deposit expansion in prospectively isolated families'
    except Exception as exc:row['reason']=type(exc).__name__+':'+str(exc)
    result=dict(row=row,measurements=measure);dump(out,result);return result


def screen(workers):
    specs=load(EXP/'candidate_deposits.json');rows=[];ms=[]
    assert sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py')==load(EXP/'protocol.json')['strict_geometry_sha256']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(compute,specs),1):
            rows.append(result['row']);ms.extend(dict(m,candidate_id=result['row']['candidate']['physical_sampling_sha256']) for m in result['measurements'])
            if i%10==0 or result['row']['classification']!='evidence_insufficient':print('SIBLING_SCREEN',i,'/',len(specs),'POSITIVES',sum(r['classification']!='evidence_insufficient' for r in rows),flush=True)
    write_jsonl(OUT/'cases.jsonl',rows);write_jsonl(OUT/'sensitivity.jsonl',ms)
    summary=dict(complete=len(rows)==len(specs),candidate_deposits=len(rows),strict_positive_specs=sum(r['classification']!='evidence_insufficient' for r in rows),
        sensitivity_measurements=len(ms),reasons=dict(Counter(r.get('reason','measured') for r in rows)),model_generations=0,
        new_target_family_audit_required_before_blind_QA=True,strict_geometry_thresholds_unchanged=True)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','discover','screen']);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='discover':discover()
    else:screen(a.workers)
