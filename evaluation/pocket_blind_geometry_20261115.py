"""Complete domain coverage audit, then unchanged strict pocket geometry."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json
from pathlib import Path
import re

import numpy as np

from conformation_grounding.io import ROOT,load,dump,sha256,read_jsonl,write_jsonl
from evaluation import pocket_family_blind_20261115 as family
from evaluation import md_reaudit_pockets_20261114 as original

EXP=family.EXP;OUT=family.OUT


def qualify():
    registry=load(EXP/'exclusion_registry.json');specs=load(EXP/'family_isolated_candidates.json')
    ids={r[p] for r in specs for p in ('apo','holo')};entries={}
    for path in (original.RES/'metadata').glob('*.json'):
        if path.name.endswith('.source.json'):continue
        entries.update({e['rcsb_id']:e for e in load(path)['data']['entries'] if e and e['rcsb_id'] in ids})
    protocol=dict(date='2026-11-15',source_candidates_sha256=sha256(EXP/'family_isolated_candidates.json'),
        purpose='Resolve incomplete and unclassified domain annotations before admitting strict family-blind geometry candidates.',
        domain_quality='Queried chain must have classified CATH class1..4 coverage >=80percent of full sequence in both states. Any other protein entity >=80residues in the deposited entry must also have >=80percent coverage on its first author chain. This conservative entry-wide guard can exclude partners outside the queried biological assembly.',
        isolation='Exclude any long partner with CATH or Pfam overlapping prior benchmark registry; do not use missing annotations as evidence of a new family. Short peptide partners are preserved as geometry obstacles but do not define a separate folded family.',
        no_new_geometry_thresholds=True,model_generations=0,script_sha256=sha256(__file__))
    family.freeze(EXP/'domain_completeness_protocol.json',protocol)
    records=[];selected=[]
    for spec in specs:
        row=dict(candidate_id=spec['physical_sampling_sha256'],passed=True,checks=[])
        for pdb,queried in [(spec['apo'],spec['apo_chain']),(spec['holo'],spec['holo_chain'])]:
            metadata=family.mappings(pdb)
            for entity in entries[pdb].get('polymer_entities') or []:
                poly=entity.get('entity_poly') or {}
                if poly.get('rcsb_entity_polymer_type')!='Protein':continue
                length=len(''.join(poly.get('pdbx_seq_one_letter_code_can','').split()))
                chains=entity['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']
                if length<80 and queried not in chains:continue
                chain=queried if queried in chains else sorted(chains)[0]
                positions=set();cath=set();pfam=set()
                for key,value in metadata.get('CATH',{}).items():
                    for m in value['mappings']:
                        if m.get('chain_id')!=chain:continue
                        cath.add(key)
                        if key.split('.')[0] in ('1','2','3','4'):
                            positions.update(range(max(1,m['start']['residue_number']),min(length,m['end']['residue_number'])+1))
                for key,value in metadata.get('Pfam',{}).items():
                    if any(m.get('chain_id')==chain for m in value['mappings']):pfam.add(key)
                coverage=len(positions)/max(1,length)
                reason='pass'
                if coverage<.8:reason='incomplete_or_unclassified_domain_coverage'
                elif cath&set(registry['CATH']):reason='partner_or_target_CATH_overlap'
                elif pfam&set(registry['Pfam']):reason='partner_or_target_Pfam_overlap'
                row['checks'].append(dict(pdb=pdb,chain=chain,length=length,classified_CATH=sorted(cath),coverage=coverage,reason=reason))
                if reason!='pass':row['passed']=False
        records.append(row)
        if row['passed']:selected.append(spec)
    write_jsonl(OUT/'domain_completeness_audit.jsonl',records)
    family.freeze(EXP/'qualified_candidates.json',selected)
    summary=dict(metadata_isolated_candidates=len(specs),fully_qualified_candidates=len(selected),conservative_domain_sets=len({r['conservative_family'] for r in selected}),
        rejected=len(specs)-len(selected),reasons=dict(Counter(c['reason'] for r in records for c in r['checks'] if c['reason']!='pass')),
        entry_wide_partner_guard=True,geometry_not_yet_scored=True)
    dump(OUT/'qualification_summary.json',summary);print(json.dumps(summary),flush=True)


def compute(spec):
    key=spec['physical_sampling_sha256'];path=OUT/'individual_geometry'/(key+'.json')
    if path.exists():return load(path)
    row=dict(candidate=spec,classification='evidence_insufficient');measure=[]
    try:
        for pdb in (spec['apo'],spec['holo']):
            assert re.fullmatch('[A-Z0-9]{4}',pdb)
            original.fetch('https://files.rcsb.org/download/'+pdb+'.cif',original.RAW/(pdb+'.cif'))
        pf=original.preflight(spec,load(EXP/'protocol.json')['resource_limits']);row['preflight']=pf
        if not pf['eligible']:row['reason']=pf['reason']
        else:
            rng=np.random.default_rng(20261110);samples=rng.uniform(-6,6,(70000,3));mc=samples[(samples*samples).sum(1)<=36][:32768]
            result,measure=original.examine(spec,mc);row.update(result);row['source']='Frozen family-isolated APObind remainder; original RCSB deposited atoms'
    except Exception as exc:row['reason']=type(exc).__name__+':'+str(exc)
    result=dict(row=row,measurements=measure);dump(path,result);return result


def screen(workers):
    protocol=load(EXP/'protocol.json')
    assert sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py')==protocol['strict_screen_sha256']
    selected=load(EXP/'qualified_candidates.json');records=[];measurements=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,result in enumerate(pool.map(compute,selected),1):
            row=result['row'];records.append(row)
            measurements.extend(dict(m,candidate_id=row['candidate']['physical_sampling_sha256']) for m in result['measurements'])
            if i%10==0 or row['classification']!='evidence_insufficient':print('STRICT_BLIND_SCREEN',i,'/',len(selected),'positive',sum(r['classification']!='evidence_insufficient' for r in records),flush=True)
    write_jsonl(OUT/'geometry_cases.jsonl',records);write_jsonl(OUT/'geometry_sensitivity.jsonl',measurements)
    positives=[r for r in records if r['classification']!='evidence_insufficient']
    summary=dict(complete=len(records)==len(selected),qualified_candidates=len(selected),strict_positive_specs=len(positives),
        strict_positive_families=sorted({r['candidate']['conservative_family'] for r in positives}),sensitivity_measurements=len(measurements),
        reasons=dict(Counter(r.get('reason','measured') for r in records)),model_generations=0,
        candidates_sha256=sha256(EXP/'qualified_candidates.json'),strict_thresholds_unchanged=True,
        label_scope='Strict relative opening under frozen geometry, not absolute universal open/closed states. A completed zero-positive screen is not a completed blind QA experiment.')
    dump(OUT/'geometry_summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['qualify','screen']);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    qualify() if a.mode=='qualify' else screen(a.workers)
