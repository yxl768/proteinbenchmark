"""New experimental source families without a source crypticity requirement."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import json
from pathlib import Path
import re
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding.publication_contact import deposited_chemistry
from evaluation import strict_broad_taxa_20261119 as run
from evaluation import strict_resolution_remaining_20261118 as screening
from evaluation import strict_fixed_site_20261119 as fixed
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_unselected_final_20261119'
EXP,OUT,RES=[ROOT/d/NAME for d in ['experiments','review','resources']]
MAX_ACCESSIONS=2048


def select():
    oldroot=ROOT/'experiments/strict_broad_taxa_20261119'
    registry=load(oldroot/'exclusion_registry.json')
    development=read_jsonl(ROOT/'datasets/development100_20261119/members.jsonl')
    registry['PDB']=sorted(set(registry['PDB'])|{(ROOT/f['path']).stem.upper() for r in development for f in r['raw'].values()})
    freeze(EXP/'exclusion_registry.json',registry)
    p=EXP/'excluded_sequences.fasta';p.parent.mkdir(parents=True,exist_ok=True)
    body=(oldroot/'excluded_sequences.fasta').read_bytes()
    if p.exists():assert p.read_bytes()==body
    else:p.write_bytes(body)
    files=[ROOT/'experiments'/n/f for n,f in [
        ('cryptobank_pocket_20261117','candidates.json'),('cryptobank_remainder_20261117','candidates.json'),
        ('cryptobank_high_resolution_20261117','source_sample.json'),('strict_resolution_remaining_20261118','source_sample.json'),
        ('strict_reference_extension_20261118','candidates.json'),('strict_test_family_extension_20261118','source_sample.json'),
        ('strict_broad_taxa_20261119','source_sample.json'),('strict_broad_remaining_20261119','source_sample.json'),
        ('strict_independent_siblings_20261119','source_sample.json'),('strict_unselected_states_20261119','source_sample.json'),('strict_unselected_remaining_20261119','source_sample.json')]]
    files=[p for p in files if p.exists()]
    seen_uid={r['uniprot_id'] for p in files for r in load(p) if r.get('uniprot_id')}
    seen={r['physical_sampling_sha256'] for p in files for r in load(p)}
    freeze(EXP/'selection_protocol.json',dict(
        source=load(source.source.RES/'data_receipt.json'),implementation_sha256=sha256(__file__),
        prior_sources_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        exclusion_registry_sha256=sha256(EXP/'exclusion_registry.json'),
        original_MD_sha256=sha256(ROOT/'同序列异构象_蛋白质3D空间理解Benchmark研究方案_20261006.md'),
        acquisition='New prospective families from the same complete experimental archive. Remove the earlier source crypticity=true requirement: retain either author crypticity value and record it without using it as a label. No taxonomy whitelist or archived-metadata intersection. Both positive source resolutions<=1.8A; complete matched accession; distinct PDBs. Exclude all previously sampled accessions/specifications and all expanded100development or benchmark PDBs.',
        selection='Minimum physical-spec SHA per unordered PDB pair, at most3pairs per accession; first2048accessions by SHA; deterministic depth round-robin, at most6144specs. No geometry or model answers used to select this cohort.',
        qualification='Unchanged whole construct, CATH/Pfam/MMseqs, classified-domain coverage, long partners and official ECOD isolation before geometry.',
        fixed_site='For each qualified physical spec enumerate and freeze all1..8associated instances of its nominated singleCCD, including author chain, label_asym, residue/insertion and deposited atom names, before site-specific geometry. More than8/zero/compoundCCD is explicit exclusion. Reuse the AST-audited explicit-instance predicates; no changed geometry equations or atom filling.',
        labels='Preserve all strict geometry checks and thresholds. Primary strict labels and stronger all-neighbor robustness are separate fields. Deposited chemical adducts and unmatched disulfides disqualify geometric positives. Source crypticity never creates a true label. No new blind question or family is claimed before actual qualification and generation.',
        max_accessions=2048,max_specs=6144,max_instances_per_parent=8,model_outputs=0))
    wanted={'rcsb_id','rcsb_id_apo','auth_asym_id','auth_asym_id_apo','ligandId','alphafold','crypticity','uniprot_id','uniprot_id_apo','resolution','resolution_apo'}
    total,col=source.external_columns(wanted)
    def cell(name,i):
        levels,codes=col[name];k=int(codes[i]);return levels[k] if k>=0 else ''
    mask=~np.ma.filled(col['alphafold'][1],True).astype(bool)
    for name in ['resolution','resolution_apo']:
        val=np.ma.filled(col[name][1],np.nan);mask&=(val>0)&(val<=1.8)
    pools=defaultdict(dict);excluded=set(registry['PDB'])
    for i in np.flatnonzero(mask):
        uid=cell('uniprot_id',i)
        if not uid or uid!=cell('uniprot_id_apo',i) or uid in seen_uid:continue
        a,h=[cell(n,i).upper() for n in ['rcsb_id_apo','rcsb_id']]
        ac,hc,lig=[cell(n,i) for n in ['auth_asym_id_apo','auth_asym_id','ligandId']]
        if a==h or a in excluded or h in excluded or not ac or not hc or not lig or lig in original.BUFFERS:continue
        if not re.fullmatch('[A-Za-z0-9]{1,3}',lig):continue
        if not all(re.fullmatch('[0-9][A-Z0-9]{3}',p) for p in [a,h]):continue
        key=original.digest('|'.join([a,h,ac,hc,lig]));pair=tuple(sorted([a,h]))
        if key in seen:continue
        old=pools[uid].get(pair)
        if old is None or key<old['physical_sampling_sha256']:
            pools[uid][pair]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,
                physical_sampling_sha256=key,source_row=int(i),source_crypticity=bool(np.ma.filled(col['crypticity'][1][i],False)),
                source_resolutions=[float(col[n][1][i]) for n in ['resolution','resolution_apo']])
    ordered=sorted(pools,key=original.digest)[:MAX_ACCESSIONS]
    ranked={u:sorted(pools[u].values(),key=lambda r:r['physical_sampling_sha256'])[:3] for u in ordered}
    selected=[ranked[u][d] for d in range(3) for u in ordered if len(ranked[u])>d]
    freeze(EXP/'source_sample.json',selected)
    result=dict(source_rows=total,previous_accessions_excluded=len(seen_uid),eligible_new_accessions=len(pools),
        selected_accessions=len(ordered),selected_specs=len(selected),
        source_crypticity=dict(Counter(str(r['source_crypticity']) for r in selected)))
    dump(OUT/'selection.json',result);print(json.dumps(result),flush=True)


def prepare():
    run.EXP,run.OUT,run.RES=EXP,OUT,RES
    run.prepare()


def compute(args):
    exp,out,spec=args
    fixed.EXP,fixed.OUT=Path(exp),Path(out)
    return fixed.compute(spec)


def measure():
    assert sha256(__file__)==load(EXP/'selection_protocol.json')['implementation_sha256']
    assert sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py')==load(EXP/'protocol.json')['strict_screen_sha256']
    specs=load(EXP/'ecod_qualified_candidates.json');limits=load(EXP/'protocol.json')['resource_limits']
    ids=sorted({r[k] for r in specs for k in ['apo','holo']})
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda pdb:original.fetch('https://files.rcsb.org/download/'+pdb+'.cif',original.RAW/(pdb+'.cif')),ids))
    for code in sorted({r['ligand'] for r in specs}):
        original.fetch('https://files.rcsb.org/ligands/download/'+code+'.cif',fixed.pre.CCD/(code+'.cif'))
    sites=[];audit=[]
    for r in specs:
        instances=fixed.nominate(r);entry=dict(parent_id=r['physical_sampling_sha256'],instances=len(instances),reason='retained')
        if not instances:entry['reason']='no_associated_instance'
        elif len(instances)>8:entry['reason']='instance_multiplicity_resource_limit'
        else:
            for instance in instances:
                identity={k:instance[k] for k in ['auth_chain','label_asym_id','auth_seq_id','insertion_code','CCD']}
                key=original.digest(r['physical_sampling_sha256']+'|'+json.dumps(identity,sort_keys=True))
                sites.append(dict(r,site_sampling_sha256=key,ligand_instance=instance,
                    parent_physical_sampling_sha256=r['physical_sampling_sha256'],parent_associated_instances=len(instances)))
        audit.append(entry)
    sites.sort(key=lambda r:r['site_sampling_sha256']);freeze(EXP/'fixed_site_candidates.json',sites)
    freeze(EXP/'raw_inputs.lock.json',dict(files={(original.RAW/(p+'.cif')).relative_to(ROOT).as_posix():sha256(original.RAW/(p+'.cif')) for p in ids}))
    write_jsonl(OUT/'nomination_audit.jsonl',audit)
    rows=[];measurements=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,result in enumerate(pool.map(compute,[(str(EXP),str(OUT),r) for r in sites]),1):
            row=result['row'];row['source']=row['candidate']['source'];rows.append(row)
            measurements.extend(dict(m,site_id=row['candidate']['site_sampling_sha256']) for m in result['measurements'])
            if i%10==0 or row['classification']!='evidence_insufficient':print('SITE_GEOMETRY',i,'/',len(sites),row['classification'],row.get('reason'),flush=True)
    write_jsonl(OUT/'geometry_cases.jsonl',rows);write_jsonl(OUT/'measurements.jsonl',measurements)
    admitted=[];decisions=[]
    for row in rows:
        if row['classification']=='evidence_insufficient':continue
        s=row['candidate'];chem={}
        for side,p,ch in [('R',s['holo'],s['holo_chain']),('T',s['apo'],s['apo_chain'])]:
            state=fixed.original.state(p,ch)
            chem[side]=deposited_chemistry(MMCIF2Dict(str(state['file'])),ch,state['label'])
        reasons=[side+':'+why for side,value in chem.items() for why in value['quarantine_reasons']]
        if chem['R']['disulfide_topology']!=chem['T']['disulfide_topology']:reasons.append('disulfide_topology_mismatch')
        robust=all(row['thresholds'].values())
        decisions.append(dict(site_id=s['site_sampling_sha256'],admitted=not reasons,all_neighbor_thresholds=robust,chemical_reasons=reasons,chemistry=chem))
        if not reasons:admitted.append(row)
    write_jsonl(OUT/'chemical_admission.jsonl',decisions);freeze(EXP/'admitted_cases.json',admitted)
    result=dict(complete=True,selected_specs=len(load(EXP/'source_sample.json')),qualified_parents=len(specs),
        fixed_sites=len(rows),distinct_PDB_pairs=len({tuple(sorted([r['apo'],r['holo']])) for r in specs}),
        complete_grid_sites=sum(bool(r.get('checks')) for r in rows),measurements=len(measurements),
        geometric_positives=len(decisions),admitted_strict_sites=len(admitted),
        admitted_robust_sites=sum(d['admitted'] and d['all_neighbor_thresholds'] for d in decisions),
        admitted_accessions=sorted({r['candidate']['uniprot_id'] for r in admitted}),
        reasons=dict(Counter(r.get('reason','measured') for r in rows)),nomination_reasons=dict(Counter(r['reason'] for r in audit)),
        new_model_outputs=0,strict_thresholds_unchanged=True)
    dump(OUT/'summary.json',result);print(json.dumps(result),flush=True)


def screen():
    screening.EXP,screening.OUT,screening.RES=EXP,OUT,RES
    screening.measure=measure
    screening.screen()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['select','prepare','screen','measure']);a=p.parse_args()
    {'select':select,'prepare':prepare,'screen':screen,'measure':measure}[a.step]()
