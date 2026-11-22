"""Source-local-motion enriched, family-first experimental discovery panel."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import numpy as np

from conformation_grounding import release_domain_reaudit as ecod
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import strict_family_search_20261120 as base
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation import fixed_roi_blind_20261119 as continuous
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_motion_search_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
PREV=ROOT/'experiments/strict_family_search_20261120'
TAXA=original.TAXA|{559292,1423,224308,224324,83333,511145,100226,2336,2190,186497,243274,224325}
SOURCES=('cryptobank_high_resolution_20261117','development_anchor_extension_20261119','strict_broad_remaining_20261119',
         'strict_broad_taxa_20261119','strict_independent_siblings_20261119','strict_resolution_recovery_20261118',
         'strict_resolution_remaining_20261118','strict_test_family_extension_20261118','strict_unselected_final_20261119',
         'strict_unselected_recovery_20261119','strict_unselected_remaining_20261119','strict_unselected_states_20261119')
CAP=96


def configure():base.EXP,base.OUT,base.RES=EXP,OUT,RES


def in_scope(entity):
    taxa={r.get('ncbi_taxonomy_id') for r in entity.get('rcsb_entity_source_organism') or []}-{None}
    title=entity['rcsb_polymer_entity']['pdbx_description'] or ''
    return bool(taxa&TAXA and not taxa-(TAXA|{562}) and not re.search(r'toxin|virulence|viral |virus|acetylcholinesterase',title,re.I))


def select():
    configure()
    registry=load(PREV/'exclusion_registry.json'); freeze(EXP/'exclusion_registry.json',registry)
    for key in ('excluded_sequences.fasta','excluded_ECOD_H.json'):
        p=EXP/key; raw=(PREV/key).read_bytes()
        if p.exists():assert p.read_bytes()==raw
        else:p.write_bytes(raw)
    prior=load(ROOT/'review/followup_20261120/strict_and_continuous_reconciliation.json')
    geometry_paths=[ROOT/n for n in prior['source_files_sha256'] if n.endswith('.jsonl')]
    geometry_paths.extend(ROOT/'review'/n/'geometry_cases.jsonl' for n in (PREV.name,'strict_promise_20261120'))
    metadata_paths=[ROOT/'experiments'/n/'original_entries.json' for n in SOURCES]
    freeze(EXP/'selection_protocol.json',dict(source=load(base.bank.source.RES/'data_receipt.json'),
        original_plan_sha256=load(PREV/'selection_protocol.json')['original_plan_sha256'],
        taxonomy_metadata={base.relative(p):sha256(p) for p in metadata_paths},model_organism_taxonomy_ids=sorted(TAXA),
        geometry_exclusion_inputs={base.relative(p):sha256(p) for p in geometry_paths},
        registry_sha256=sha256(EXP/'exclusion_registry.json'),sequences_sha256=sha256(EXP/'excluded_sequences.fasta'),
        ecod_sha256=sha256(EXP/'excluded_ECOD_H.json'),selection_code_sha256=sha256(__file__),
        shared_qualification_sha256=sha256(base.__file__),implementation_sha256=sha256(base.measure.__file__),
        explicit_site_kernel_sha256=sha256(base.site.__file__),classifier_sha256=sha256(base.site.original.__file__),
        selection='Restrict to model-organism cellular protein accessions in the listed existing RCSB metadata archives. From all rows of the frozen CryptoBank source require two experimental structures, both source resolutions in (0,1.8] A, equal nonempty accession and source sequence, a nominated single CCD outside the existing buffer and solvent exclusion lists, finite source rmsd_local in [0.5,20] A. Rank by decreasing source rmsd_local, physical specification SHA and row number. Retain at most one specification per unordered PDB pair. Use official ECOD H at both target chains as a necessary exclusion before selecting samples. Round robin in hash order of the full matched ECOD set, maximum eight rows per domain set and accession, maximum 96 rows total. Recheck model-organism scope for the deposited protein entities. Higher source motion enriches discovery; the deposited-coordinate strict criteria alone define a positive.',
        exclusion='All measured physical pairs, all benchmark PDBs, and all source pairs from the two immediately preceding cohorts. Older source-only occurrences are allowed and explicitly counted. Family, aligned complete construct, 16k assembly budget, complete CCD/heavy atoms, documented chemistry, fixed geometric thresholds and independent-family requirements are inherited in full.',
        source_motion_threshold_A=[0.5,20],maximum_per_accession=8,maximum_per_ECOD_set=8,total_cap=CAP))
    uids=set()
    for p in metadata_paths:
        for e in load(p).values():
            for entity in e.get('polymer_entities') or []:
                if entity['entity_poly']['rcsb_entity_polymer_type']=='Protein' and in_scope(entity):
                    uids.update(entity['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])
    freeze(EXP/'model_organism_accessions.json',sorted(uids))
    already=set()
    for p in geometry_paths:
        for r in read_jsonl(p):
            c=r['candidate'];already.add(tuple(sorted((c['apo'],c['holo']))))
    for name in (PREV.name,'strict_promise_20261120'):
        for r in load(ROOT/'experiments'/name/'source_sample.json'):already.add(tuple(sorted((r['apo'],r['holo']))))
    prior_source=set()
    for p in base.prior_lists():
        for r in base.source_rows(p):
            if isinstance(r,dict) and 'apo' in r and 'holo' in r:prior_source.add(tuple(sorted((r['apo'],r['holo']))))
    columns={'rcsb_id','rcsb_id_apo','auth_asym_id','auth_asym_id_apo','ligandId','alphafold','rmsd_local','sequence',
             'sequence_apo','uniprot_id','uniprot_id_apo','resolution','resolution_apo'}
    n,col=base.bank.external_columns(columns)
    def val(name,i):
        levels,codes=col[name]; k=int(codes[i]);return levels[k] if k>=0 else ''
    mask=~np.ma.filled(col['alphafold'][1],True).astype(bool)
    for name in ('resolution','resolution_apo'):
        x=np.ma.filled(col[name][1],np.nan);mask&=(x>0)&(x<=1.8)
    rmsd=np.ma.filled(col['rmsd_local'][1],np.nan);mask&=np.isfinite(rmsd)&(rmsd>=.5)&(rmsd<=20)
    for name in ('uniprot_id','uniprot_id_apo'):
        levels,codes=col[name];mask&=np.array([u in uids for u in levels]+[False])[codes]
    expo=set(registry['PDB']);buffer=original.BUFFERS|continuous.SOLVENT_CODES
    # Keep all specified chains until checking ECOD; one failed chain must not hide an admissible alternate.
    specs={}
    for i in np.flatnonzero(mask):
        uid=val('uniprot_id',i);seq=val('sequence',i)
        if not seq or seq!=val('sequence_apo',i) or uid!=val('uniprot_id_apo',i): continue
        a,h=val('rcsb_id_apo',i).upper(),val('rcsb_id',i).upper();ac,hc=val('auth_asym_id_apo',i),val('auth_asym_id',i);lig=val('ligandId',i)
        pair=tuple(sorted((a,h)))
        if a==h or pair in already or {a,h}&expo or not ac or not hc or lig in buffer:continue
        if not re.fullmatch('[A-Z0-9]{1,3}',lig) or not all(re.fullmatch('[0-9][A-Z0-9]{3}',s) for s in pair):continue
        key=original.digest('|'.join([a,h,ac,hc,lig]));rank=(-float(rmsd[i]),key,int(i))
        if key in specs and specs[key][0]<=rank:continue
        specs[key]=(rank,dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,
            physical_sampling_sha256=key,cohort='source_local_motion',source_row=int(i),source_rmsd_local_A=float(rmsd[i]),
            source_sequence_sha256=original.digest(seq),source_resolutions=[float(col[k][1][i]) for k in ('resolution','resolution_apo')],
            previously_listed_source_pair=pair in prior_source))
    ids={p for _,r in specs.values() for p in (r['apo'],r['holo'])}; mapping=ecod.official_chain_mapper(ids)
    exclusions=set(map(tuple,load(EXP/'excluded_ECOD_H.json')));occupied=set();families=defaultdict(list);counts=Counter()
    for _,r in sorted(specs.values(),key=lambda v:v[0]):
        a,b=[base.ecod_keys(mapping,r[p],r[c]) for p,c in [('apo','apo_chain'),('holo','holo_chain')]]
        if not a or a!=b:counts['missing_or_discordant']+=1;continue
        if a&exclusions:counts['prior_family']+=1;continue
        pair=tuple(sorted((r['apo'],r['holo'])))
        if pair in occupied:counts['duplicate_PDB_pair']+=1;continue
        occupied.add(pair);family=tuple(sorted(a));families[family].append(r);r['source_ECOD_H']=list(family)
    acc_count=Counter();limit_by_family=Counter();selected=[];order=sorted(families,key=lambda f:original.digest(str(f)))
    for rank in range(max(map(len,families.values()),default=0)):
        for f in order:
            if rank>=len(families[f]) or limit_by_family[f]>=8:continue
            row=families[f][rank];uid=row['uniprot_id']
            if acc_count[uid]>=8:continue
            selected.append(row);acc_count[uid]+=1;limit_by_family[f]+=1
            if len(selected)==CAP:break
        if len(selected)==CAP:break
    # JSON canonicalizes tuple-valued domain keys on disk, including during replay.
    for r in selected:r['source_ECOD_H']=[list(k) for k in r['source_ECOD_H']]
    freeze(EXP/'ranked_candidates.json',selected)
    ids=sorted({r[k] for r in selected for k in ('apo','holo')}); entries={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(base.fetch_entries,[ids[i:i+20] for i in range(0,len(ids),20)]):entries.update((e['rcsb_id'],e) for e in batch)
    audit=[];sample=[]
    for r in selected:
        ids=[r['apo'],r['holo']]; why='eligible'
        if not all(p in entries for p in ids):why='current_metadata_unavailable'
        elif not all(in_scope(e) for p in ids for e in entries[p]['polymer_entities'] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein'):why='outside_current_protein_scope'
        if why=='eligible':sample.append(r)
        audit.append(dict(id=r['physical_sampling_sha256'],decision=why))
    write_jsonl(OUT/'current_scope_audit.jsonl',audit);freeze(EXP/'source_sample.json',sample)
    result=dict(source_archive_rows=n,model_organism_accessions_in_snapshot=len(uids),source_specs_before_domain_filter=len(specs),
        source_gate_reasons=dict(counts),unused_domain_qualified_pairs=len(occupied),distinct_ECOD_sets_before_cap=len(families),
        ranked_before_current_metadata=len(selected),source_specs=len(sample),selected_accessions=len({r['uniprot_id'] for r in sample}),
        previously_listed_source_pairs=sum(r['previously_listed_source_pair'] for r in sample),already_measured_pairs_reused=0,
        current_scope_decisions=dict(Counter(r['decision'] for r in audit)))
    dump(OUT/'selection.json',result);print('MOTION_SOURCE_COMPLETE',result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','metadata','measure']); stage=p.parse_args().stage
    configure();{'select':select,'metadata':base.metadata,'measure':base.qualify_and_measure}[stage]()
