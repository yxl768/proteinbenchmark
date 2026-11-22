"""Screen the complete pinned ProMiSE ligand-induced source for unused strict families."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
from pathlib import Path
import re

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from conformation_grounding.geometry import Reject, resolve_auth_chain
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding import release_domain_reaudit as ecod
from evaluation import strict_family_search_20261120 as base
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation import fixed_roi_blind_20261119 as continuous
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_promise_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
PREV=ROOT/'experiments/strict_family_search_20261120'
SOURCE=ROOT/'data_manifest/upstream/promise_ligand-induced.csv'
TAXA=original.TAXA|{559292,1423,224308,224324,83333,511145,100226,2336}


def configure():
    base.EXP,base.OUT,base.RES=EXP,OUT,RES


def names_for_copy(chain_names,copy):
    return [a for a in chain_names if re.fullmatch(re.escape(a)+r'\d+',copy)]


@lru_cache(maxsize=None)
def confirmed_chain(pdb,assembly,copy):
    path=original.RAW/(pdb+'.cif'); original.fetch('https://files.rcsb.org/download/'+pdb+'.cif',path)
    return resolve_auth_chain(path,MMCIF2Dict(str(path)),dict(kind='assembly',assembly=assembly,chain=copy))


def select():
    configure()
    source_receipt=load(SOURCE.with_suffix('.csv.source.json'));assert sha256(SOURCE)==source_receipt['sha256']
    rows=list(csv.DictReader(SOURCE.open(encoding='utf8',newline='')))
    registry=load(PREV/'exclusion_registry.json');freeze(EXP/'exclusion_registry.json',registry)
    for key in ('excluded_sequences.fasta','excluded_ECOD_H.json'):
        path=EXP/key; data=(PREV/key).read_bytes()
        if path.exists():assert path.read_bytes()==data
        else:path.write_bytes(data)
    freeze(EXP/'selection_protocol.json',dict(
        source=source_receipt,source_rows=len(rows),original_plan_sha256=load(PREV/'selection_protocol.json')['original_plan_sha256'],
        selection_code_sha256=sha256(__file__),shared_qualification_sha256=sha256(base.__file__),
        selection='All rows of the original-plan ProMiSE ligand-induced category. Record every exclusion. Require distinct PDBs, unused benchmark PDBs, novel geometry pairs, matching complete chemical constructs, both current experimental resolutions at most 1.8 A and model-organism protein entities. For each orientation, enumerate every nonbuffer, nonsolvent single CCD deposited uniquely in that state, then enumerate all associated instances using the frozen procedure. Source state numbers have no role in selection of a direction or any answer.',
        chain_mapping='Before any geometry, use exact Gemmi AddNumber assembly-to-author-chain resolution on both raw deposits for rows surviving metadata. A necessary ECOD guard can reject earlier if no annotated matching copy-name candidate in either state could pass the pinned ECOD test.',
        family_registry_sha256=sha256(EXP/'exclusion_registry.json'),excluded_sequences_sha256=sha256(EXP/'excluded_sequences.fasta'),
        excluded_ECOD_H_sha256=sha256(EXP/'excluded_ECOD_H.json'),organism_whitelist=sorted(TAXA),
        resource_limits=load(PREV/'protocol.json')['resource_limits'],implementation_sha256=sha256(base.measure.__file__),
        explicit_site_kernel_sha256=sha256(base.site.__file__),classifier_sha256=sha256(base.site.original.__file__),
        maximum_resolution_A=1.8,model_answers_used=False))
    exposed=set(registry['PDB']); measured=set()
    old=load(ROOT/'review/followup_20261120/strict_and_continuous_reconciliation.json')
    paths=[ROOT/n for n in old['source_files_sha256'] if n.endswith('.jsonl')]
    paths.append(ROOT/'review/strict_family_search_20261120/geometry_cases.jsonl')
    for p in paths:
        for record in read_jsonl(p):
            s=record['candidate'];measured.add(tuple(sorted((s['apo'],s['holo']))))
    ids={r[k].upper() for r in rows for k in ('pdb_a','pdb_b')}
    mapping=ecod.official_chain_mapper(ids); excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    chains_by_pdb={p:[c for pp,c in mapping if pp==p] for p in ids}
    eligible=[]; logs=[]
    for i,r in enumerate(rows):
        p,q=r['pdb_a'].upper(),r['pdb_b'].upper(); rec=dict(source_row=i,cluster=r['cluster'],pair=[p,q],decision='pending_metadata')
        logs.append(rec)
        if p==q: rec['decision']='same_PDB';continue
        if {p,q}&exposed: rec['decision']='exposed_PDB';continue
        if tuple(sorted((p,q))) in measured: rec['decision']='previous_geometry_pair';continue
        possible=[[(a,base.ecod_keys(mapping,pdb,a)) for a in names_for_copy(chains_by_pdb[pdb],r['chain_'+suffix])] for suffix,pdb in [('a',p),('b',q)]]
        same=[ks for _,ks in possible[0] for _,ks2 in possible[1] if ks and ks==ks2]
        if not same: rec['decision']='official_ECOD_missing_or_discordant';continue
        if all(keys&excluded for keys in same): rec['decision']='official_ECOD_prior_overlap';continue
        eligible.append((r,rec))
    pool=sorted({x[k].upper() for x,_ in eligible for k in ('pdb_a','pdb_b')}); entries={}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for batch in ex.map(base.fetch_entries,[pool[i:i+20] for i in range(0,len(pool),20)]):
            entries.update((e['rcsb_id'],e) for e in batch)
    freeze(EXP/'source_entry_metadata.json',entries)
    specimens={};raw_ids=set();buffers=original.BUFFERS|continuous.SOLVENT_CODES
    for row,rec in eligible:
        pair=rec['pair'];reasons=[];rec['metadata_exclusions']=reasons
        if not all(p in entries for p in pair):rec['decision']='current_entry_unavailable';continue
        targets=[];author_names=[]
        for p,suffix in zip(pair,'ab'):
            entry=entries[p]; resol=entry['rcsb_entry_info']['resolution_combined'] or []
            if not resol or not 0<min(resol)<=1.8:reasons.append('resolution_outside_stratum')
            prots=[v for v in entry['polymer_entities'] if v['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            probable=[]
            for e in prots:
                taxa={v['ncbi_taxonomy_id'] for v in e['rcsb_entity_source_organism'] or [] if v['ncbi_taxonomy_id']}
                if not taxa&TAXA or taxa-(TAXA|{562}):reasons.append('outside_model_organism_scope')
                auths=e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']
                probable.extend((c,e) for c in names_for_copy(auths,row['chain_'+suffix]))
            if len(probable)!=1:reasons.append('unresolved_source_copy')
            else:
                c,e=probable[0];targets.append(e);author_names.append(c)
        if len(targets)==2:
            canon=[base.bank.sequence(e) for e in targets]
            chem=[''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split()) for e in targets]
            if chem[0]!=chem[1] or canon[0]!=canon[1] or not 30<=len(canon[0])<=800:reasons.append('deposited_sequence_or_length')
            uids=set(targets[0]['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])&set(targets[1]['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])
            if len(uids)!=1:reasons.append('unique_accession_unavailable')
        if reasons:rec['decision']='metadata_exclusion';rec['metadata_exclusions']=sorted(set(reasons));continue
        codes=[{v['pdbx_entity_nonpoly']['comp_id'] for v in entries[p]['nonpolymer_entities'] or []}-buffers for p in pair]
        orientations=[(i,c) for i in (0,1) for c in sorted(codes[i]-codes[1-i]) if re.fullmatch('[A-Z0-9]{1,3}',c)]
        if not orientations:rec['decision']='no_state_specific_nominated_CCD';continue
        raw_ids.update(pair)
        try: chain=[confirmed_chain(p,row['asm_'+s],row['chain_'+s]) for p,s in zip(pair,'ab')]
        except Reject as error: rec['decision']='source_chain_mapping_failure';rec['detail']=str(error);continue
        if chain!=author_names:rec['decision']='source_author_chain_disagreement';continue
        rec['decision']='specifications_nominated';rec['specifications']=[]
        for i,code in orientations:
            a,h=pair[1-i],pair[i]; ac,hc=chain[1-i],chain[i];key=original.digest('|'.join([a,h,ac,hc,code]))
            if key not in specimens:specimens[key]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=code,uniprot_id=next(iter(uids)),
                cohort='ProMiSE_ligand_induced',source_rows=[],physical_sampling_sha256=key)
            specimens[key]['source_rows'].append(rec['source_row']);rec['specifications'].append(key)
    freeze(EXP/'chain_mapping_raw_sha256.json',{p:sha256(original.RAW/(p+'.cif')) for p in sorted(raw_ids)})
    freeze(EXP/'source_sample.json',[specimens[k] for k in sorted(specimens)])
    write_jsonl(OUT/'source_row_audit.jsonl',logs)
    result=dict(source_rows=len(rows),source_clusters=len({r['cluster'] for r in rows}),
        passed_early_ECOD=len(eligible),current_metadata_entries=len(entries),pair_rows_nominated=sum(r['decision']=='specifications_nominated' for r in logs),
        physical_specs_nominated=len(specimens),per_decision=dict(Counter(r['decision'] for r in logs)),
        metadata_exclusions_nonexclusive=dict(Counter(k for r in logs for k in r.get('metadata_exclusions',[]))))
    dump(OUT/'selection.json',result); print('PROMISE_SOURCE_COMPLETE',result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','metadata','measure']);stage=p.parse_args().stage
    configure();{'select':select,'metadata':base.metadata,'measure':base.qualify_and_measure}[stage]()
