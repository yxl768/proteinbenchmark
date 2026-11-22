"""Discover fixed-site pairs from reference proteomes beyond the prior accession sample."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import re
import requests
import numpy as np
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation import strict_cryptobench_full_20261120 as parent
from evaluation import rcsb_discovery_queries_20261120 as api
from evaluation.pocket_family_blind_20261115 import freeze

base=parent.base;motion=parent.motion
NAME='strict_reference_proteomes_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
PREVIOUS=parent.EXP
TAXA=[3702,4530,4932,559292,9606,9913,10090]


def accessions():
    result=set()
    for tax in TAXA:
        path=RES/'taxonomy'/(str(tax)+'.tsv');receipt=path.with_suffix('.source.json')
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            query='(organism_id:'+str(tax)+') AND (reviewed:true)'
            url='https://rest.uniprot.org/uniprotkb/stream'
            params={'query':query,'format':'tsv','fields':'accession,organism_id'}
            last=None
            for i in range(4):
                try:
                    with requests.Session() as session:
                        session.trust_env=i%2==0;resp=session.get(url,params=params,timeout=(8,45));resp.raise_for_status()
                        raw=resp.content
                    assert raw.startswith(b'Entry\tOrganism (ID)')
                    path.write_bytes(raw);freeze(receipt,dict(url=url,parameters=params,sha256=sha256(path),
                        release=resp.headers.get('X-UniProt-Release')));break
                except (requests.RequestException,AssertionError) as exc:last=exc
            else:raise RuntimeError('Incomplete UniProt source '+str(tax)) from last
        assert load(receipt)['sha256']==sha256(path)
        for line in path.read_text().splitlines()[1:]:
            acc,actual=line.split('\t');assert int(actual)==tax
            result.add(acc)
    return result


def run():
    plan=load(PREVIOUS/'selection_protocol.json')
    freeze(EXP/'selection_protocol.json',dict(plan,selection='Search all experimental CryptoBank rows for reviewed UniProt accessions from the registered seven taxa, including proteins outside previously downloaded RCSB snapshots. Require source exact sequence/accession, both resolutions <=2.5 A, local RMSD >=0.5 and <=20 A, existing explicit ligand code, an unused physical PDB pair and matching unexposed ECOD H. Keep the highest source motion record per unordered PDB pair, tie by physical hash then source row. Round robin per ECOD set by decreasing source motion, max twelve per family and max 300 pairs. Independently verify current experimental metadata and all original strict geometry, chemistry and family requirements. Every eligible explicit nominated CCD instance is measured up to the original eight-instance limit.',
        taxonomy_source='Official UniProtKB reviewed accession and taxonomy export per organism.',organism_taxonomy_ids=TAXA,source=load(base.bank.source.RES/'data_receipt.json'),
        max_per_family=12,total_cap=300,discovery_script_sha256=sha256(__file__)))
    for n in ('exclusion_registry.json','excluded_sequences.fasta','excluded_ECOD_H.json'):
        p=EXP/n
        if p.exists():assert sha256(p)==sha256(PREVIOUS/n)
        else:p.write_bytes((PREVIOUS/n).read_bytes())
    uids=accessions();reg=load(EXP/'exclusion_registry.json');seen=set()
    for p in list(plan['geometry_exclusions'])+['review/strict_published_reference_siblings_20261120/geometry_cases.jsonl']:
        for r in read_jsonl(ROOT/p):
            s=r['candidate'];seen.add(tuple(sorted([s['apo'],s['holo']])))
    for cohort in ('strict_cryptobench_full_20261120','strict_motion_search_20261120','strict_motion_remainder_20261120','strict_promise_20261120','strict_family_search_20261120'):
        for r in load(ROOT/'experiments'/cohort/'source_sample.json'):seen.add(tuple(sorted([r['apo'],r['holo']])))
    exposure=set(reg['PDB']);buffer=base.original.BUFFERS|motion.continuous.SOLVENT_CODES
    cols={'rcsb_id','rcsb_id_apo','auth_asym_id','auth_asym_id_apo','ligandId','alphafold','rmsd_local','sequence','sequence_apo',
        'uniprot_id','uniprot_id_apo','resolution','resolution_apo'}
    n,col=base.bank.external_columns(cols)
    def value(k,i):
        levels,codes=col[k];idx=int(codes[i]);return levels[idx] if idx>=0 else ''
    mask=~np.ma.filled(col['alphafold'][1],True).astype(bool)
    for key in ('resolution','resolution_apo'):
        arr=np.ma.filled(col[key][1],np.nan);mask&=(arr>0)&(arr<=2.5)
    rmsd=np.ma.filled(col['rmsd_local'][1],np.nan);mask&=np.isfinite(rmsd)&(rmsd>=.5)&(rmsd<=20)
    for key in ('uniprot_id','uniprot_id_apo'):
        levels,idx=col[key];mask&=np.asarray([x in uids for x in levels]+[False])[idx]
    specs={}
    for i in np.flatnonzero(mask):
        uid=value('uniprot_id',i);seq=value('sequence',i)
        if not seq or seq!=value('sequence_apo',i) or uid!=value('uniprot_id_apo',i):continue
        a,h=value('rcsb_id_apo',i).upper(),value('rcsb_id',i).upper();lig=value('ligandId',i)
        ac,hc=value('auth_asym_id_apo',i),value('auth_asym_id',i)
        if a==h or not ac or not hc or {a,h}&exposure or tuple(sorted((a,h))) in seen or lig in buffer:continue
        if not re.fullmatch('[A-Z0-9]{1,3}',lig) or not all(re.fullmatch('[0-9][A-Z0-9]{3}',p) for p in (a,h)):continue
        key=base.original.digest('|'.join((a,h,ac,hc,lig)))
        rank=(-float(rmsd[i]),key,int(i))
        if key not in specs or rank<specs[key][0]:
            specs[key]=(rank,dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,cohort='reviewed_proteome_CryptoBank',
                source_row=int(i),source_rmsd_A=float(rmsd[i]),physical_sampling_sha256=key))
    ids={r[k] for _,r in specs.values() for k in ('apo','holo')}
    mapper=base.ecod.official_chain_mapper(ids);excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    families=defaultdict(list);occupied=set();exclusions=Counter()
    for _,r in sorted(specs.values(),key=lambda x:x[0]):
        a,b=[base.ecod_keys(mapper,r[p],r[c]) for p,c in [('apo','apo_chain'),('holo','holo_chain')]]
        pair=tuple(sorted((r['apo'],r['holo'])))
        if not a or a!=b:exclusions['ECOD_missing_or_discordant']+=1;continue
        if a&excluded:exclusions['historical_ECOD']+=1;continue
        if pair in occupied:exclusions['duplicate_physical_pair']+=1;continue
        occupied.add(pair);families[tuple(sorted(a))].append(r)
    ordered=sorted(families,key=lambda group:base.original.digest(str(group)))
    selected=[families[g][i] for i in range(12) for g in ordered if len(families[g])>i][:300]
    freeze(EXP/'source_sample.json',selected)
    dump(OUT/'selection.json',dict(source_rows=n,reviewed_accessions=len(uids),matched_rows=int(mask.sum()),unused_source_specs=len(specs),
        distinct_ECOD_sets=len(families),eligible_unused_physical_pairs=len(occupied),previously_examined_pairs_excluded=len(seen),
        selected_specs=len(selected),exclusions=dict(exclusions),taxonomy_receipts={str(t):sha256(RES/'taxonomy'/(str(t)+'.tsv')) for t in TAXA}))
    print('PROTEOME_SELECTION',len(uids),len(occupied),len(families),len(selected),flush=True)
    parent.EXP=base.EXP=EXP;parent.OUT=base.OUT=OUT;parent.RES=base.RES=RES
    base.fetch_entries=lambda batch:api.entries(RES/'metadata',batch)
    parent.metadata();base.qualify_and_measure()
    print(load(OUT/'summary.json'))


if __name__=='__main__':run()
