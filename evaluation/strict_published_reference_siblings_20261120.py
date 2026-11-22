"""Use other deposited states of a specified benign reference with an explicit ligand."""
from collections import Counter
import json
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation import strict_cryptobench_full_20261120 as parent
from evaluation import rcsb_discovery_queries_20261120 as api
from evaluation.pocket_family_blind_20261115 import freeze

base=parent.base
ORIG=parent.EXP
NAME='strict_published_reference_siblings_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def run():
    registry=load(ORIG/'exclusion_registry.json')
    prior=load(ORIG/'selection_protocol.json')
    case,=[r for r in load(ORIG/'source_sample.json') if r['apo']=='4BRR' and r['holo']=='4UXZ' and r['apo_chain']=='E']
    assert case['uniprot_id']=='P0ABN1' and case['published_instances']==[['A','1123']]
    freeze(EXP/'selection_protocol.json',dict(prior,selection='Use the same published ligand 79N in 4UXZ chain A (auth A1123) and every other deposited state of E. coli K-12 diacylglycerol kinase carrying the exact reference construct. Enumerate every protein copy in every other deposit within the 2.5 A source ceiling. Exclude previously registered chains, all previously measured pairs and prior benchmark exposures. Use the same author site, exact construct, complete local coordinates, chemical and family rules, and fixed measurements. Multiple copies in the same entry do not constitute independent families.',
        parent_source=case,parent_source_sha256=sha256(ORIG/'source_sample.json'),discovery_script_sha256=sha256(__file__)))
    for name in ('exclusion_registry.json','excluded_sequences.fasta','excluded_ECOD_H.json'):
        dest=EXP/name
        if dest.is_file():assert sha256(dest)==sha256(ORIG/name)
        else:dest.write_bytes((ORIG/name).read_bytes())
    previous=set()
    for filename,h in prior['geometry_exclusions'].items():
        assert sha256(ROOT/filename)==h
        for r in read_jsonl(ROOT/filename):
            c=r['candidate'];previous.add(tuple(sorted((c['apo'],c['holo']))))
    ids=sorted(api.search_accession(RES/'accessions',case['uniprot_id']))
    entries={}
    for i in range(0,len(ids),18):entries.update((r['rcsb_id'],r) for r in api.entries(RES/'metadata',ids[i:i+18]))
    ref=entries[case['holo']]
    chainids=lambda e:e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']
    target,=[e for e in ref['polymer_entities'] if case['holo_chain'] in chainids(e)]
    chemical=lambda e:''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split())
    coords=[];ledger=[]
    for p in ids:
        rec=dict(pdb=p,decision='retained',eligible_chains=0);ledger.append(rec)
        if p==ref['rcsb_id']:rec['decision']='reference';continue
        if p in registry['PDB'] or tuple(sorted((p,case['holo']))) in previous:rec['decision']='historical_exposure_or_measurement';continue
        if p not in entries:rec['decision']='missing_metadata';continue
        e=entries[p];resolution=e['rcsb_entry_info']['resolution_combined']
        if not resolution or not 0<min(resolution)<=2.5:rec['decision']='resolution';continue
        matched=[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein' and chemical(t)==chemical(target)
            and base.bank.sequence(t)==base.bank.sequence(target) and case['uniprot_id'] in (t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])]
        if not matched:rec['decision']='unmatched_construct';continue
        for entity in matched:
            for chain in sorted(chainids(entity)):
                if (p,chain)==(case['apo'],case['apo_chain']):continue
                key=base.original.digest('|'.join((p,case['holo'],chain,case['holo_chain'],case['ligand'])))
                coords.append(dict(case,apo=p,apo_chain=chain,physical_sampling_sha256=key,cohort='published_reference_siblings'))
                rec['eligible_chains']+=1
    freeze(EXP/'source_sample.json',coords);write_jsonl(OUT/'source_audit.jsonl',ledger)
    parent.EXP=base.EXP=EXP;parent.OUT=base.OUT=OUT;parent.RES=base.RES=RES
    base.fetch_entries=lambda batch:api.entries(RES/'metadata',batch)
    parent.metadata()
    parent.measure()
    dump(OUT/'selection.json',dict(accession_deposits=len(ids),selected_specs=len(coords),distinct_candidate_state_entries=len({r['apo'] for r in coords}),
        source_dispositions=dict(Counter(r['decision'] for r in ledger)),source_family_count=1))
    print(load(OUT/'summary.json'))


if __name__=='__main__':run()
