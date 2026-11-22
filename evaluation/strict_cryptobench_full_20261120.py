"""Screen the complete original-plan CryptoBench source with registered ligand instances."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import re

from Bio import SeqIO
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import strict_motion_search_20261120 as motion
from evaluation.pocket_family_blind_20261115 import freeze

base=motion.base
NAME='strict_cryptobench_full_20261120'
EXP,OUT,RES=(ROOT/s/NAME for s in ('experiments','review','resources'))
SOURCE=ROOT/'data_manifest/upstream/cryptobench.json'
PREV=ROOT/'experiments/strict_family_search_20261120'


def select():
    receipt=load(SOURCE.with_suffix('.json.source.json'))
    assert sha256(SOURCE)==receipt['sha256']
    history=ROOT/'review/followup_20261120'
    old=load(history/'strict_and_continuous_reconciliation.json')['source_files_sha256']
    recent=load(history/'latest_strict_search.json')['inputs_sha256']
    geometries={p:h for p,h in old.items() if p.endswith('.jsonl')}
    geometries.update({p:h for p,h in recent.items() if p.endswith('/geometry_cases.jsonl')})
    freeze(EXP/'selection_protocol.json',dict(original_plan_sha256=load(PREV/'selection_protocol.json')['original_plan_sha256'],
        source_sha256=receipt['sha256'],source='Author-deposited CryptoBench complete dataset, 1107 apo IDs. Use the deposited reference ligand CCD, author chain and residue number provided for each published site.',
        source_quality='Both experimental current resolutions <=2.5 A. Track both <=1.8 vs at least one >1.8 separately. This is a prospectively declared discovery range; complete local coordinates and all strict thresholds unchanged.',
        selection='Process every source row. Require unused experimental PDB pair, matched official ECOD H outside all registered prior families, exact accession/construct, registered biological/model-organism protein scope, all long partners audited. Use every remaining explicitly associated published ligand instance. Only coordinated primary/threshold-sensitive all-atom evidence and complete chemistry qualify.',
        geometry_exclusions=geometries,registry_sha256=sha256(PREV/'exclusion_registry.json'),model_organism_scope_sha256=sha256(motion.__file__),
        selection_code_sha256=sha256(__file__),shared_qualification_sha256=sha256(base.__file__),
        implementation_sha256=sha256(base.measure.__file__),explicit_site_kernel_sha256=sha256(base.site.__file__),
        classifier_sha256=sha256(base.site.original.__file__)))
    for name in ('exclusion_registry.json','excluded_sequences.fasta','excluded_ECOD_H.json'):
        dst=EXP/name
        if dst.exists():assert sha256(dst)==sha256(PREV/name)
        else:dst.write_bytes((PREV/name).read_bytes())
    measured=set()
    for p,h in geometries.items():
        assert sha256(ROOT/p)==h
        for row in read_jsonl(ROOT/p):
            s=row['candidate']
            measured.add(tuple(sorted((s['apo'],s['holo']))))
    data=load(SOURCE)
    registry=load(EXP/'exclusion_registry.json')
    excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    pdbs={p.upper() for p in data}|{r['holo_pdb_id'].upper() for rows in data.values() for r in rows}
    annotation=motion.ecod.official_chain_mapper(pdbs)
    occupied=set(registry['PDB']); solvents=motion.original.BUFFERS|motion.continuous.SOLVENT_CODES
    records=[];specs={}
    for apo,properties in data.items():
        a=apo.upper()
        for idx,r in enumerate(properties):
            h=r['holo_pdb_id'].upper(); ac,hc,lig=r['apo_chain'],r['holo_chain'],r['ligand']
            key=motion.original.digest('|'.join((a,h,ac,hc,lig)))
            item=dict(source_row=[apo,idx],pair=[a,h],parent=key,decision='retained_for_deposit_check')
            records.append(item)
            if a==h: item['decision']='same_entry';continue
            if {a,h}&occupied: item['decision']='previous_PDB';continue
            if tuple(sorted((a,h))) in measured:item['decision']='previous_geometry_pair';continue
            if not re.fullmatch('[A-Z0-9]{1,3}',lig) or lig in solvents:item['decision']='not_a_primary_CCD';continue
            ka,kb=base.ecod_keys(annotation,a,ac),base.ecod_keys(annotation,h,hc)
            if not ka or ka!=kb:item['decision']='ECOD_missing_or_discordant';continue
            if ka&excluded:item['decision']='previous_ECOD_H';continue
            if not r['ligand_chain'] or not re.fullmatch(r'-?\d+[A-Za-z]?',str(r['ligand_index'])):
                item['decision']='unresolved_published_ligand_index';continue
            if key not in specs:
                specs[key]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=r['uniprot_id'],
                    cohort='CryptoBench_registered_site',physical_sampling_sha256=key,published_instances=[],source_rows=[])
            spec=specs[key]
            assert spec['uniprot_id']==r['uniprot_id']
            instance=[r['ligand_chain'],str(r['ligand_index'])]
            if instance not in spec['published_instances']:spec['published_instances'].append(instance)
            spec['source_rows'].append([apo,idx])
    pool=[specs[k] for k in sorted(specs)]
    freeze(EXP/'source_sample.json',pool)
    write_jsonl(OUT/'source_audit.jsonl',records)
    stats=dict(source_rows=len(records),source_apo_entries=len(data),distinct_source_pairs=len({tuple(sorted(r['pair'])) for r in records}),
        prefiltered_specs=len(pool),initial_dispositions=dict(Counter(r['decision'] for r in records)))
    dump(OUT/'selection.json',stats);print('PUBLISHED_SOURCE',stats,flush=True)


def metadata():
    selected=load(EXP/'source_sample.json')
    registry=load(EXP/'exclusion_registry.json')
    seqs={str(r.seq) for r in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    ids=sorted({s[k] for s in selected for k in ('apo','holo')})
    entries={}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for batch in workers.map(base.fetch_entries,[ids[i:i+18] for i in range(0,len(ids),18)]):
            entries.update((e['rcsb_id'],e) for e in batch)
    freeze(EXP/'original_entries.json',entries)
    mapping=motion.ecod.official_chain_mapper(set(ids))
    excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    freeze(EXP/'protocol.json',dict(selection_sha256=sha256(EXP/'selection_protocol.json'),
        selected_sha256=sha256(EXP/'source_sample.json'),metadata_sha256=sha256(EXP/'original_entries.json'),
        resource_limits=load(base.BASE/'protocol.json')['resource_limits'],strict_screen_sha256=load(base.BASE/'protocol.json')['strict_screen_sha256']))
    retained=[];audit=[]
    for s in selected:
        pair=[s['holo'],s['apo']];chains=[s['holo_chain'],s['apo_chain']];reasons=[]
        rec=dict(candidate_id=s['physical_sampling_sha256'],pair=pair,cohort=s['cohort'],reasons=reasons)
        audit.append(rec)
        if not all(p in entries for p in pair):reasons.append('current_entry_missing');continue
        proteins=[[e for e in entries[p]['polymer_entities'] or [] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein'] for p in pair]
        if not all(es and all(motion.in_scope(e) for e in es) for es in proteins):
            reasons.append('outside_model_organism_scope');continue
        res=[entries[p]['rcsb_entry_info']['resolution_combined'] or [] for p in pair]
        if not all(x and 0<min(x)<=2.5 for x in res):reasons.append('above_frozen_resolution_ceiling')
        else:rec['resolution_stratum']='both_le_1p8' if all(min(x)<=1.8 for x in res) else 'at_least_one_gt_1p8'
        targets=[]; partners=[]
        for p,ch,es in zip(pair,chains,proteins):
            hit=[e for e in es if ch in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            if len(hit)!=1:reasons.append('unresolved_author_chain');continue
            target=hit[0];targets.append(target)
            if s['uniprot_id'] not in (target['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []):reasons.append('accession_mismatch')
            for e in es:
                if e is target or len(base.bank.sequence(e))<80:continue
                author=sorted(e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'])[0]
                partners.append(base.ecod_keys(mapping,p,author))
        ka,kb=[base.ecod_keys(mapping,p,ch) for p,ch in zip(pair,chains)]
        if not ka or ka!=kb:reasons.append('ECOD_missing_or_discordant')
        if any(v&excluded for v in [ka,kb]+partners):reasons.append('previous_partner_or_target_ECOD')
        if any(not v for v in partners):reasons.append('unresolved_partner_ECOD')
        if s['ligand'] not in {e['pdbx_entity_nonpoly']['comp_id'] for e in entries[pair[0]]['nonpolymer_entities'] or []}:reasons.append('reference_CCD_missing')
        if len(targets)!=2:continue
        a,b=targets;seq=base.bank.sequence(a)
        chem=[''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split()) for e in targets]
        if seq!=base.bank.sequence(b) or chem[0]!=chem[1] or not 30<=len(seq)<=800:reasons.append('deposited_construct_or_length')
        pf={v['rcsb_pfam_accession'] for e in targets for v in e.get('pfams') or []}
        if seq in seqs or pf&set(registry['Pfam']):reasons.append('prior_Pfam_or_sequence')
        if reasons:continue
        retained.append(dict(s,source='Original-plan CryptoBench published site',sequence=seq,source_sequence_length=len(seq),
            source_pfams=sorted(pf),source_taxonomy_ids=sorted({v['ncbi_taxonomy_id'] for e in targets for v in e['rcsb_entity_source_organism']}),
            title=a['rcsb_polymer_entity']['pdbx_description'],reference_entity=a['rcsb_polymer_entity_container_identifiers']['entity_id'],
            target_entity=b['rcsb_polymer_entity_container_identifiers']['entity_id'],family_prescreen='eligible_metadata',resolution_stratum=rec['resolution_stratum']))
    freeze(EXP/'candidates.json',retained);write_jsonl(OUT/'metadata_audit.jsonl',audit)
    print('DEPOSIT_GATE',len(selected),len(retained),flush=True)


def measure():
    original=base.measure.fixed.nominate
    def published_sites(s):
        accepted=set(map(tuple,s['published_instances']))
        return [r for r in original(s) if (r['auth_chain'],str(r['auth_seq_id'])+r['insertion_code'].strip()) in accepted]
    base.measure.fixed.nominate=published_sites
    try:base.qualify_and_measure()
    finally:base.measure.fixed.nominate=original


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','metadata','measure']);stage=p.parse_args().stage
    base.EXP,base.OUT,base.RES=EXP,OUT,RES
    {'select':select,'metadata':metadata,'measure':measure}[stage]()
