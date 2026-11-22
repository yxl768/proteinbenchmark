"""Search other deposited ligand states of every independently eligible reference family."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import re
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256,write_jsonl
from evaluation import strict_cryptobench_full_20261120 as parent
from evaluation import rcsb_discovery_queries_20261120 as api
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_verified_family_states_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
PARENTS=('strict_reference_proteomes_20261120','strict_reference_proteomes_remainder_20261120')
PREVIOUS=('strict_cryptobench_full_20261120','strict_published_reference_siblings_20261120',*PARENTS,'strict_lab_metabolism_20261120')
base=parent.base


def run():
    sources=[ROOT/'experiments'/n/'ecod_qualified_candidates.json' for n in PARENTS]
    cases=[r for p in sources for r in load(p)]
    uids=sorted({r['uniprot_id'] for r in cases})
    prior=load(parent.EXP/'selection_protocol.json')
    freeze(EXP/'selection_protocol.json',dict(prior,parent_families={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
        accessions=uids,discovery_implementation_sha256=sha256(__file__),
        selection='Every accession from both seven-taxon reference cohorts that already passed the family/construct gates, selected without using geometry outcomes or model performance. Search all RCSB entries indexed to those accessions. Require the exact previously qualified canonical and chemical target sequence, both deposited experimental resolutions <=2.5 A, and all partner organisms within the original scope. Enumerate directed new deposited ligand conditions when a nonbuffer holo CCD is absent from the comparison entry. Select one target chain per construct by lexical author-chain ID; keep all eligible explicit instances under the unchanged original rule. One hash-selected specification per unordered PDB pair, rank before geometry, then cover all reference ligands round-robin. First 32 pairs per accession. Retain the complete pre-geometry candidate list.'))
    for filename in ('exclusion_registry.json','excluded_sequences.fasta','excluded_ECOD_H.json'):
        p=EXP/filename; src=parent.EXP/filename
        if p.is_file():assert sha256(p)==sha256(src)
        else:p.write_bytes(src.read_bytes())
    known=set()
    for key,h in prior['geometry_exclusions'].items():
        assert sha256(ROOT/key)==h
        for r in read_jsonl(ROOT/key):
            c=r['candidate'];known.add(tuple(sorted((c['apo'],c['holo']))))
    for n in PREVIOUS:
        for r in load(ROOT/'experiments'/n/'source_sample.json'):
            known.add(tuple(sorted((r['apo'],r['holo']))))
    registry=load(EXP/'exclusion_registry.json')
    approved=defaultdict(set)
    for name in PARENTS:
        previous=load(ROOT/'experiments'/name/'original_entries.json')
        for r in load(ROOT/'experiments'/name/'ecod_qualified_candidates.json'):
            e,=[x for x in previous[r['holo']]['polymer_entities'] if r['holo_chain'] in x['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            approved[r['uniprot_id']].add((base.bank.sequence(e),''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split())))
    found={u:sorted(api.search_accession(RES/'accessions',u)) for u in uids}
    all_ids=sorted(set().union(*(set(v) for v in found.values())))
    entries={}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for batch in workers.map(lambda group:api.entries(RES/'metadata',group),[all_ids[i:i+18] for i in range(0,len(all_ids),18)]):
            entries.update((e['rcsb_id'],e) for e in batch)
    assert set(entries)==set(all_ids)
    chosen=[];pool=[];meta=[]
    solvents=base.original.BUFFERS|parent.motion.continuous.SOLVENT_CODES
    for uid,ids in found.items():
        by_construct=defaultdict(list)
        for pdb in ids:
            e=entries[pdb]; rec=dict(accession=uid,pdb=pdb);meta.append(rec)
            resolutions=e['rcsb_entry_info']['resolution_combined'] or []
            if pdb in registry['PDB'] or not resolutions or not 0<min(resolutions)<=2.5:rec['decision']='previous_or_resolution';continue
            proteins=[p for p in e['polymer_entities'] or [] if p['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            if not all(parent.motion.in_scope(p) for p in proteins):rec['decision']='outside_scope';continue
            ccd={p['pdbx_entity_nonpoly']['comp_id'] for p in e.get('nonpolymer_entities') or []}
            eligible=[]
            for protein in proteins:
                ident=protein['rcsb_polymer_entity_container_identifiers']
                key=base.bank.sequence(protein),''.join(protein['entity_poly']['pdbx_seq_one_letter_code'].split())
                if uid in (ident['uniprot_ids'] or []) and key in approved[uid]:
                    eligible.append((key,min(ident['auth_asym_ids'])))
            rec['decision']='qualified_construct' if eligible else 'different_construct'
            for k in {a[0] for a in eligible}:
                by_construct[k].append((pdb,min(ch for key,ch in eligible if key==k),ccd))
        candidates=defaultdict(list)
        for members in by_construct.values():
            for left,right in combinations(sorted(members),2):
                physical=tuple(sorted((left[0],right[0])))
                if physical in known:continue
                for (apo,ac,a_ccd),(holo,hc,h_ccd) in [(left,right),(right,left)]:
                    for lig in sorted(h_ccd-a_ccd-solvents):
                        if not re.fullmatch('[A-Z0-9]{1,3}',lig):continue
                        key=base.original.digest('|'.join((apo,holo,ac,hc,lig)))
                        candidates[physical].append(dict(apo=apo,holo=holo,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,
                            physical_sampling_sha256=key,cohort='qualified_reference_family_other_states'))
        ligand_groups=defaultdict(list)
        for values in candidates.values():
            best=min(values,key=lambda r:r['physical_sampling_sha256'])
            ligand_groups[best['ligand']].append(best)
        for v in ligand_groups.values():v.sort(key=lambda r:r['physical_sampling_sha256'])
        keys=sorted(ligand_groups,key=base.original.digest)
        ordered=[ligand_groups[k][i] for i in range(max((len(v) for v in ligand_groups.values()),default=0))
                 for k in keys if i<len(ligand_groups[k])]
        pool.extend(ordered);chosen.extend(ordered[:32])
    freeze(EXP/'eligible_pool.json',pool);freeze(EXP/'source_sample.json',chosen)
    write_jsonl(OUT/'entry_audit.jsonl',meta)
    dump(OUT/'selection.json',dict(accessions=uids,source_entries=len(entries),entries_per_accession={k:len(v) for k,v in found.items()},
         eligible_pairs=len(pool),selected_specs=len(chosen),remaining=len(pool)-len(chosen),
         source_decisions=dict(Counter(r['decision'] for r in meta)),eligible_pairs_per_accession=dict(Counter(r['uniprot_id'] for r in pool))))
    print('VERIFIED_FAMILY_STATES',load(OUT/'selection.json'),flush=True)
    parent.EXP=base.EXP=EXP;parent.OUT=base.OUT=OUT;parent.RES=base.RES=RES
    base.fetch_entries=lambda group:api.entries(RES/'metadata',group)
    parent.metadata();base.qualify_and_measure()
    print('STRICT',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
