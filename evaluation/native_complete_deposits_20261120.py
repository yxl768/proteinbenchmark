"""Screen whole modeled PDB heteromers before testing or selecting interface changes."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
import json
import gemmi
from conformation_grounding.io import ROOT,load,dump,read_jsonl,sha256,write_jsonl
from conformation_grounding import release_task_recompute as geo
from evaluation import native_new_complexes_20261120 as parent
from evaluation import rcsb_discovery_queries_20261120 as api
from evaluation import strict_family_search_20261120 as base
from evaluation.md_reaudit_pockets_20261114 import fetch
from evaluation.native_family_expansion_20261115 import complete_state,digest
from evaluation.native_heterocomplexes_20261110 import make_pair
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_complete_deposits_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
ORGANISMS=['Homo sapiens','Bos taurus','Saccharomyces cerevisiae','Arabidopsis thaliana','Zea mays']
TAXA={9606,9913,4932,559292,3702,4577}


def run():
    attrs=[('rcsb_entry_info.polymer_entity_count','equals',2),('rcsb_entry_info.polymer_entity_count_protein','equals',2),
        ('rcsb_entry_info.deposited_unmodeled_polymer_monomer_count','equals',0),('rcsb_entry_info.resolution_combined','less_or_equal',2.0),
        ('rcsb_entity_source_organism.ncbi_scientific_name','in',ORGANISMS),('rcsb_entry_info.polymer_monomer_count_minimum','greater_or_equal',20)]
    query=dict(query=dict(type='group',logical_operator='and',nodes=[dict(type='terminal',service='text',
        parameters=dict(attribute=k,operator=o,value=v)) for k,o,v in attrs]),return_type='entry',request_options=dict(return_all_hits=True))
    prior=load(ROOT/'review/native_pool_extension_20261117/family_independence_audit.json')
    old_pf=set()
    for filename in prior['source_metadata_sha256']:
        old_pf.update(next(iter(load(ROOT/filename).values())).get('Pfam',{}))
    old=load(ROOT/'review/native_cdk2_exact_partners_20261117/family_independence_audit.json')
    for c in old['checks']:old_pf.update(c['Pfam'])
    freeze(EXP/'protocol.json',dict(query=query,selection='Every returned deposit, then all partner taxa checked. Exactly two distinct accession sets and the entire chemical plus canonical constructs must match between deposits. Exclude prior native-panel Pfam before observing coordinates and every previous anchor pair. Max12 SHA-selected entries per identical chemical construct combination. Full original label, occupancy, biological-assembly and all-chain rules retained. Select one SHA-first passing physical pair per two-accession group for family audits. This is an adaptive new-family discovery run.',
        all_partner_taxa=sorted(TAXA),previous_native_Pfam=sorted(old_pf),implementation_sha256=sha256(__file__),
        geometric_rule_sha256=sha256(ROOT/'evaluation/native_heterocomplexes_20261110.py'),assembly_rule_sha256=sha256(ROOT/'evaluation/native_family_expansion_20261115.py')))
    response=RES/'search.json'
    if not response.is_file():freeze(response,api.fetch_json('https://search.rcsb.org/rcsbsearch/v2/query',{'json':json.dumps(query,separators=(',',':'))}))
    source=load(response);ids=sorted({x['identifier'] for x in source['result_set']});assert len(ids)==source['total_count']
    freeze(EXP/'source.json',dict(ids=ids,source_sha256=sha256(response)))
    entries={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for chunk in pool.map(lambda batch:api.entries(RES/'metadata',batch),[ids[i:i+18] for i in range(0,len(ids),18)]):
            entries.update((e['rcsb_id'],e) for e in chunk)
    groups=defaultdict(list);meta=[]
    for pdb in ids:
        row=dict(pdb=pdb);meta.append(row)
        if pdb not in entries:row['decision']='missing_metadata';continue
        proteins=entries[pdb]['polymer_entities'];assert len(proteins)==2
        parts=[];pfs=[]
        for e in proteins:
            tax={t['ncbi_taxonomy_id'] for t in e.get('rcsb_entity_source_organism') or []}
            accessions=tuple(sorted(e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []))
            pf={t['rcsb_pfam_accession'] for t in e.get('pfams') or []};pfs.append(pf)
            chem=''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split());seq=base.bank.sequence(e)
            if not tax or not tax<=TAXA or not accessions or not pf:row['decision']='unresolved_or_outside_partner';break
            parts.append((accessions,seq,chem))
        if 'decision' in row:continue
        if any(p&old_pf for p in pfs):row['decision']='previous_native_Pfam';continue
        if set(parts[0][0])&set(parts[1][0]) or parts[0][1]==parts[1][1]:row['decision']='same_partner_type';continue
        if sum(len(v[1]) for v in parts)>2046:row['decision']='input_too_long';continue
        key=tuple(sorted(parts));row['decision']='candidate_construct';groups[key].append(pdb)
    write_jsonl(OUT/'metadata_gate.jsonl',meta)
    known={tuple(sorted((r['A'],r['B']))) for f in [parent.EXP/'candidate_pairs.json'] for r in load(f)}
    for filename in ['native_cdk2_exact_partners_20261117/pair_audit.jsonl','native_heteromer_recombine_20261117/pair_audit.jsonl','native_distinct_partners_20261117/pair_audit.jsonl','native_pool_extension_20261117/screen.jsonl','native_family_expansion_20261115/screen.jsonl']:
        for r in read_jsonl(ROOT/'review'/filename):
            k=('A','B') if 'A' in r else ('apo','holo')
            if all(x in r for x in k):known.add(tuple(sorted(r[x] for x in k)))
    pairs=[];poolcount=0
    for partners,group in sorted(groups.items()):
        if len(group)<2:continue
        members=sorted(group,key=digest);poolcount+=len(members)
        for a,b in combinations(sorted(members[:12]),2):
            if (a,b) in known:continue
            pairs.append(dict(A=a,B=b,group='native_'+'_'.join('+'.join(p[0]) for p in partners),sequences=[digest(p[1]) for p in partners]))
    freeze(EXP/'candidate_pairs.json',pairs)
    selected=sorted({r[s] for r in pairs for s in ('A','B')});paths={};states={};state_audit=[]
    def deposited(pdb):
        for raw in (base.original.RAW,parent.RES/'structures',RES/'structures'):
            p=raw/(pdb+'.cif')
            if p.is_file():return pdb,p
        fetch('https://files.rcsb.org/download/'+pdb+'.cif',p)
        return pdb,p
    with ThreadPoolExecutor(max_workers=3) as pool:
        for pdb,p in pool.map(deposited,selected):
            paths[pdb]=p;record=dict(pdb=pdb,file=p.relative_to(ROOT).as_posix(),sha256=sha256(p),passed=False);state_audit.append(record)
            try:
                st=gemmi.read_structure(str(p))
                assert st.info['_entry.id'].upper()==pdb
                assert all(set(e.full_sequence)<=set(geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                states[pdb]=complete_state(p);record['passed']=True
            except (ValueError,AssertionError,RuntimeError,KeyError) as exc:record['reason']=str(exc)
    write_jsonl(OUT/'states.jsonl',state_audit);geo.read_cif=lru_cache(maxsize=4)(geo.read_cif)
    log=[];passing=defaultdict(list)
    for r in pairs:
        a,b=r['A'],r['B'];row=dict(r,passed=False);log.append(row)
        if a not in states or b not in states:row['reason']='state_gate';continue
        try:
            case=make_pair(dict(reference=a,name=r['group']),b,states[a],states[b])
            passing[r['group']].append(case);row.update(passed=True,questions=len(case['questions']))
        except (ValueError,AssertionError,KeyError) as exc:row['reason']=str(exc)
    write_jsonl(OUT/'pairs.jsonl',log)
    chosen=[min(cases,key=lambda c:digest(c['pair_id'])) for _,cases in sorted(passing.items())]
    write_jsonl(OUT/'pending_family_cases.jsonl',chosen)
    report=dict(source_entries=len(ids),working_metadata=len(entries),metadata_decisions=dict(Counter(r['decision'] for r in meta)),
        eligible_repeated_entries_before_sampling=poolcount,exact_construct_new_pairs=len(pairs),raw_structures=len(selected),
        complete_states=len(states),full_geometry_pairs=sum(map(len,passing.values())),candidate_partner_groups=len(chosen),
        question_counts={c['pair_id']:len(c['questions']) for c in chosen},new_confirmed_families=0,
        family_gate_pending=bool(chosen),state_reasons=dict(Counter(r.get('reason','passed') for r in state_audit)),
        pair_reasons=dict(Counter(r.get('reason','passed') for r in log)))
    dump(OUT/'summary.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':run()
