"""Find two-state complete heteromers for additional native LLM interface questions."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations,product
import json
from pathlib import Path
import gemmi

from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from conformation_grounding import release_task_recompute as geo
from evaluation import rcsb_discovery_queries_20261120 as api
from evaluation import strict_family_search_20261120 as base
from evaluation.native_family_expansion_20261115 import complete_state,digest
from evaluation.native_heterocomplexes_20261110 import make_pair
from evaluation.md_reaudit_pockets_20261114 import fetch,TAXA
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_new_complexes_20261120'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
SEEDS={'2PTC':'bovine_trypsin_BPTI','4ONN':'human_Ubc13_Mms2','5BXQ':'Ran_NTF2',
       '1CDL':'calmodulin_partner','1GAQ':'maize_ferredoxin_FNR'}
SCOPE=TAXA|{4577,559292,83333,511145}


def run():
    freeze(EXP/'protocol.json',dict(seeds=SEEDS,selection='Five published natural protein-interaction systems chosen for additional diagnostic coverage. Search all deposited entries sharing the two anchor protein accession groups. Only exact chemical and canonical sequence pairs in two distinct partner groups, two or more entries, and all partners from the registered organisms. Check every resulting state and pair against the original biological-assembly/occupancy/backbone/geometry criteria. Exclude previously tested native pairs. No model outputs or gold used for sampling.',
        geometry='Assembly 1, two different protein sequences with distinct accessions, exact full constructs and stoichiometry in both states. Max12 chains /2046 residues, unique full occupancy N/CA/C/O for every deposited residue, no reconstruction. Original 7/9 A margin and independent mmCIF coordinate check. One SHA-first qualifying pair per biological complex before native-panel family audit.',
        model_scope='Family independence must be checked for every protein partner before any claim about additional independent families. All native results remain diagnostic unless the wider benchmark has also been held out.',
        source_method_sha256=sha256(api.__file__),implementation_sha256=sha256(__file__),geometry_sha256=sha256(ROOT/'evaluation/native_heterocomplexes_20261110.py'),
        full_state_sha256=sha256(ROOT/'evaluation/native_family_expansion_20261115.py'),taxa=sorted(SCOPE)))
    seed_entries=api.entries(RES/'metadata',sorted(SEEDS))
    source_sets={}; index={}
    for entry in seed_entries:
        pdb=entry['rcsb_id']; groups=defaultdict(set)
        for e in entry['polymer_entities'] or []:
            if e['entity_poly']['rcsb_entity_polymer_type']=='Protein':
                groups[base.bank.sequence(e)].update(e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])
        groups=[sorted(ids) for ids in groups.values() if ids]
        hit=set()
        for g1,g2 in combinations(groups,2):
            if set(g1)&set(g2):continue
            for u in g1+g2:
                if u not in index:index[u]=api.search_accession(RES/'accessions',u)
            hit.update(set.union(*(index[u] for u in g1))&set.union(*(index[u] for u in g2)))
        source_sets[pdb]=dict(accession_groups=groups,shared=sorted(hit))
    freeze(EXP/'source_intersection.json',source_sets)
    ids=sorted({p for s in source_sets.values() for p in s['shared']})
    entries={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for chunk in pool.map(lambda batch:api.entries(RES/'metadata',batch),[ids[i:i+18] for i in range(0,len(ids),18)]):
            entries.update((e['rcsb_id'],e) for e in chunk)
    known=set()
    for n,keys in [('native_pool_extension_20261117/screen.jsonl',('apo','holo')),('native_family_expansion_20261115/screen.jsonl',('apo','holo')),
        ('native_heteromer_recombine_20261117/pair_audit.jsonl',('A','B')),('native_distinct_partners_20261117/pair_audit.jsonl',('A','B')),
        ('native_cdk2_exact_partners_20261117/pair_audit.jsonl',('A','B'))]:
        for row in read_jsonl(ROOT/'review'/n):
            if all(k in row for k in keys):known.add(tuple(sorted(row[k] for k in keys)))
    old_seqs={c['sequence'] for n in ['native_family_expansion_20261115/selected_cases_pending_family_audit.jsonl','remaining_tasks_20261110/heteromers/selected_cases.jsonl',
                'native_pool_extension_20261117/eligible_cases.jsonl','native_cdk2_exact_partners_20261117/eligible_cases.jsonl'] for r in read_jsonl(ROOT/'review'/n) for st in r['states'].values() for c in st['chains']}
    meta=[];candidate=[]
    for seed,source in sorted(source_sets.items()):
        groups=defaultdict(list)
        for pdb in source['shared']:
            why='eligible'
            entry=entries.get(pdb)
            vals={}
            if not entry:why='missing_metadata'
            else:
                for e in entry['polymer_entities'] or []:
                    if e['entity_poly']['rcsb_entity_polymer_type']!='Protein':why='nonprotein_partner';break
                    seq=base.bank.sequence(e); chemically=''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split())
                    accession=set(e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])
                    tax={o['ncbi_taxonomy_id'] for o in e.get('rcsb_entity_source_organism') or []}
                    if not accession or not tax or not tax<=SCOPE:why='unresolved_or_out_of_scope_partner';break
                    if seq in old_seqs:why='previous_native_partner_sequence';break
                    if len(seq)<20:why='short_polymer';break
                    vals.setdefault((seq,chemically),set()).update(accession)
                if why=='eligible':
                    if len(vals)!=2 or not set.isdisjoint(*vals.values()):why='not_two_distinct_partner_types'
                    elif sum(len(s[0]) for s in vals)>2046:why='length_limit'
                    else:groups[tuple(sorted(vals))].append(pdb)
            meta.append(dict(seed=seed,pdb=pdb,decision=why))
        for ss,pdbs in groups.items():
            for a,b in combinations(sorted(set(pdbs)),2):
                if (a,b) not in known:candidate.append(dict(seed=seed,A=a,B=b,constructs=[digest(s[1]) for s in ss]))
    candidate.sort(key=lambda r:(r['seed'],r['A'],r['B']))
    freeze(EXP/'candidate_pairs.json',candidate);write_jsonl(OUT/'metadata_gate.jsonl',meta)
    pdbs=sorted({r[k] for r in candidate for k in ('A','B')});states={};state_audit=[]
    geo.read_cif=lru_cache(maxsize=6)(geo.read_cif)
    def deposited(pdb):
        common=base.original.RAW/(pdb+'.cif')
        path=common if common.is_file() else RES/'structures'/(pdb+'.cif')
        if not path.exists():fetch('https://files.rcsb.org/download/'+pdb+'.cif',path)
        return pdb,path
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pdb,path in pool.map(deposited,pdbs):
            row=dict(pdb=pdb,path=path.relative_to(ROOT).as_posix(),sha256=sha256(path),eligible=False)
            state_audit.append(row)
            try:
                st=gemmi.read_structure(str(path))
                assert st.info['_entry.id'].upper()==pdb
                assert all(set(e.full_sequence)<=set(geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                states[pdb]=complete_state(path);row['eligible']=True
            except (AssertionError,ValueError,KeyError,RuntimeError) as exc:row['reason']=str(exc)
    write_jsonl(OUT/'state_audit.jsonl',state_audit)
    log=[];passed=defaultdict(list)
    for r in candidate:
        a,b=r['A'],r['B'];item=dict(r,eligible=False);log.append(item)
        if a not in states or b not in states:item['reason']='state_gate';continue
        try:
            case=make_pair(dict(name=SEEDS[r['seed']],reference=a),b,states[a],states[b])
            item.update(eligible=True,question_count=len(case['questions']));passed[r['seed']].append(case)
        except (ValueError,AssertionError,KeyError) as exc:item['reason']=str(exc)
    write_jsonl(OUT/'pair_audit.jsonl',log)
    chosen=[min(cc,key=lambda case:digest(case['pair_id'])) for _,cc in sorted(passed.items())]
    write_jsonl(OUT/'pending_family_cases.jsonl',chosen)
    report=dict(source_anchors=len(SEEDS),shared_deposits=len(ids),missing_metadata=sorted(set(ids)-entries.keys()),
        unseen_exact_construct_pairs=len(candidate),structures_checked=len(pdbs),complete_structures=len(states),
        qualified_geometry_pairs=sum(map(len,passed.values())),candidate_complex_families=len(chosen),
        by_anchor={seed:dict(source_entries=len(source_sets[seed]['shared']),geometry_pairs=len(passed.get(seed,[]))) for seed in SEEDS},
        state_reasons=dict(Counter(r.get('reason','passed') for r in state_audit)),pair_reasons=dict(Counter(r.get('reason','passed') for r in log)),
        new_confirmed_families=0,model_outputs=0)
    dump(OUT/'summary.json',report);print('NATIVE_DISCOVERY',json.dumps(report),flush=True)


if __name__=='__main__':run()
