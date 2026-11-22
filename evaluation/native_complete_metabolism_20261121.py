"""Check exact heteromers from zero-unmodeled-residue X-ray entries in registered source taxa."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
import json
import re

import gemmi
from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, fetch, load, sha256, write_jsonl
from evaluation import native_published_interfaces_20261121 as published
from evaluation.pocket_family_blind_20261115 import freeze


NAME = 'native_complete_metabolism_20261121'
EXP, OUT, RES = (ROOT / d / NAME for d in ('experiments', 'review', 'resources'))
base = published.base


def search(roots):
    criteria = [
        ('rcsb_entity_source_organism.taxonomy_lineage.id', 'in', list(map(str, sorted(roots)))),
        ('exptl.method', 'exact_match', 'X-RAY DIFFRACTION'),
        ('rcsb_entry_info.resolution_combined', 'less_or_equal', 2.5),
        ('rcsb_entry_info.polymer_entity_count', 'equals', 2),
        ('rcsb_entry_info.polymer_entity_count_protein', 'equals', 2),
        ('rcsb_entry_info.deposited_unmodeled_polymer_monomer_count', 'equals', 0),
        ('rcsb_entry_info.polymer_monomer_count_minimum', 'greater_or_equal', 20),
    ]
    query = dict(query=dict(type='group', logical_operator='and', nodes=[base.term(*x) for x in criteria]),
                 return_type='polymer_entity', request_options=dict(return_all_hits=True))
    freeze(EXP / 'query.json', query)
    path = RES / 'search.json'
    receipt = path.with_suffix('.source.json')
    if not path.is_file():
        url = 'https://search.rcsb.org/rcsbsearch/v2/query'
        reply = base.api.fetch_json(url, {'json': json.dumps(query, separators=(',', ':'))})
        freeze(path, reply)
        freeze(receipt, dict(query=query, url=url, sha256=sha256(path)))
    assert load(receipt)['query'] == query and load(receipt)['sha256'] == sha256(path)
    reply = load(path)
    ids = {r['identifier'].upper() for r in reply.get('result_set', [])}
    assert len(ids) == reply.get('total_count', 0)
    return ids


def partner(entry, pdb, entities_in_scope, previous_domains):
    ident = entry['rcsb_polymer_entity_container_identifiers']
    name = entry['rcsb_polymer_entity']['pdbx_description'] or ''
    if pdb+'_'+ident['entity_id'] not in entities_in_scope or not re.search(published.ALLOWED, name, re.I) or re.search(base.photo.green.EXCLUDE, name, re.I):
        return None, 'source_or_function'
    pfam = {r['rcsb_pfam_accession'] for r in entry['pfams'] or []}
    if not pfam or pfam & previous_domains:
        return None, 'previous_or_unresolved_Pfam'
    accessions = ident['uniprot_ids'] or []
    seq = base.census.idx.parent.base.bank.sequence(entry)
    chemistry = ''.join(entry['entity_poly']['pdbx_seq_one_letter_code'].split())
    if len(accessions) != 1 or not 20 <= len(seq) <= 2026 or not chemistry:
        return None, 'unresolved_partner_construct'
    return (accessions[0], seq, chemistry), None


def run():
    roots = published.TAXA | {33090, 118562} | set(map(int, load(published.enzymes.EXP/'source_taxa.json')['taxa']))
    old_domains = set(load(base.EXP / 'protocol.json')['old_families'])
    from unittest.mock import patch
    with patch.object(base, 'NAME', NAME):
        prior_files, previous = base.evaluated_pairs()
    freeze(EXP/'protocol.json', dict(search_roots=sorted(roots), old_Pfam=sorted(old_domains),
        allowed_functions=published.ALLOWED, excluded_functions=base.photo.green.EXCLUDE, implementation=sha256(__file__),
        previous_pairs={p.relative_to(ROOT).as_posix():sha256(p) for p in prior_files},
        selection='Both distinct annotated protein partners must originate in the listed taxa, have identical canonical and full deposited chemical constructs across the two states and no previous native-panel Pfam. Use zero deposited unmodeled residues as a discovery filter, then inspect assembly 1 for all missing or ambiguous atoms and actual total residual length. Include all newly identified pairs from up to ten deposits per construct, ordered by resolution and existing stable hash. Apply the registered contact-change rule, independently compare diffraction and partner families before creating questions.'))
    entities = search(roots)
    ids = {x.split('_')[0] for x in entities}
    print('COMPLETE_NATIVE_SOURCE', len(entities), len(ids), flush=True)
    entries = base.census.entry_metadata(RES/'metadata', ids)
    groups, audit = defaultdict(list), []
    for pdb in sorted(ids):
        row = dict(pdb=pdb)
        audit.append(row)
        e = entries.get(pdb)
        if not e:
            row['reason'] = 'source_unavailable'
            continue
        partners = e['polymer_entities'] or []
        assert len(partners) == 2 and all(t['entity_poly']['rcsb_entity_polymer_type']=='Protein' for t in partners)
        resolutions = e['rcsb_entry_info']['resolution_combined'] or []
        assert resolutions and min(resolutions) <= 2.5 and any(t['method']=='X-RAY DIFFRACTION' for t in e['exptl'])
        result = [partner(t, pdb, entities, old_domains) for t in partners]
        exclusions = [reason for value, reason in result if reason]
        if exclusions:
            row['reason'] = exclusions[0]
            continue
        a, b = sorted(v for v, reason in result)
        if a[0] == b[0] or a[1] == b[1] or len(a[1])+len(b[1]) > 2046:
            row['reason'] = 'same_partner_or_length'
            continue
        groups[a,b].append((min(resolutions), base.native.digest(pdb), pdb))
        row['reason'] = 'eligible_construct'
    write_jsonl(OUT/'entries.jsonl', audit)
    records = []
    for (a,b), vals in sorted(groups.items()):
        for pa,pb in combinations(sorted(v[2] for v in sorted(vals)[:10]),2):
            if (pa,pb) not in previous:
                records.append(dict(A=pa,B=pb,system='native_'+a[0]+'_'+b[0],
                    sequence_sha256=[base.native.digest(s[1]) for s in (a,b)]))
    freeze(EXP/'candidate_pairs.json',records)
    needed=sorted({r[k] for r in records for k in ('A','B')})
    states, state_log = {}, []
    with ThreadPoolExecutor(max_workers=3) as workers:
        paths=workers.map(lambda p:fetch('https://files.rcsb.org/download/'+p+'.cif',RES/'structures'/(p+'.cif')),needed)
        for pdb,path in zip(needed,paths):
            st=gemmi.read_structure(str(path))
            assert st.info['_entry.id'].upper()==pdb
            row=dict(pdb=pdb,file=path.relative_to(ROOT).as_posix(),sha256=sha256(path),passed=False)
            state_log.append(row)
            try:
                assert all(set(e.full_sequence)<=set(geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                state=base.native.complete_state(path)
                assert len({c['sequence'] for c in state['chains']})==2,'assembly_missing_partner'
                states[pdb]=state
                row['passed']=True
            except (ValueError,AssertionError,KeyError,RuntimeError) as exc:
                row['reason']=str(exc)
    write_jsonl(OUT/'states.jsonl',state_log)
    geo.read_cif=lru_cache(maxsize=4)(geo.read_cif)
    tested, eligible=[],defaultdict(list)
    for record in records:
        a,b=record['A'],record['B']
        row=dict(record,changed=False)
        tested.append(row)
        if a not in states or b not in states:
            row['reason']='native_state_ineligible'
            continue
        try:
            case=base.native.make_pair(dict(reference=a,name=record['system']),b,states[a],states[b])
            eligible[record['system']].append(case)
            row.update(changed=True,questions=len(case['questions']))
        except (ValueError,AssertionError,KeyError,RuntimeError) as exc:
            row['reason']=str(exc)
    write_jsonl(OUT/'pair_audit.jsonl',tested)
    chosen=[min(cases,key=lambda c:base.native.digest(c['pair_id'])) for _,cases in sorted(eligible.items())]
    write_jsonl(OUT/'pending_family_cases.jsonl',chosen)
    result=dict(source_entities=len(entities),source_entries=len(ids),repeated_constructs=sum(len(m)>1 for m in groups.values()),
        registered_pairs=len(records),raw_structures=len(needed),complete_states=len(states),changed_pairs=sum(map(len,eligible.values())),
        candidate_families=len(chosen),entry_reasons=dict(Counter(r['reason'] for r in audit)),
        state_reasons=dict(Counter(r.get('reason','passed') for r in state_log)),
        pair_reasons=dict(Counter(r.get('reason','changed') for r in tested)))
    dump(OUT/'summary.json',result)
    print('COMPLETE_NATIVE_MEASURED',result,flush=True)


if __name__=='__main__':
    run()
