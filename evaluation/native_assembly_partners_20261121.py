"""Test deposited biological assemblies from RCSB with exact constructs for both partners."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
import json
import re

import gemmi
from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, fetch, load, read_jsonl, sha256, write_jsonl
from evaluation import native_photosynthetic_assemblies_20261121 as photo
from evaluation import rcsb_discovery_queries_20261120 as api
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'native_assembly_partners_20261121'
EXP, OUT, RES = (ROOT/folder/NAME for folder in ('experiments','review','resources'))
native = photo.prior.native
census = photo.prior.pl.census
BASE_TAXA = [9606,9913,10090,10116,9031,9986,7955,4932,559292,83333,511145,224308]
TERMS = ['calmodulin','troponin','myosin','plastocyanin','ferredoxin','thioredoxin','phycocyanin','glycinin','vicilin','flavoprotein','glycine cleavage','pyruvate dehydrogenase']
NAMES = (photo.PIGMENTS+'|'+photo.OTHER+'|'+photo.green.METABOLISM
         +r'|calmodulin|troponin|myosin|flavoprotein|electron.transfer|rubredoxin|ferredoxin|reductase|dehydrogenase|regulatory light chain|essential light chain|light.chain kinase|calcineurin|phosphorylase|phosphatase|carbon.fix')


def term(attribute, operator, value):
    return dict(type='terminal',service='text',parameters=dict(attribute=attribute,operator=operator,value=value))


def search(name, roots, keywords=()):
    nodes = [term('rcsb_entity_source_organism.taxonomy_lineage.id','in',list(map(str,roots))),
             term('exptl.method','exact_match','X-RAY DIFFRACTION'),
             term('rcsb_entry_info.resolution_combined','less_or_equal',2.5),
             term('rcsb_entry_info.polymer_entity_count','equals',2), term('rcsb_entry_info.polymer_entity_count_protein','equals',2),
             term('rcsb_entry_info.polymer_monomer_count_minimum','greater_or_equal',20)]
    if keywords:
        nodes.append(dict(type='group',logical_operator='or',nodes=[term('rcsb_polymer_entity.pdbx_description','contains_words',word) for word in keywords]))
    query = dict(query=dict(type='group',logical_operator='and',nodes=nodes),return_type='polymer_entity',request_options=dict(return_all_hits=True))
    freeze(EXP/(name+'_query.json'),query)
    dest = RES/(name+'.json')
    if not dest.exists():
        url = 'https://search.rcsb.org/rcsbsearch/v2/query'
        data = api.fetch_json(url,dict(json=json.dumps(query,separators=(',',':'))))
        freeze(dest,data)
        freeze(dest.with_suffix('.source.json'),dict(url=url,query=query,sha256=sha256(dest)))
    receipt = load(dest.with_suffix('.source.json'))
    assert receipt['query']==query and sha256(dest)==receipt['sha256']
    data = load(dest)
    result = {r['identifier'].upper() for r in data.get('result_set',[])}
    assert len(result)==data.get('total_count',0)
    return result


def evaluated_pairs():
    files = set((ROOT/'experiments').glob('native*/candidate_pairs.json'))
    for filename in ('pair_audit.jsonl','pairs.jsonl','screen.jsonl'):
        files.update((ROOT/'review').glob('native*/'+filename))
    files = sorted(f for f in files if f.parent.name!=NAME)
    pairs = set()
    for file in files:
        for r in (load(file) if file.suffix=='.json' else read_jsonl(file)):
            if isinstance(r,list):
                assert len(r)==2 and all(isinstance(s,str) and len(s)==4 for s in r),file
                pairs.add(tuple(sorted(s.upper() for s in r)))
                continue
            for k,l in (('A','B'),('apo','holo'),('reference','other')):
                if all(isinstance(r.get(s),str) and len(r[s])==4 for s in (k,l)):
                    pairs.add(tuple(sorted((r[k].upper(),r[l].upper()))))
    return files,pairs


def run():
    files, known = evaluated_pairs()
    prior = load(photo.EXP/'protocol.json')
    oldpf = set(prior['prior_native_Pfam'])
    freeze(EXP/'protocol.json',dict(implementation=sha256(__file__), reference_protocol=sha256(photo.EXP/'protocol.json'),
        previously_screened={p.relative_to(ROOT).as_posix():sha256(p) for p in files}, old_families=sorted(oldpf),
        sources=['https://search.rcsb.org/rcsbsearch/v2/query','https://data.rcsb.org/graphql','https://files.rcsb.org/download/'],
        scope='Direct RCSB census of two-protein diffraction deposits from Viridiplantae and edible Spirulina, plus defined electron transfer, metabolic and muscle-regulatory proteins from listed model organisms. Both polymer entities must be eligible. Require clean canonical chemistry, a distinct UniProt for each partner, identical complete constructs between structures, nonoverlap with previous native Pfam, and a 2.5 Angstrom resolution limit. Deduplicate earlier pairs. Per exact construct take at most ten deposits by resolution and deterministic digest, independent of model answers. Check assembly 1 directly for a complete unique occupancy-one N/CA/C/O in every copy, <=2046 residues, equal assembly stoichiometry. Require a real cross-chain 7/9 Angstrom contact change, then verify distinct diffraction, CATH/Pfam and sequence homology before freezing model questions.'))
    green = search('plant_and_photopigment',[33090,118562])
    models = search('named_model_systems',BASE_TAXA,TERMS)
    ids = {s.split('_')[0] for s in green|models}
    print('NATIVE_RCSB',len(green),len(models),len(ids),flush=True)
    entries = census.entry_metadata(RES/'metadata',ids)
    assert set(entries)==ids
    audit=[]; groups=defaultdict(list); resol={}
    for pdb,entry in sorted(entries.items()):
        verdict = dict(pdb=pdb);audit.append(verdict)
        entities=entry['polymer_entities'] or []
        if len(entities)!=2 or any(e['entity_poly']['rcsb_entity_polymer_type']!='Protein' for e in entities):
            verdict['reason']='polymer_types';continue
        parts=[]
        for e in entities:
            ident=e['rcsb_polymer_entity_container_identifiers']
            org={v['ncbi_taxonomy_id'] for v in e['rcsb_entity_source_organism'] or []}
            eid=pdb+'_'+ident['entity_id']; desc=e['rcsb_polymer_entity']['pdbx_description'] or ''
            if not org or not (eid in green or org<=set(BASE_TAXA)) or not re.search(NAMES,desc,re.I) or re.search(photo.green.EXCLUDE,desc,re.I):
                verdict['reason']='source_or_function';break
            pf={p['rcsb_pfam_accession'] for p in e['pfams'] or []}
            if not pf or pf&oldpf:
                verdict['reason']='previous_or_unresolved_Pfam';break
            acc=ident['uniprot_ids'] or []
            seq=census.idx.parent.base.bank.sequence(e);chem=''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split())
            if len(acc)!=1 or not 20<=len(seq)<=2026 or not chem:
                verdict['reason']='unresolved_partner_construct';break
            parts.append((acc[0],seq,chem))
        if len(parts)!=2:continue
        if parts[0][0]==parts[1][0] or parts[0][1]==parts[1][1] or sum(len(p[1]) for p in parts)>2046:
            verdict['reason']='same_partner_or_length';continue
        vals=entry['rcsb_entry_info']['resolution_combined'] or []
        assert vals and min(vals)>0 and min(vals)<=2.5 and any(t['method']=='X-RAY DIFFRACTION' for t in entry['exptl'])
        resol[pdb]=min(vals);key=tuple(sorted(parts));groups[key].append(pdb);verdict['reason']='eligible_construct'
    write_jsonl(OUT/'entry_audit.jsonl',audit)
    records=[]
    for key,members in sorted(groups.items()):
        keep=sorted(members,key=lambda p:(resol[p],native.digest(p)))[:10]
        for a,b in combinations(sorted(keep),2):
            if (a,b) not in known:
                records.append(dict(A=a,B=b,system='native_'+'_'.join(v[0] for v in key),sequence_sha256=[native.digest(v[1]) for v in key]))
    freeze(EXP/'candidate_pairs.json',records)
    needed=sorted({r[s] for r in records for s in ('A','B')})
    select=dict(source_entries=len(ids), green_entities=len(green),named_model_entities=len(models),
        repeated_constructs=sum(len(v)>1 for v in groups.values()),new_pairs=len(records),raw_structures=len(needed),
        metadata_decisions=dict(Counter(r['reason'] for r in audit)))
    dump(OUT/'selection.json',select);print('NATIVE_ASSEMBLY_SELECTED',select,flush=True)
    states={};state_audit=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for pdb,path in zip(needed,pool.map(lambda p:fetch('https://files.rcsb.org/download/'+p+'.cif',RES/'structures'/(p+'.cif')),needed)):
            st=gemmi.read_structure(str(path));assert st.info['_entry.id'].upper()==pdb
            row=dict(pdb=pdb,file=path.relative_to(ROOT).as_posix(),sha256=sha256(path),passed=False);state_audit.append(row)
            try:
                assert all(set(e.full_sequence)<=set(geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                value=native.complete_state(path)
                assert len({c['sequence'] for c in value['chains']})==2,'biological_assembly_missing_partner'
                states[pdb]=value;row['passed']=True
            except (AssertionError,ValueError,KeyError,RuntimeError) as exc:row['reason']=str(exc)
    write_jsonl(OUT/'states.jsonl',state_audit);geo.read_cif=lru_cache(maxsize=4)(geo.read_cif)
    pair_audit=[]; eligible=defaultdict(list)
    for r in records:
        a,b=r['A'],r['B'];row=dict(r,changed=False);pair_audit.append(row)
        if a not in states or b not in states:
            row['reason']='native_input_ineligible';continue
        try:
            case=native.make_pair(dict(reference=a,name=r['system']),b,states[a],states[b])
            eligible[r['system']].append(case);row['changed']=True
        except (AssertionError,ValueError,KeyError,RuntimeError) as exc:row['reason']=str(exc)
    chosen=[min(cases,key=lambda c:native.digest(c['pair_id'])) for _,cases in sorted(eligible.items())]
    write_jsonl(OUT/'pair_audit.jsonl',pair_audit);write_jsonl(OUT/'pending_family_cases.jsonl',chosen)
    summary=dict(selection=select,complete_states=len(states), changed_structure_pairs=sum(map(len,eligible.values())),candidate_families=len(chosen),
        state_reasons=dict(Counter(r.get('reason','passed') for r in state_audit)),
        pair_reasons=dict(Counter(r.get('reason','changed') for r in pair_audit)),generated_answers=0)
    dump(OUT/'summary.json',summary);print('NATIVE_ASSEMBLY_RESULT',summary,flush=True)


if __name__=='__main__':
    run()
