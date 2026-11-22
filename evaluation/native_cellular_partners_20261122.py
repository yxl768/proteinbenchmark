"""Search matched biological assemblies of ordinary named cellular and digestive protein partners."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
import re
from unittest.mock import patch

import gemmi
from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT,dump,fetch,load,sha256,write_jsonl
from evaluation import native_complete_metabolism_20261121 as census
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_cellular_partners_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
base=census.base
TAXA={9606,9913,10090,10116,9031,9986,7955,4932,559292,3702,4577,7227,6239,9823,9796}
NAMES=(r'centromere protein [XS]\b|FKBP12.rapamycin|FK506.binding protein|peptidyl.prolyl|serine.threonine.protein kinase mTOR|'
       r'pancreatic trypsin inhibitor|cationic trypsin|small conductance calcium.activated potassium channel|calmodulin|glucosidase')


def key(e):
    i=e['rcsb_polymer_entity_container_identifiers']
    return tuple(i['uniprot_ids'] or []),base.census.idx.parent.base.bank.sequence(e),''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split())


def run():
    source=census.RES/'search.json'
    with patch.object(base,'NAME',NAME):
        old_files,old_pairs=base.evaluated_pairs()
    old_pf=set(load(base.EXP/'protocol.json')['old_families'])
    freeze(EXP/'protocol.json',dict(implementation=sha256(__file__),source_sha256=sha256(source),eligible_functions=NAMES,taxa=sorted(TAXA),
        old_pairs={p.relative_to(ROOT).as_posix():sha256(p) for p in old_files},old_native_Pfam=sorted(old_pf),
        scope='Metadata-only exploration identified named eukaryotic cellular, digestive-regulation and nutrient-processing complexes omitted by earlier descriptive-name filters. Start with all matching repeated exact constructs in the existing 1188 high-completeness deposits. Before testing their geometry, register both accessions and examine the entire RCSB intersection for each pair, including entries without the zero-unmodeled metadata flag. Require equal deposited canonical and chemical constructs within each physical pair, two distinct natural protein partners, X-ray <=2.5 A, default native length, every occupied N/CA/C/O in every copy, and the same registered gain/loss rule. Expansion is exploratory, does not enlarge independent denominators before family and diffraction checks.'))
    ids={x['identifier'].upper().split('_')[0] for x in load(source)['result_set']}
    snapshot=base.census.entry_metadata(census.RES/'metadata',ids)
    def include(t):
        src={s['ncbi_taxonomy_id'] for s in t['rcsb_entity_source_organism'] or []}
        pfam={p['rcsb_pfam_accession'] for p in t['pfams'] or []}
        name=t['rcsb_polymer_entity']['pdbx_description'] or ''
        return src and src<=TAXA and re.search(NAMES,name,re.I) and not re.search(base.photo.green.EXCLUDE,name,re.I) and pfam and not pfam&old_pf
    def proteins(e):
        vals=e['polymer_entities'] or []
        if len(vals)!=2 or not all(t['entity_poly']['rcsb_entity_polymer_type']=='Protein' and include(t) for t in vals):return None
        keys=tuple(sorted(key(t) for t in vals))
        if not all(len(v[0])==1 and 20<=len(v[1])<=2026 for v in keys) or keys[0][0]==keys[1][0] or keys[0][1]==keys[1][1]:return None
        return keys
    repeated=defaultdict(list)
    for pdb,e in snapshot.items():
        k=proteins(e)
        if k:repeated[k].append(pdb)
    systems={tuple(v[0][0] for v in k) for k,mem in repeated.items() if len(mem)>1}
    freeze(EXP/'selected_systems.json',[list(s) for s in sorted(systems)])
    accessions=sorted({v for s in systems for v in s})
    with ThreadPoolExecutor(max_workers=3) as workers:
        sr=dict(zip(accessions,workers.map(lambda a:sorted(base.api.search_accession(RES/'accession',a)),accessions)))
    members={s:sorted(set.intersection(*(set(sr[a]) for a in s))) for s in systems}
    freeze(EXP/'all_shared_deposits.json',{'_'.join(s):v for s,v in sorted(members.items())})
    unique=set().union(*map(set,members.values()))
    entries=base.census.entry_metadata(RES/'metadata',unique)
    groups=defaultdict(set);entry_audit=[]
    for pdb in sorted(unique):
        e=entries.get(pdb);row=dict(pdb=pdb);entry_audit.append(row)
        if not e:row['reason']='missing_entry';continue
        res=e['rcsb_entry_info']['resolution_combined'] or []
        if not res or min(res)>2.5 or not any(v['method']=='X-RAY DIFFRACTION' for v in e['exptl']):row['reason']='method_or_resolution';continue
        k=proteins(e)
        if not k or tuple(v[0][0] for v in k) not in systems:row['reason']='different_or_additional_partners';continue
        if sum(len(v[1]) for v in k)>2046:row['reason']='length';continue
        groups[k].add(pdb);row['reason']='exact_partner_composition'
    write_jsonl(OUT/'entry_audit.jsonl',entry_audit)
    pairs=[dict(A=a,B=b,system='native_'+'_'.join(v[0][0] for v in k)) for k,vs in sorted(groups.items())
        for a,b in combinations(sorted(vs),2) if (a,b) not in old_pairs]
    freeze(EXP/'candidate_pairs.json',pairs)
    necessary=sorted({r[k] for r in pairs for k in ('A','B')})
    states={};state_log=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        files=pool.map(lambda p:fetch('https://files.rcsb.org/download/'+p+'.cif',RES/'structures'/(p+'.cif')),necessary)
        for pdb,path in zip(necessary,files):
            row=dict(pdb=pdb,file=path.relative_to(ROOT).as_posix(),sha256=sha256(path),passed=False);state_log.append(row)
            try:
                st=gemmi.read_structure(str(path));assert st.info['_entry.id'].upper()==pdb
                assert all(set(t.full_sequence)<=set(geo.SIDE) for t in st.entities if t.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                obj=base.native.complete_state(path)
                assert len({c['sequence'] for c in obj['chains']})==2,'missing_biological_partner'
                states[pdb]=obj;row['passed']=True
            except (AssertionError,KeyError,RuntimeError,ValueError) as e:row['reason']=str(e)
    write_jsonl(OUT/'states.jsonl',state_log)
    geo.read_cif=lru_cache(maxsize=4)(geo.read_cif)
    audit=[];cases=[]
    for r in pairs:
        a,b=r['A'],r['B'];row=dict(r,changed=False);audit.append(row)
        if a not in states or b not in states:row['reason']='native_state_ineligible';continue
        try:
            case=base.native.make_pair(dict(reference=a,name=r['system']),b,states[a],states[b])
            row.update(changed=True,questions=len(case['questions']));cases.append(case)
        except (ValueError,AssertionError,RuntimeError,KeyError) as e:row['reason']=str(e)
    write_jsonl(OUT/'pair_audit.jsonl',audit);write_jsonl(OUT/'pending_family_cases.jsonl',cases)
    summary=dict(source_seed_entries=len(ids),systems=[list(s) for s in sorted(systems)],shared_entries=len(unique),new_exact_construct_pairs=len(pairs),
        raw_structures=len(necessary),complete_states=len(states),complete_state_pairs=sum(r['A'] in states and r['B'] in states for r in pairs),
        changed_pairs=len(cases),changed_systems=sorted({c['group'] for c in cases}),state_reasons=dict(Counter(r.get('reason','passed') for r in state_log)),
        pair_reasons=dict(Counter(r.get('reason','changed') for r in audit)))
    dump(OUT/'summary.json',summary)
    print('CELLULAR_SYSTEMS',summary,flush=True)


if __name__=='__main__':run()
