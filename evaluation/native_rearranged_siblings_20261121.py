"""Test complete experimental assemblies for every paired deposition of the three observed systems."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations

import gemmi
from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT,dump,fetch,load,read_jsonl,sha256,write_jsonl
from evaluation import native_published_interfaces_20261121 as published
from evaluation import native_partial_geometry_20261121 as observed
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_rearranged_siblings_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
base=published.base


def run():
    source=observed.OUT/'pair_geometry.jsonl'
    groups=sorted({r['system'] for r in read_jsonl(source) if r['changed']})
    deposits={s:s.split('_')[1:] for s in groups}
    assert all(len(u)==2 for u in deposits.values())
    freeze(EXP/'protocol.json',dict(source_sha256=sha256(source),systems=deposits,implementation_sha256=sha256(__file__),
        scope='All current RCSB entries containing both identified natural protein accessions. Per system require exactly two canonical protein partners, X-ray resolution <=2.5 A and equal complete chemical plus canonical constructs across paired entries, same biological assembly 1 stoichiometry. Check strict model-native atom availability for each deposition, then test every eligible exact-construct pair for true 7/9 A change. Take no subsample or hand-picked state. Existing raw pairs are flagged and are never counted twice.'))
    units=sorted({a for members in deposits.values() for a in members})
    with ThreadPoolExecutor(max_workers=3) as workers:
        accession=dict(zip(units,workers.map(lambda u:sorted(base.api.search_accession(RES/'accessions',u)),units)))
    shared={s:sorted(set.intersection(*(set(accession[u]) for u in us))) for s,us in deposits.items()}
    freeze(EXP/'source_entries.json',dict(accession=accession,shared=shared))
    ids=set().union(*map(set,shared.values()))
    entries=base.census.entry_metadata(RES/'metadata',ids)
    paths={r['pdb']:ROOT/r['path'] for r in read_jsonl(observed.OUT/'observed_atoms.jsonl')}
    log=[];states={};constructs=defaultdict(list)
    for system,pdbs in shared.items():
        for pdb in pdbs:
            row=dict(pdb=pdb,system=system,passed=False)
            log.append(row);e=entries.get(pdb)
            if not e:row['reason']='absent';continue
            partners=e['polymer_entities'] or []
            resolution=e['rcsb_entry_info']['resolution_combined'] or []
            if not resolution or min(resolution)>2.5 or not any(r['method']=='X-RAY DIFFRACTION' for r in e['exptl']):
                row['reason']='method_or_resolution';continue
            if len(partners)!=2 or any(r['entity_poly']['rcsb_entity_polymer_type']!='Protein' for r in partners):
                row['reason']='additional_or_missing_partners';continue
            chemistry=tuple(sorted((tuple(sorted(v['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])),base.census.idx.parent.base.bank.sequence(v),
                ''.join(v['entity_poly']['pdbx_seq_one_letter_code'].split())) for v in partners))
            if {v[0] for v in chemistry}!={(u,) for u in deposits[system]}:
                row['reason']='not_two_exact_accessions';continue
            constructs[system,chemistry].append(pdb)
            path=paths.get(pdb)
            if path is None:path=fetch('https://files.rcsb.org/download/'+pdb+'.cif',RES/'structures'/(pdb+'.cif'))
            row.update(file=path.relative_to(ROOT).as_posix(),sha256=sha256(path))
            try:
                st=gemmi.read_structure(str(path))
                assert st.info['_entry.id'].upper()==pdb
                assert all(set(e.full_sequence)<=set(geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                obj=base.native.complete_state(path)
                assert {c['sequence'] for c in obj['chains']}=={c[1] for c in chemistry},'missing_assembly_partner'
                states[pdb]=obj;row['passed']=True
            except (KeyError,ValueError,RuntimeError,AssertionError) as err:
                row['reason']=str(err)
    write_jsonl(OUT/'state_audit.jsonl',log)
    previous={tuple(sorted((r['A'],r['B']))) for r in read_jsonl(source)}
    rows=[];cases=[]
    geo.read_cif=lru_cache(maxsize=4)(geo.read_cif)
    for (system,chem),members in sorted(constructs.items()):
        for a,b in combinations(sorted(members),2):
            row=dict(A=a,B=b,system=system,prior_observed=(a,b) in previous,changed=False)
            rows.append(row)
            if a not in states or b not in states:
                row['reason']='full_native_state_ineligible';continue
            try:
                case=base.native.make_pair(dict(name=system,reference=a),b,states[a],states[b])
                cases.append(case);row.update(changed=True,questions=len(case['questions']))
            except (KeyError,ValueError,AssertionError,RuntimeError) as err:
                row['reason']=str(err)
    write_jsonl(OUT/'pair_audit.jsonl',rows)
    write_jsonl(OUT/'pending_family_cases.jsonl',cases)
    result=dict(shared_source_entries={k:len(v) for k,v in shared.items()},source_entries=len(ids),exact_construct_pairs=len(rows),
        raw_structures=sum('sha256' in r for r in log),complete_states=len(states),fully_observed_pairs=sum(r['A'] in states and r['B'] in states for r in rows),
        eligible_changed_pairs=len(cases),rearranged_systems=sorted({c['group'] for c in cases}),state_reasons=dict(Counter(r.get('reason','passed') for r in log)))
    dump(OUT/'summary.json',result)
    print('REARRANGEMENT_SIBLINGS',result,flush=True)


if __name__=='__main__':
    run()
