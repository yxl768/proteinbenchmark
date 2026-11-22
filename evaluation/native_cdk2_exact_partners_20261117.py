"""Seek an independent complete CDK2/cyclin A state for the deposited 1FVV reference."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from urllib.parse import urlencode

import gemmi
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding import release_task_recompute as geo
from evaluation import md_reaudit_pockets_20261114 as rcsb
from evaluation.cryptobank_pocket_screen_20261117 import sequence
from evaluation.native_family_expansion_20261115 import complete_state, digest
from evaluation.native_heterocomplexes_20261110 import make_pair
from evaluation.pocket_family_blind_20261115 import freeze

EXP=ROOT/'experiments/native_cdk2_exact_partners_20261117'
OUT=ROOT/'review/native_cdk2_exact_partners_20261117'
RES=ROOT/'resources/native_cdk2_exact_partners_20261117'

def run():
    previous=ROOT/'review/native_distinct_partners_20261117'
    ref_record=load(previous/'state_audit.json')['1FVV']
    ref_path=ROOT/ref_record['path']
    assert sha256(ref_path)==ref_record['sha256'] and ref_record['passed']
    ref=complete_state(ref_path)
    seqs={c['sequence'] for c in ref['chains']}
    assert len(seqs)==2
    freeze(EXP/'protocol.json',dict(reference='1FVV',source_sha256=sha256(ref_path),
        selection='Adaptive extension of the only complete new distinct-partner construct in the preceding RCSB screen. Query both reference protein sequences at identity 1.0, intersect entry sets, verify exact full sequences, both actual UniProt partners and taxa in both states. Include every exact construct with two protein types. No ranking by model results.',
        geometry='Assembly 1, complete unmodified canonical backbone and unique full occupancy 1, exact composition and stoichiometry, interface change with original 7/9 Angstrom margin. All unresolved and excluded rows retained.',
        independence='An eligible pair still needs panel-relative homology and source-domain checks before native QA.',previous_screen=sha256(previous/'pair_audit.jsonl')))
    found=[]
    for seq in sorted(seqs):
        body=dict(query=dict(type='terminal',service='sequence',parameters=dict(evalue_cutoff=.1,identity_cutoff=1.0,sequence_type='protein',value=seq)),return_type='polymer_entity',request_options=dict(return_all_hits=True))
        p=RES/(digest(seq)+'.json')
        rcsb.fetch('https://search.rcsb.org/rcsbsearch/v2/query?'+urlencode({'json':json.dumps(body)}),p)
        found.append({r['identifier'].split('_')[0] for r in load(p)['result_set']})
    shared=sorted(set.intersection(*found))
    assert '1FVV' in shared
    freeze(EXP/'intersection.json',shared)
    rcsb.RES=RES
    batches=[shared[i:i+25] for i in range(0,len(shared),25)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries={e['rcsb_id']:e for batch in pool.map(rcsb.metadata_batch,batches) for e in batch if e}
    source_partners=sorted((sequence(e),sorted(e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])) for e in entries['1FVV']['polymer_entities'])
    def matching(e):
        proteins=e['polymer_entities'] or []
        if any(p['entity_poly']['rcsb_entity_polymer_type']!='Protein' for p in proteins):return False
        if not all((tax:={x['ncbi_taxonomy_id'] for x in p.get('rcsb_entity_source_organism') or []}) and tax<=rcsb.TAXA for p in proteins):return False
        return sorted((sequence(p),sorted(p['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])) for p in proteins)==source_partners
    known={r['B'] if r['A']=='1FVV' else r['A'] for r in read_jsonl(previous/'pair_audit.jsonl') if '1FVV' in [r['A'],r['B']]}
    ids=sorted(k for k,e in entries.items() if k!='1FVV' and k not in known and matching(e))
    freeze(EXP/'exact_constructs.json',ids)
    print('INTERSECTION',len(shared),'EXACT_NEW',len(ids),flush=True)
    cache={}
    for p in (ROOT/'resources').rglob('*.cif'):
        if p.stem.upper() in ids:cache.setdefault(p.stem.upper(),p)
    def deposited(pdb):
        path=cache.get(pdb,RES/'structures'/(pdb+'.cif'))
        if not path.exists():rcsb.fetch('https://files.rcsb.org/download/'+pdb+'.cif',path)
        return pdb,path
    geo.read_cif=lru_cache(maxsize=2)(geo.read_cif)
    rows=[];cases=[];full=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pdb,path in pool.map(deposited,ids):
            row=dict(A='1FVV',B=pdb,source=path.relative_to(ROOT).as_posix(),sha256=sha256(path));rows.append(row)
            try:
                st=gemmi.read_structure(str(path))
                assert st.info['_entry.id'].upper()==pdb,'wrong_deposit'
                assert all(set(e.full_sequence)<=set(geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                state=complete_state(path)
                assert Counter(c['sequence'] for c in state['chains'])==Counter(c['sequence'] for c in ref['chains']),'stoichiometry_differs'
                full.append(pdb)
                case=make_pair(dict(reference='1FVV',name='CDK2_cyclin_A'),pdb,ref,state)
                row.update(status='eligible',questions=len(case['questions']));cases.append(case)
            except (AssertionError,ValueError,KeyError) as exc:row.update(status='excluded',reason=str(exc))
    write_jsonl(OUT/'pair_audit.jsonl',rows);write_jsonl(OUT/'eligible_cases.jsonl',cases)
    missing=sorted(set(shared)-entries.keys())
    summary=dict(reference='1FVV',individual_search_hits=list(map(len,found)),intersection=len(shared),missing_metadata=missing,
        exact_unused_constructs=len(ids),full_backbone_same_assembly=full,passed_pairs=len(cases),reasons=dict(Counter(r.get('reason','passed') for r in rows)),model_calls=0)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':run()
