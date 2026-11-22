"""Apply the same isolation and geometry checks to the entire unscored metadata remainder."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation import cryptobank_pocket_screen_20261117 as initial
from evaluation import pocket_family_blind_20261115 as family
from evaluation import pocket_blind_geometry_20261115 as geometry
from evaluation import md_reaudit_pockets_20261114 as original

EXP=ROOT/'experiments/cryptobank_remainder_20261117'
OUT=ROOT/'review/cryptobank_remainder_20261117'

def compute(spec):
    geometry.EXP=EXP;geometry.OUT=OUT
    return geometry.compute(spec)

def main():
    source_pool = initial.OUT/'eligible_metadata_pool.jsonl'
    old_candidates = initial.EXP/'candidates.json'
    used={r['physical_sampling_sha256'] for r in load(old_candidates)}
    rows=[r for r in read_jsonl(source_pool) if r['physical_sampling_sha256'] not in used]
    assert len(rows)+len(used)==len(read_jsonl(source_pool))
    parent=load(initial.EXP/'protocol.json')
    family.freeze(EXP/'protocol.json',dict(parent_protocol_sha256=sha256(initial.EXP/'protocol.json'),
        full_pool_sha256=sha256(source_pool),first_sample_sha256=sha256(old_candidates),remaining=len(rows),
        selection='Every remaining distinct specification in the archived source/metadata intersection, SHA order. No cap or stop on a positive. First sample remains separate. No model outputs used.',
        resource_limits=parent['resource_limits'],strict_screen_sha256=parent['strict_screen_sha256']))
    family.freeze(EXP/'candidates.json',rows)
    for name in ['exclusion_registry.json','excluded_sequences.fasta']:
        dest=EXP/name;raw=(initial.EXP/name).read_bytes()
        if dest.exists():assert dest.read_bytes()==raw
        else:dest.write_bytes(raw)
    initial_source=initial.EXP
    family.EXP=geometry.EXP=initial.EXP=EXP
    family.OUT=geometry.OUT=initial.OUT=OUT
    family.family_audit();geometry.qualify()
    specs=initial.partner_check(load(EXP/'qualified_candidates.json'),initial.metadata()[0])
    assert sha256(ROOT/'evaluation/crossfamily_pockets_20261110.py')==parent['strict_screen_sha256']
    def get(pdb):
        try:original.fetch('https://files.rcsb.org/download/'+pdb+'.cif',original.RAW/(pdb+'.cif'));return None
        except Exception as exc:return dict(pdb=pdb,error=str(exc))
    ids=sorted({s[k] for s in specs for k in ('apo','holo')})
    with ThreadPoolExecutor(max_workers=4) as pool:errors=[v for v in pool.map(get,ids) if v]
    records=[];measures=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,result in enumerate(pool.map(compute,specs,chunksize=1),1):
            r=result['row'];r['source']='Experimental PDB pair selected using CryptoBank 19099155';records.append(r)
            measures.extend(dict(m,candidate_id=r['candidate']['physical_sampling_sha256']) for m in result['measurements'])
            if i%50==0:print('GEOMETRY',i,'/',len(specs),flush=True)
    positive=[r for r in records if r['classification']!='evidence_insufficient']
    write_jsonl(OUT/'geometry_cases.jsonl',records);write_jsonl(OUT/'geometry_sensitivity.jsonl',measures)
    summary=dict(source_specifications=len(rows),unique_input_PDB_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in rows}),
        geometry_complete=len(records)==len(specs),fully_qualified_specs=len(specs),
        domain_sets=sorted({s['conservative_family'] for s in specs}),positive_specs=len(positive),positive_domain_sets=sorted({r['candidate']['conservative_family'] for r in positive}),
        classifications=dict(Counter(r['classification'] for r in records)),reasons=dict(Counter(r.get('reason','measured') for r in records)),sensitivity_measurements=len(measures),download_failures=errors,model_generations=0)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
