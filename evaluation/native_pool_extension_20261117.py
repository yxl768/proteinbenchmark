"""Screen every unused pair from two archived benign-source pools, without model selection."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import gemmi
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation.native_family_expansion_20261115 import complete_state,homomer_pair,digest
from evaluation.native_heterocomplexes_20261110 import make_pair
from evaluation.md_reaudit_pockets_20261114 import fetch,TAXA
from evaluation.pocket_family_blind_20261115 import freeze
from conformation_grounding import release_task_recompute as geo

EXP=ROOT/'experiments/native_pool_extension_20261117'
OUT=ROOT/'review/native_pool_extension_20261117'
RAW=ROOT/'resources/native_pool_extension_20261117/structures'

def main():
    sources=[ROOT/'experiments'/p/'candidates.json' for p in ['pocket_family_blind_20261115','pocket_blind_remainder_20261116']]
    old=ROOT/'experiments/native_family_expansion_20261115/candidates.json'
    used={tuple(sorted((r['apo'],r['holo']))) for r in load(old)}
    pool={}
    for p in sources:
        for r in load(p):
            assert set(r['source_taxonomy_ids'])<=TAXA
            key=tuple(sorted((r['apo'],r['holo'])))
            if key not in used:pool.setdefault(key,r)
    specs=sorted(pool.values(),key=lambda r:digest(r['apo']+'|'+r['holo']))
    freeze(EXP/'protocol.json',dict(date='2026-11-17',source_hashes={str(p.relative_to(ROOT)):sha256(p) for p in sources+[old]},
        selection='All1134 unused unordered pairs in two already archived benign-source pools; no model-output selection or stop-on-positive rule.',
        native_eligibility='Original assembly1,2..12chains,<=2046residues,all N/CA/C/O unique occupancy1,full identical protein composition; reject every noncanonical polymer rather than omitting it.',
        geometry='Original8A contact and1A selection margin; fixed SHA-ranked up to3 queries/class; at least one real changed query.',
        family='Eligible pair is only a candidate. New native family must pass independent full-partner CATH/Pfam and sequence audit before QA.',
        original_native_screen_sha256=sha256(ROOT/'evaluation/native_family_expansion_20261115.py'),
        candidate_pairs=len(specs),model_outputs_used=False,script_sha256=sha256(__file__)))
    freeze(EXP/'candidates.json',specs)
    ids=sorted({r[k] for r in specs for k in ['apo','holo']});local={}
    for p in (ROOT/'resources').rglob('*.cif'):
        if p.stem.upper() in ids and p.stat().st_size:local.setdefault(p.stem.upper(),p)
    def get(pdb):
        p=local.get(pdb,RAW/(pdb+'.cif'))
        try:
            fetch('https://files.rcsb.org/download/'+pdb+'.cif',p)
            return pdb,p,None
        except Exception as exc:return pdb,None,type(exc).__name__+':'+str(exc)
    paths={};errors={};cache={};rows=[];eligible=[]
    with ThreadPoolExecutor(max_workers=4) as workers:
        for i,(pdb,p,err) in enumerate(workers.map(get,ids),1):
            if err:errors[pdb]=err
            else:paths[pdb]=p
            if i%40==0:print('STRUCTURES',i,'/',len(ids),'ERRORS',len(errors),flush=True)
    for i,r in enumerate(specs,1):
        row={k:r.get(k) for k in ['apo','holo','uniprot_id','source_pfams','title']}
        try:
            for pdb in [r['apo'],r['holo']]:
                if pdb not in cache:
                    try:
                        assert pdb in paths,'structure_unavailable'
                        st=gemmi.read_structure(str(paths[pdb]))
                        assert all(set(e.full_sequence)<=set(geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer_partner'
                        cache[pdb]=complete_state(paths[pdb])
                    except Exception as exc:cache[pdb]=type(exc).__name__+':'+str(exc)
                assert isinstance(cache[pdb],dict),pdb+':'+str(cache[pdb])
            a,b=[cache[x] for x in [r['apo'],r['holo']]]
            assert Counter(c['sequence'] for c in a['chains'])==Counter(c['sequence'] for c in b['chains']),'complete_partner_sequences_or_stoichiometry_differ'
            case=homomer_pair(r,a,b) if len({c['sequence'] for c in a['chains']})==1 else make_pair(dict(name='native_'+r['uniprot_id'],reference=r['apo']),r['holo'],a,b)
            case['source_metadata']=row.copy();eligible.append(case)
            row.update(status='eligible_pending_family_audit',pair_id=case['pair_id'],questions=len(case['questions']))
        except Exception as exc:row.update(status='excluded',reason=str(exc))
        rows.append(row)
        if i%100==0:print('SCREEN',i,'/',len(specs),'ELIGIBLE',len(eligible),flush=True)
    write_jsonl(OUT/'screen.jsonl',rows);write_jsonl(OUT/'eligible_cases.jsonl',eligible)
    report=dict(complete=len(rows)==len(specs),screened=len(rows),structure_files=len(paths),structure_errors=errors,
        eligible_pairs=len(eligible),new_independent_families_confirmed=0,model_generations=0,
        reasons=dict(Counter(r.get('reason',r['status']).split(':')[-1] for r in rows)),
        eligible=[dict(pair_id=c['pair_id'],questions=len(c['questions']),source=c['source_metadata']) for c in eligible])
    dump(OUT/'summary.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
