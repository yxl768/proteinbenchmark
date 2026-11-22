"""Additional published heteromer families, frozen separately from the initial screen."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from evaluation.native_heterocomplexes_20261110 import *

FAMILIES2=[dict(name='E_coli_ATCase',reference='4FYW',named=['1D09']),
           dict(name='T_maritima_IGPS',reference='7AC8',named=[])]

def discover_available(f):
    try:return discover(f)
    except Exception as exc:
        # Public search outages do not prevent testing already frozen named pairs.
        # Record incomplete source coverage; never invent search hits.
        return dict(**f,queries=[],candidates=f['named'],source_search_error=type(exc).__name__+': '+str(exc),search_complete=False)

def main():
    protocol=dict(stage='Expanded discovery after initial panel yielded only hemoglobin; not a preregistered unbiased sample.',families=FAMILIES2,max_chains=12,criteria='Same exact-composition, coverage, 8 A contact/1 A margin, copy-minimum, all atom mapping and hash selection rules as first panel. Extend maximum deposited assembly size from 6 to 12 to admit intact ATCase. No truncation of full assemblies.')
    p=EXP/'heteromer_expansion_protocol.json'
    if p.exists():assert load(p)==protocol
    else:dump(p,protocol)
    snap=EXP/'heteromer_expansion_sources.json'
    if snap.exists():sources=load(snap)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:sources=list(pool.map(discover_available,FAMILIES2))
        dump(snap,sources)
    ids=sorted({x for f in sources for x in [f['reference'],*f['candidates']]})
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(retrieve,ids))
    rows=[];cases=[];chosen=[];cache={}
    for f in sources:
        available=[]
        for pdb in f['candidates']:
            row=dict(family=f['name'],reference=f['reference'],other=pdb);rows.append(row)
            try:
                for x in (f['reference'],pdb):
                    if x not in cache:
                        try:cache[x]=state(RAW/(x+'.cif'),12)
                        except ValueError as e:cache[x]=str(e)
                    geo.require(isinstance(cache[x],dict),str(cache[x]))
                case=make_pair(f,pdb,cache[f['reference']],cache[pdb]);available.append(case);cases.append(case)
                row.update(status='eligible',questions=len(case['questions']))
            except (ValueError,KeyError) as e:row.update(status='excluded',reason=str(e))
        if available:chosen.append(min(available,key=lambda c:digest(c['pair_id'])))
        print('HETEROMER_EXPANSION',f['name'],len(available),flush=True)
    directory=OUT/'heteromer_expansion'
    write_jsonl(directory/'candidates.jsonl',rows);write_jsonl(directory/'eligible_cases.jsonl',cases);write_jsonl(directory/'selected_cases.jsonl',chosen)
    questions=[q for c in chosen for q in c['questions']];write_jsonl(directory/'questions_private.jsonl',questions)
    summary=dict(candidates=len(rows),eligible_pairs=len(cases),selected_pairs=len(chosen),families=[c['group'] for c in chosen],questions=len(questions),labels=dict(Counter(q['change'] for q in questions)),reasons=dict(Counter(r.get('reason',r['status']) for r in rows)))
    dump(directory/'summary.json',summary);print(summary,flush=True)

if __name__=='__main__':main()
