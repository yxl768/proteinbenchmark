"""A separate preregistered A1B1 processed-chain comparison from the same study."""
from collections import Counter
from conformation_grounding.io import dump,load,write_jsonl
from evaluation.native_heterocomplexes_20261110 import retrieve,state,make_pair
from evaluation.remaining_task_screen_20261110 import EXP,OUT,digest


def main():
    spec=dict(reference='4E7T',comparators=['4E7U','4E7V'],assembly='1',
        source='https://pubmed.ncbi.nlm.nih.gov/22993080/',
        selection='Separate A1B1 processed-insulin-chain task. First deposited biological assembly in all three entries, selected after inspecting only assembly composition; no geometry or answers inspected. Original atom, sequence, coverage and margin criteria unchanged.',
        scope='Disulfide-linked processed chains, not a noncovalent heteromer. One family irrespective of number of insulin deposits. This scope differs from the unsuccessful A6B6 search, which is retained.')
    p=EXP/'bovine_insulin_AB_protocol.json'
    if p.exists():assert load(p)==spec
    else:dump(p,spec)
    f=dict(name='bovine_insulin_processed_AB',reference=spec['reference']);a=state(retrieve(f['reference']))
    rows=[];good=[]
    for pdb in spec['comparators']:
        r=dict(reference=f['reference'],pdb=pdb);rows.append(r)
        try:
            b=state(retrieve(pdb));case=make_pair(f,pdb,a,b);good.append(case);r.update(status='eligible',questions=len(case['questions']))
        except ValueError as e:r.update(status='excluded',reason=str(e))
    selected=sorted(good,key=lambda c:digest(c['pair_id']))[:1];out=OUT/'bovine_insulin_AB'
    write_jsonl(out/'candidates.jsonl',rows);write_jsonl(out/'selected_cases.jsonl',selected)
    write_jsonl(out/'questions_private.jsonl',[q for c in selected for q in c['questions']])
    summary=dict(candidates=len(rows),eligible_pairs=len(good),families=len(selected),questions=sum(len(c['questions']) for c in selected),reasons=dict(Counter(r.get('reason',r['status']) for r in rows)))
    dump(out/'summary.json',summary);print(summary)


if __name__=='__main__':main()
