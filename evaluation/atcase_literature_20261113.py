"""All six pairs of four primary-literature ATCase deposits; exact native A6B6 assemblies."""
from itertools import combinations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from evaluation.native_heterocomplexes_20261110 import state, make_pair, retrieve, digest, geo
from conformation_grounding.io import ROOT, dump, load, sha256, write_jsonl

EXP = ROOT / 'experiments/remaining_tasks_20261113'
OUT = ROOT / 'review/remaining_tasks_20261113/atcase'
PANEL = ['1AT1', '2AT1', '3AT1', '1D09']


def main():
    protocol = dict(date='2026-11-13', family='E_coli_ATCase', entries=PANEL,
        source=['https://www.rcsb.org/structure/1AT1', 'https://doi.org/10.1021/bi00454a013', 'https://www.rcsb.org/structure/1D09'],
        reason='Earlier 4FYW/1D09 comparison failed exact composition, and its sequence search timed out. This separate literature panel uses all entries linked to the 1990 primary citation plus the previously specified 1D09 comparator.',
        selection='All six unordered deposit pairs, no early stopping. Same complete chemical sequences, exact A6B6 stoichiometry, native assembly 1, >=80% common CA in every copy. No trimming, no monomer substitution. One SHA-selected eligible pair for this family.',
        geometry='Reuse frozen interface rule: minimum CA distance over all X/Y chain copies, contact <8 A, eligibility margin <=7 or >=9 A, at most three SHA-selected questions per class, at least one changed question. Labels independently recomputed from CIF fields and assembly operations.',
        inference='External diagnostic family extension; not a new homology-blind generalization claim. No input is supplied to an LLM before freezing the resulting questions.')
    p = EXP / 'atcase_literature_protocol.json'
    if p.exists(): assert load(p) == protocol
    else: dump(p, protocol)
    with ThreadPoolExecutor(max_workers=4) as pool: paths = dict(zip(PANEL, pool.map(retrieve, PANEL)))
    states = {}
    for pdb, path in paths.items():
        try: states[pdb] = state(path, max_chains=12)
        except (ValueError, KeyError) as exc: states[pdb] = str(exc)
    rows=[]; eligible=[]
    for a,b in combinations(PANEL,2):
        row=dict(reference=a, other=b, family='E_coli_ATCase')
        try:
            for k in (a,b): geo.require(isinstance(states[k],dict),str(states[k]))
            counts=[sorted(Counter(c['sequence'] for c in states[k]['chains']).values()) for k in (a,b)]
            geo.require(counts==[[6,6],[6,6]],'not_intact_A6B6')
            case=make_pair(dict(name='E_coli_ATCase',reference=a),b,states[a],states[b]);eligible.append(case)
            row.update(status='eligible',questions=len(case['questions']))
        except (ValueError,KeyError) as exc: row.update(status='excluded',reason=str(exc))
        rows.append(row);print(a,b,row,flush=True)
    chosen=[min(eligible,key=lambda c:digest(c['pair_id']))] if eligible else []
    questions=[q for c in chosen for q in c['questions']]
    write_jsonl(OUT/'candidates.jsonl',rows);write_jsonl(OUT/'eligible_cases.jsonl',eligible)
    write_jsonl(OUT/'selected_cases.jsonl',chosen);write_jsonl(OUT/'questions_private.jsonl',questions)
    summary=dict(candidates=len(rows),eligible_pairs=len(eligible),selected_pairs=len(chosen),questions=len(questions),
        families=['E_coli_ATCase'] if chosen else [],reasons=dict(Counter(r.get('reason',r['status']) for r in rows)),
        protocol_sha256=sha256(p))
    dump(OUT/'summary.json',summary);print(summary,flush=True)


if __name__=='__main__':main()
