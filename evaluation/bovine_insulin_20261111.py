"""Named, same-study deposited insulin assemblies; exact chemical sequence checks."""
from collections import Counter
import gemmi
from conformation_grounding.io import ROOT, dump, load, write_jsonl
from evaluation.native_heterocomplexes_20261110 import retrieve, state, make_pair, protein_entities, sequence
from evaluation.remaining_task_screen_20261110 import EXP, OUT, digest


def main():
    protocol = dict(reference='4E7T', comparators=['4E7U', '4E7V'],
        source='https://pubmed.ncbi.nlm.nih.gov/22993080/',
        selection='All three deposited structures named in the 2012 primary paper. Select the first deposited biological assembly with six copies each of the two distinct full chemical protein sequences; no coordinate-based assembly selection. Original exact-sequence, occupancy, common-coverage and contact-change rules unchanged.',
        scope='Bovine insulin processed A/B chains, covalently linked by disulfides. Count as one family, explicitly separate from noncovalent heteromer families.')
    p=EXP/'bovine_insulin_protocol.json'
    if p.exists():assert load(p)==protocol
    else:dump(p,protocol)
    states={};audit=[]
    for pdb in [protocol['reference']]+protocol['comparators']:
        path=retrieve(pdb);st=gemmi.read_structure(str(path))
        seqs={s:sequence(e) for e in protein_entities(st) for s in e.subchains}
        assemblies=[]
        for a in st.assemblies:
            composition=Counter(seqs[s] for g in a.generators for s in g.subchains if s in seqs for op in g.operators)
            assemblies.append(dict(assembly_id=a.name,composition=dict(composition)))
        eligible=[a for a in assemblies if sorted(a['composition'].values())==[6,6]]
        audit.append(dict(pdb=pdb,assemblies=assemblies))
        if eligible:
            states[pdb]=state(path,max_chains=12,assembly_id=eligible[0]['assembly_id'])
    rows=[];good=[]
    f=dict(name='bovine_insulin_processed_AB',reference=protocol['reference'])
    for pdb in protocol['comparators']:
        row=dict(family=f['name'],pdb=pdb);rows.append(row)
        try:
            if f['reference'] not in states or pdb not in states:raise ValueError('no_deposited_A6B6_assembly')
            result=make_pair(f,pdb,states[f['reference']],states[pdb]);good.append(result)
            row.update(status='eligible',questions=len(result['questions']))
        except ValueError as e:row.update(status='excluded',reason=str(e))
    selected=sorted(good,key=lambda c:digest(c['pair_id']))[:1]
    out=OUT/'bovine_insulin';write_jsonl(out/'candidates.jsonl',rows)
    write_jsonl(out/'assembly_audit.jsonl',audit);write_jsonl(out/'selected_cases.jsonl',selected)
    write_jsonl(out/'questions_private.jsonl',[q for c in selected for q in c['questions']])
    summary=dict(candidates=len(rows),eligible_pairs=len(good),families=len(selected),questions=sum(len(c['questions']) for c in selected),reasons=dict(Counter(r.get('reason',r['status']) for r in rows)))
    dump(out/'summary.json',summary);print(summary,flush=True)


if __name__=='__main__':main()
