"""Read measured query side chains and covalent adduct distances in the deposited assemblies."""
from collections import Counter,defaultdict
from math import dist

import gemmi
from conformation_grounding.io import ROOT,read_jsonl,sha256
from conformation_grounding.release_task_recompute import SIDE
from evaluation import native_heterocomplexes_20261110 as geo
from evaluation.native_family_packet_20261115 import freeze


OUT=ROOT/'review/native_metabolic_common_20261122'


def state(filename):
    s=gemmi.read_structure(str(filename));b=gemmi.cif.read(str(filename)).sole_block()
    g=geo.state(filename);assembly,=[a for a in s.assemblies if a.name=='1']
    entities={}
    for e in s.entities:
        for sub in e.subchains:entities[sub]=e.entity_type==gemmi.EntityType.Polymer
    links=[];adducts=set();linked_positions=set()
    for kind,a,i,aa,c,j,bb in b.find('_struct_conn.',['conn_type_id','ptnr1_label_asym_id','ptnr1_label_seq_id','ptnr1_label_comp_id',
            'ptnr2_label_asym_id','ptnr2_label_seq_id','ptnr2_label_comp_id']):
        if kind not in ('covale','disulf'):continue
        links.append([kind,a,i,aa,c,j,bb])
        if entities[a]!=entities[c]:
            p,idx,lig=(a,i,c) if entities[a] else (c,j,a)
            adducts.add(lig);linked_positions.add((p,int(idx)))
    coords=defaultdict(list);adduct=[];local_link=[];nonpoly=[];defects={}
    for gen in assembly.generators:
        for op in gen.operators:
            for ch in s[0]:
                for rr in ch:
                    sub=rr.subchain
                    if sub not in gen.subchains:continue
                    heavy=[x for x in rr if x.element.name not in ('H','D')]
                    if rr.is_water():continue
                    pts=[tuple(op.transform.apply(x.pos)) for x in heavy]
                    if not entities[sub]:
                        nonpoly.extend(pts)
                        if sub in adducts:adduct.extend(pts)
                        continue
                    if (sub,rr.label_seq) in linked_positions:local_link.extend(pts)
                    key=(sub,op.name,rr.label_seq)
                    coords[key].extend(pts)
                    expect={'N','CA','C','O'}|set(SIDE[rr.name].split()) if rr.name in SIDE else set()
                    counts=Counter(x.name for x in heavy if x.altloc=='\0' and abs(x.occ-1)<1e-5)
                    defects[key]=sorted(k for k in expect if counts[k]!=1 or sum(v.name==k for v in heavy)!=1)
    def data(q):
        atoms=[];faults={};direct=False
        for c in g['chains']:
            role=next(k for k,v in q['sequences'].items() if v==c['sequence']);pos=q['positions']['XY'.index(role)]
            key=(c['label_chain'],c['operation_id'],pos);assert coords[key]
            atoms.extend(coords[key]);direct|=(c['label_chain'],pos) in linked_positions
            if defects[key]:faults[str(key)]=defects[key]
        near=lambda p:min((dist(x,y) for x in atoms for y in p),default=None)
        return dict(query_atom_defects=faults,directly_covalent_query=direct,nearest_protein_linked_ligand=near(adduct),
            nearest_atom_of_covalently_modified_residue=near(local_link),nearest_nonwater_nonpolymer=near(nonpoly))
    return data,links


def run():
    inputs={r['pdb']:r for r in read_jsonl(OUT/'observed_atoms.jsonl')}
    qs=read_jsonl(OUT/'observed_contact_questions.jsonl');ids=sorted({p for q in qs for p in q['pair_id'].split('/')[1].split('_')})
    assays={};connections={};hashes={}
    for p in ids:
        f=ROOT/inputs[p]['path'];assert sha256(f)==inputs[p]['sha256']
        assays[p],connections[p]=state(f);hashes[p]=sha256(f)
    rows=[]
    for q in qs:
        a,b=q['pair_id'].split('/')[1].split('_')
        rows.append(dict(question_id=q['question_id'],pair=q['pair_id'],change=q['change'],positions=q['positions'],A=assays[a](q),B=assays[b](q)))
    freeze(OUT/'query_chemistry.jsonl',rows,True)
    summary={}
    for pair in sorted({r['pair'] for r in rows}):
        rs=[r for r in rows if r['pair']==pair]
        local=[d for r in rs for s in ('A','B') if (d:=r[s]['nearest_atom_of_covalently_modified_residue']) is not None]
        summary[pair]=dict(questions=len(rs),complete_all_query_sidechains=sum(all(not r[k]['query_atom_defects'] for k in 'AB') for r in rs),
            directly_covalent_queries=sum(any(r[k]['directly_covalent_query'] for k in 'AB') for r in rs),
            closest_to_covalently_modified_residue=min(local,default=None),
            local_8A_sensitivity=[r['question_id'] for r in rs if any((v:=r[s]['nearest_atom_of_covalently_modified_residue']) is not None and v<=8 for s in 'AB')],
            missing_sidechains=[r['question_id'] for r in rs if any(r[k]['query_atom_defects'] for k in 'AB')])
    freeze(OUT/'query_chemistry_summary.json',dict(implementation=sha256(__file__),source_coordinate_sha256=hashes,
        rows_sha256=sha256(OUT/'query_chemistry.jsonl'),crystallographic_connections=connections,summary=summary,
        scope='The frozen observable is minimum cross-partner C-alpha distance. Separately test completeness of all chemical heavy atoms at the queried residues, distance to the covalently modified residue, adduct or other nonwater heteroatoms across the biological assembly. The 8 A proximity sensitivity is descriptive. It does not alter the original coordinates, prompts or frozen predictions.'))
    print('QUERY_CHEMISTRY',summary)


if __name__=='__main__':run()
