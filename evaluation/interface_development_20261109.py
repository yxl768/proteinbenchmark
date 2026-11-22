"""Identify independent homodimer cases in the fully enumerated, frozen contact development pool."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import gemmi
import numpy as np

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.cpu_paper_progress_20261031 import block_members
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.interface_maps_20261109 import CASES, TASKS, all_contacts, transition


DEFAULT=ROOT/'review/contact_paper_20261109/interface_development'
PLAN=ROOT/'experiments/contact_paper_20261109/interface_development_protocol.json'
CORE=ROOT/'experiments/paper_core_v2_20261026'
RELEASE=TASKS.parent
MANIFEST=RELEASE/'contact/manifest.jsonl'
STANDARD=set(geo.SIDE)


class Ineligible(ValueError):
    pass


def assembly_state(source,sequence):
    path=RELEASE/source['path']
    geo.require(sha256(path)==source['sha256'],'Changed developmental source')
    st=gemmi.read_structure(str(path))
    if len(st)!=1:
        raise Ineligible('multiple_models')
    polymers={label:list(e.full_sequence) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer for label in e.subchains}
    target=source['label_chain']
    if target not in polymers:
        raise Ineligible('unnamed_target_polymer')
    target_sequence=polymers[target]
    if not set(target_sequence)<=STANDARD or ''.join(gemmi.find_tabulated_residue(x).one_letter_code for x in target_sequence)!=sequence:
        raise Ineligible('target_chemical_sequence_differs_from_manifest')
    candidates=[]
    for assembly in st.assemblies:
        copies=[(label,op) for g in assembly.generators for label in g.subchains if label in polymers for op in g.operators]
        if len(copies)==2 and target in {c for c,_ in copies} and all(polymers[c]==target_sequence for c,_ in copies):
            candidates.append((assembly.name,copies))
    if len(candidates)!=1:
        raise Ineligible('no_unique_target_homodimer_'+str(len(candidates)))
    name,copies=candidates[0]
    chains=[]
    for label,op in copies:
        atoms=defaultdict(list)
        for c in st[0]:
            for r in c:
                if r.subchain==label and r.label_seq is not None:
                    for a in r:
                        if a.name=='CA':
                            atoms[r.label_seq].append((r,a))
        good={}
        for i,entries in atoms.items():
            if len(entries)!=1:
                continue
            r,atom=entries[0]
            if i<1 or i>len(sequence) or r.name!=target_sequence[i-1] or atom.altloc!='\0' or abs(atom.occ-1)>1e-6:
                continue
            pos=op.transform.apply(atom.pos)
            good[i]=[pos.x,pos.y,pos.z]
        chains.append(dict(label_chain=label,operation_id=op.name,ca=good))
    return dict(assembly_id=name,chains=chains)


def measure(states,source,positions):
    maps,arrays={},{}
    for side,state in states.items():
        struct=geo.read_cif(RELEASE/source[side]['path'])
        chains=[]
        for chain in state['chains']:
            points=np.array([chain['ca'][i] for i in positions])
            independent=[geo.transformed(struct,chain,geo.atom(struct,chain['label_chain'],i,'CA')['xyz'],state['assembly_id'])
                         for i in positions]
            geo.require(np.allclose(points,independent,atol=1e-5,rtol=0),'Assembly coordinate implementations disagree')
            chains.append((points,np.array(positions),None))
        maps[side]={cut:all_contacts(*chains,cut) for cut in (7.5,8.,8.5)}
        arrays[side]=[c[0] for c in chains]
    a,b=maps['A'],maps['B']
    n=len(positions)*(len(positions)+1)//2
    offsets={pos:i for i,pos in enumerate(positions)}
    flips=[]
    for (u,v) in sorted(a[8.]^b[8.]):
        i,j=offsets[u],offsets[v]
        distances={s:float(min(np.linalg.norm(x[i]-y[j]),np.linalg.norm(x[j]-y[i]))) for s,(x,y) in arrays.items()}
        flips.append(dict(sequence_positions=[u,v],distance_angstrom=distances,transition='gained' if (u,v) in b[8.] else 'lost'))
    return dict(contact_map=transition(a[8.],b[8.],n),common_positions=positions,unordered_pairs=n,
        interior_gain=len(b[7.5]-a[8.5]),interior_loss=len(a[7.5]-b[8.5]),gained=[list(v) for v in sorted(b[8.]-a[8.])],
        lost=[list(v) for v in sorted(a[8.]-b[8.])],retained=[list(v) for v in sorted(a[8.]&b[8.])],changes=flips)


def run(out):
    index=CORE/'admission_index.jsonl'
    geo.require(sha256(index)==load(CORE/'experiment.lock.json')['files'][index.name],'Development admission index changed')
    dev={r['pair_id'] for r in read_jsonl(index) if r['pool']=='main_development'}
    cases=[r for r in read_jsonl(CASES) if r['task']=='interface']
    prior={q['pair_id'] for q in cases}
    historical=[p for p in read_jsonl(TASKS/'pairs.jsonl') if p['pair_id'] in prior]
    known_pdb={s['pdb_id'] for p in historical for s in p['states'].values()}
    known_chem={tuple(c['chemical_sequence']) for p in historical for s in p['states'].values() for c in s['chains']}
    known_hom={q['homology_component_id'] for q in cases}
    known_dep={q['dependency_group_id'] for q in cases}
    pool=[m for m in read_jsonl(MANIFEST) if m['pair_id'] in dev]
    geo.require(len(pool)==len(dev)==57 and len(prior)==len(historical),'Frozen scope changed')
    groups=block_members(pool)
    candidates,eligible,results=[],defaultdict(list),[]
    for m in sorted(pool,key=lambda m:m['pair_id']):
        pid=m['pair_id']
        states={}
        ids={s['pdb_id'] for s in m['raw_states'].values()}
        row=dict(pair_id=pid,block=groups[pid],states=m['raw_states'],sequence_group_id=m['sequence_group_id'],
                 homology_component_id=m['homology_component_id'],dependency_group_id=m['dependency_group_id'],
                 length=len(m['sequence']),selected=False)
        try:
            if len(ids)!=2:
                raise Ineligible('same_deposit')
            if (ids & known_pdb or m['homology_component_id'] in known_hom or m['dependency_group_id'] in known_dep or
                any(''.join(gemmi.find_tabulated_residue(x).one_letter_code for x in seq)==m['sequence'] for seq in known_chem)):
                raise Ineligible('overlap_with_preexisting_interface_pool')
            for side,s in m['raw_states'].items():
                try:
                    states[side]=assembly_state(s,m['sequence'])
                except Ineligible as exc:
                    raise Ineligible(side+'_'+str(exc)) from exc
            common=sorted(set.intersection(*(set(c['ca']) for state in states.values() for c in state['chains'])))
            if len(common)<max(20,.8*len(m['sequence'])):
                raise Ineligible('common_CA_coverage_below_minimum')
            row['status']='eligible'
            row['common_observed']=len(common)
            row['assemblies']={s:dict(assembly_id=x['assembly_id'],chains=[{k:v for k,v in c.items() if k!='ca'} for c in x['chains']])
                               for s,x in states.items()}
            eligible[groups[pid]].append((row,states,common))
        except Ineligible as exc:
            row.update(status='excluded',reason=str(exc))
        candidates.append(row)
    for group,entries in sorted(eligible.items()):
        row,states,common=min(entries,key=lambda x:hashlib.sha256(x[0]['pair_id'].encode()).digest())
        row['selected']=True
        geometry=measure(states,row['states'],common)
        results.append(dict(pair_id=row['pair_id'],block=group,source=row['states'],assemblies=row['assemblies'],
                            length=row['length'],**geometry))
        print(row['pair_id'],geometry['contact_map'],flush=True)
    write_jsonl(out/'candidate_review.jsonl',candidates)
    write_jsonl(out/'maps.jsonl',results)
    dump(out/'summary.json',dict(screened=len(candidates),screened_blocks=len(set(groups.values())),eligible=sum(map(len,eligible.values())),
          selected_blocks=len(results),with_any_change=sum(bool(q['gained'] or q['lost']) for q in results),
          with_interior_change=sum(bool(q['interior_gain'] or q['interior_loss']) for q in results),
          excluded=dict(Counter(c['reason'] for c in candidates if c['status']=='excluded')),
          quality_scope='development coordinate-only',protocol_sha256=sha256(PLAN),manifest_sha256=sha256(MANIFEST),
          code_sha256=sha256(__file__),inventory_sha256=sha256(out/'candidate_review.jsonl'),maps_sha256=sha256(out/'maps.jsonl')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT)
    run(p.parse_args().output)
