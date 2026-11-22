"""Cross-family deposited-atom pocket screen, without substituting apo/holo labels."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from collections import Counter
import math
import gemmi
import numpy as np
from scipy.spatial import cKDTree

from conformation_grounding.io import *
from conformation_grounding.week2_pocket import read_atoms,fit
from evaluation import pocket_composite_20261110 as core
from evaluation.remaining_task_screen_20261110 import EXP,OUT,digest

RAW=ROOT/'resources/remaining_tasks_20261110/pockets'
# Human, animal, yeast, plant or non-pathogenic metabolic reference examples.
PANEL=['3PPN','4I92','5H9A','4IC4','1S2O','2OY4','5NIA','1URP','3UGK','3P53','2HQ8','3QXW','1J8F','2FJY']

def state(pdb,auth):
    f=RAW/(pdb+'.cif');st=gemmi.read_structure(str(f));core.require(len(st)==1,'multiple_models')
    rr=[r for r in st[0][auth] if r.entity_type==gemmi.EntityType.Polymer and r.label_seq is not None]
    label,={r.subchain for r in rr};seq,=[list(e.full_sequence) for e in st.entities if label in e.subchains]
    inv=read_atoms(f,label,len(seq));author={r.label_seq:r.seqid.num for r in rr if not r.seqid.icode.strip()}
    return dict(file=f,st=st,label=label,seq=seq,inv=inv,author=author)

def examine(spec,mc):
    row=dict(id=spec['apo'],name=spec['title'],pdb=[spec['holo'],spec['apo']],source='PocketMiner author dataset, frozen commit 187062df3c94127e991669768009141a08fd5d8b',classification='evidence_insufficient');ms=[]
    try:
        r=state(spec['holo'],spec['holo_chain']);t=state(spec['apo'],spec['apo_chain']);states={'R':r,'T':t}
        row['provenance']={k:dict(path=s['file'].relative_to(ROOT).as_posix(),sha256=sha256(s['file']),label_chain=s['label'],sequence_length=len(s['seq'])) for k,s in states.items()}
        core.require(r['seq']==t['seq'],'deposited_chemical_sequences_differ')
        codes=spec['ligand'].split(',')
        # Compound source annotations such as 2xCHD are explicitly unsupported here.
        core.require(all(len(c)<=3 and c.isalnum() for c in codes),'compound_ligand_annotation_requires_separate_site_review')
        residues=[rr for cc in r['st'][0] for rr in cc if rr.name in codes and rr.entity_type==gemmi.EntityType.NonPolymer]
        choices=[]
        target_atoms=np.array([x for x,_ in r['inv']['atoms']]);tree=cKDTree(target_atoms)
        for rr in residues:
            aa=[a for a in rr if a.element.name not in ('H','D')]
            if len(aa)>2 and min(tree.query([list(a.pos) for a in aa])[0])<=4:choices.append((rr,aa))
        core.require(len(choices)==len(codes),'no_unique_target_associated_ligand_instances')
        aa=[a for _,atoms in choices for a in atoms]
        core.require(all(a.altloc=='\0' and abs(a.occ-1)<1e-6 for a in aa),'ambiguous_ligand_atoms')
        targets=np.array([list(a.pos) for a in aa]);row['center']=targets.mean(0).tolist();row['ligand_atom_count']=len(aa)
        site=sorted(p for p,rr in r['inv']['by_pos'].items() if p in r['inv']['ca'] and min(cKDTree(targets).query([x for x,_ in rr])[0])<=5)
        core.require(len(site)>=4,'insufficient_lining_residues')
        ca=r['inv']['ca'];a,b=max(((i,j) for i in site for j in site if i<j),key=lambda ij:(math.dist(ca[ij[0]],ca[ij[1]]),-ij[0],-ij[1]))
        patches=[[i for i in site if (math.dist(ca[i],ca[a])<=math.dist(ca[i],ca[b]))==side] for side in (True,False)]
        core.require(min(map(len,patches))>=2,'insufficient_aperture_patch')
        core.require(all(i in t['inv']['ca'] for group in patches for i in group),'unresolved_aperture_CA')
        aperture={k:math.dist(*(np.mean([s['inv']['ca'][i] for i in group],axis=0) for group in patches)) for k,s in states.items()}
        row.update(aperture_patches=patches,aperture=aperture,delta_aperture=aperture['T']-aperture['R'])
        anchors=[i for i in sorted(set(ca)&set(t['inv']['ca'])) if math.dist(ca[i],ca[a])<=8]
        core.require(len(anchors)>=6,'insufficient_fixed_local_anchors')
        geometry={k:core.obstructions(s) for k,s in states.items()};row['local_defects']={};row['fits']={};conditions={}
        for fitname,positions in [('local_anchor',anchors),('global',sorted(set(ca)&set(t['inv']['ca'])))]:
            rot,tr,error=fit(np.array([ca[i] for i in positions]),np.array([t['inv']['ca'][i] for i in positions]))
            row['fits'][fitname]=dict(positions=positions,rotation=rot.tolist(),translation=tr.tolist(),independent_error=error)
            row['local_defects'][fitname]={k:core.defects(s,targets.mean(0),rot if k=='T' else np.eye(3),tr if k=='T' else np.zeros(3)) for k,s in states.items()}
            for key,geoms in geometry.items():
                seen=[]
                for env,(xyz,radii) in geoms.items():
                    eq=next((name for name,x,y in seen if np.array_equal(x,xyz) and np.array_equal(y,radii)),None)
                    for spacing,probe in product((.5,.75),(1.2,1.4,1.6)):
                        index=key,fitname,env,spacing,probe
                        if key=='R' and fitname=='global':conditions[index]=conditions[key,'local_anchor',env,spacing,probe]
                        elif eq is not None:conditions[index]=conditions[key,fitname,eq,spacing,probe]
                        else:conditions[index]=core.grid(xyz@rot+tr if key=='T' else xyz,radii,targets,spacing,probe,mc)
                    seen.append((env,xyz,radii))
            for re,te in product(geometry['R'],geometry['T']):
                if (re=='chain')!=(te=='chain'):continue
                for spacing,probe in product((.5,.75),(1.2,1.4,1.6)):
                    x=conditions['R',fitname,re,spacing,probe];y=conditions['T',fitname,te,spacing,probe];dv=y['connected_A3']-x['connected_A3']
                    ms.append(dict(id=spec['apo'],alignment=fitname,R_env=re,T_env=te,spacing=spacing,probe=probe,R=x,T=y,delta_connected_A3=dv,relative=abs(dv)/max(x['connected_A3'],y['connected_A3'],1e-8),delta_endpoints=len(y['endpoints'])-len(x['endpoints']),delta_mc=y['mc_free_A3']-x['mc_free_A3']))
        sign=1 if row['delta_aperture']>0 else -1
        primary=[m for m in ms if m['spacing']==.5 and m['probe']==1.4]
        row['thresholds']={str((a,b)):all(sign*m['delta_connected_A3']>=a and m['relative']>=b for m in primary) for a,b in ((40,.15),(50,.2),(60,.25))}
        row['checks']=dict(local_atoms=not any(v for ss in row['local_defects'].values() for v in ss.values()),aperture=abs(row['delta_aperture'])>.5,primary_volume=row['thresholds'][str((50,.2))],directions_all=all(all(sign*m[k]>0 for k in ('delta_connected_A3','delta_mc','delta_endpoints')) for m in ms))
        if all(row['checks'].values()):row['classification']='T_more_open' if sign==1 else 'R_more_open'
    except (ValueError,KeyError) as exc:row['reason']=str(exc)
    return row,ms

def main():
    spec=dict(panel=PANEL,reference='PocketMiner source table is a source of sites, not a direct geometric opening label. Author source table and code commit retained.',selection='Fixed 14 animal/human/yeast/plant/non-pathogenic metabolic reference pairs before coordinate measurements. Exact complete chemical sequences, standard heavy atoms, unique full-occupancy ligand instances. Compound ligand annotations are excluded, not manually chosen after measurements.',aperture='Deterministic geometric lining-patch separation, not a claimed functional gate: holo reference residues within 5 A of ligand, split by nearest of the farthest CA pair (ties by residue order); require >=2 residues each. Local alignment uses common CA within 8 A of the first endpoint, >=6 anchors; also global fit. Frozen before measurements. This new definition is reported separately from the prior eight named-gate exemplars.',readouts='Reuse original fixed 6 A ROI, full deposited chain/all target assemblies, exterior connectivity and independent Monte Carlo; grids .5/.75 and probes 1.2/1.4/1.6; all signs strictly agree, no endpoint ties; aperture >.5 A; primary >=50 A3 and >=20%, neighbouring cutoffs 40/15 and 60/25. Complete local atoms required; no missing-sidechain completion certificates.',labels='Direction determined symmetrically from the fixed aperture, not apo/holo identity; any conflicting volume/access/MC endpoint or local atom defect gives evidence_insufficient. No model outputs used for selection.')
    p=EXP/'crossfamily_pocket_protocol.json'
    if p.exists():assert load(p)==spec
    else:dump(p,spec)
    sources=[x for x in load(ROOT/'resources/remaining_tasks_20261110/pocket_source_metadata.json') if x['apo'] in PANEL]
    assert len(sources)==len(PANEL)
    ids=sorted({s[k] for s in sources for k in ('apo','holo')})
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(lambda i:fetch('https://files.rcsb.org/download/'+i+'.cif',RAW/(i+'.cif')),ids))
    rng=np.random.default_rng(20261110);v=rng.uniform(-6,6,(70000,3));mc=v[(v*v).sum(1)<=36][:32768];assert len(mc)==32768
    rows=[];ms=[];d=OUT/'crossfamily_pocket'
    for s in sources:
        row,measurements=examine(s,mc);rows.append(row);ms.extend(measurements)
        write_jsonl(d/'cases.jsonl',rows);write_jsonl(d/'sensitivity.jsonl',ms)
        print('POCKET',s['apo'],row['classification'],row.get('reason'),row.get('checks'),flush=True)
    summary=dict(candidates=len(rows),strict_labels=sum(r['classification']!='evidence_insufficient' for r in rows),conditions=len(ms),reasons=dict(Counter(r.get('reason','measured') for r in rows)),protocol_sha256=sha256(p))
    dump(d/'summary.json',summary);print(summary,flush=True)

if __name__=='__main__':main()
