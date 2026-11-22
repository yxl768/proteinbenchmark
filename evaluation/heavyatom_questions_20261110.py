"""Heavy-atom contact extension on original heldout groups, independently verified."""
import math
from collections import Counter,defaultdict
from itertools import product
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from conformation_grounding.cpu_paper_progress_20261031 import block_members
from conformation_grounding.week2_pocket import read_atoms
from evaluation.interface_development_20261109 import MANIFEST,RELEASE,CORE
from evaluation.remaining_task_screen_20261110 import digest,EXP,OUT

def inventory(m,s):
    source=m['raw_states'][s];p=RELEASE/source['path'];assert sha256(p)==source['sha256']
    inv=read_atoms(p,source['label_chain'],len(m['sequence']))
    valid=set(inv['by_pos'])-set(inv['missing'])-set(inv['ambiguous'])-set(inv['unexpected'])
    records={pos:inv['by_pos'][pos] for pos in valid}
    xyz=[];positions=[]
    for pos,aa in records.items():
        for x,_ in aa:xyz.append(x);positions.append(pos)
    neighbours=set()
    for i,j in cKDTree(np.asarray(xyz)).query_pairs(7.,output_type='ndarray'):
        a,b=sorted((positions[i],positions[j]))
        if b-a>=12:neighbours.add((a,b))
    return inv,records,neighbours

def main():
    spec=dict(scope='New full-heavy-atom contact questions in original main heldout conservative groups. Existing CA labels and scores unchanged.',selection='One exact-sequence deposited pair per original group by SHA rank. Enumerate complete, unique, unit-occupancy standard residues separated by >=12 sequence positions; at least one state has heavy-atom minimum <=7 A. Select two SHA-ranked changed questions and two stable questions per group where available before model outputs.',labels='Minimum distance over every deposited non-hydrogen atom of both query residues. Contact <4.5 A. Frozen buffer: contact <=4 A, no_contact >=5 A in each state; intermediate values excluded. No CA-label reuse.',evidence='Read all heavy atoms with Bio.PDB and gemmi independently. Scalar all-pairs replay and explicit atom witnesses. Inputs contain all heavy atoms of both queried residues, not a truncated subset of those residues. This local two-residue question does not claim whole-protein all-atom encoding.',evaluation='Common-support Qwen3.5-9B coordinate, paired coordinate, geometry facts and missing-coordinate controls; unsupported backbone-only encoders excluded from this task.')
    p=EXP/'heavyatom_protocol.json'
    if p.exists():assert load(p)==spec
    else:dump(p,spec)
    ms=read_jsonl(MANIFEST);blocks=block_members(ms)
    held={r['pair_id'] for r in read_jsonl(CORE/'admission_index.jsonl') if r['pool']=='main_heldout'}
    groups=defaultdict(list)
    for m in ms:
        if m['pair_id'] in held:groups[blocks[m['pair_id']]].append(m)
    cases=[];qs=[]
    for group,mm in sorted(groups.items()):
        m=min(mm,key=lambda m:digest(m['pair_id']));pid=m['pair_id'];row=dict(pair_id=pid,group=group,source=m['raw_states']);cases.append(row)
        try:
            geo.require(len({s['pdb_id'] for s in m['raw_states'].values()})==2,'same_deposit')
            data={s:inventory(m,s) for s in ('A','B')};common=set(data['A'][1])&set(data['B'][1]);candidates=defaultdict(list)
            for pos in sorted(data['A'][2]|data['B'][2]):
                if not set(pos)<=common:continue
                dist={};witness={}
                for s in ('A','B'):
                    aa=[data[s][1][i] for i in pos];v=cdist(*[np.array([x for x,_ in a]) for a in aa]);ij=np.unravel_index(np.argmin(v),v.shape)
                    dist[s]=float(v[ij]);witness[s]=[aa[k][ij[k]][1]['atom_name'] for k in (0,1)]
                if any(4<d<5 for d in dist.values()):continue
                la,lb=[dist[s]<4.5 for s in ('A','B')];label={ (False,True):'gained',(True,False):'lost',(True,True):'retained',(False,False):'absent'}[la,lb]
                candidates['changed' if la!=lb else 'stable'].append((digest(pid+'|'+str(pos)),pos,label,dist,witness))
            for category,values in candidates.items():
                for _,pos,label,dist,witness in sorted(values)[:2]:
                    atoms={};errors={}
                    for s in ('A','B'):
                        aa=[data[s][1][i] for i in pos]
                        independent=min(math.dist(x,y) for (x,_),(y,_) in product(*aa));errors[s]=abs(independent-dist[s]);assert errors[s]<1e-10
                        center=np.mean([x for rr in aa for x,_ in rr],axis=0)
                        atoms[s]={str(i):{meta['atom_name']:dict(element=meta['element'],xyz=np.round(x-center,4).tolist()) for x,meta in rr} for i,rr in zip(pos,aa)}
                    qs.append(dict(question_id='HA'+digest(pid+'|'+str(pos))[:14],task='heavyatom',pair_id=pid,group=group,pool='main_heldout_extension',positions=list(pos),sequence=m['sequence'],atoms=atoms,distances=dist,closest_atoms=witness,change=label,independent_scalar_max_error=max(errors.values())))
            row.update(status='measured',complete_common_residues=len(common),eligible=dict((k,len(v)) for k,v in candidates.items()))
        except (ValueError,KeyError) as e:row.update(status='excluded',reason=str(e))
        print('HEAVY',group,len(qs),flush=True)
    d=OUT/'heavyatom';write_jsonl(d/'cases.jsonl',cases);write_jsonl(d/'questions_private.jsonl',qs)
    summary=dict(screened_groups=len(groups),questions=len(qs),groups=len({q['group'] for q in qs}),labels=dict(Counter(q['change'] for q in qs)),cases_sha256=sha256(d/'cases.jsonl'),questions_sha256=sha256(d/'questions_private.jsonl'))
    dump(d/'summary.json',summary);print(summary,flush=True)

if __name__=='__main__':main()
