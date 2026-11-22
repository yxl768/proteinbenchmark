"""Full homomer contact maps and buried solvent exposure on two frozen heldout pairs."""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
from Bio.PDB import Atom, Chain, Model, Residue
from Bio.PDB.SASA import ShrakeRupley
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.week2_pocket import RADII

TASKS = ROOT/'review/release_completion_20261025/public_exports/filtered_final/payload/tasks'
CASES = ROOT/'experiments/paper_core_v2_20261026/auxiliary_cases_evaluator_only.jsonl'
PLAN = ROOT/'experiments/contact_paper_20261109/protocol.json'
DEFAULT = ROOT/'review/contact_paper_20261109/interface'
RIGID = Rotation.from_rotvec([0.37,-0.58,0.71]).as_matrix()


def coordinates(struct, state, chain, metric):
    seq = chain['chemical_sequence']
    geo.require(struct['sequences'][chain['label_chain']] == seq, 'Polymer chemistry differs')
    good, omitted = {}, {}
    for pos, mon in enumerate(seq, 1):
        try:
            points = geo.residue_xyz(struct,chain,pos,metric,state['assembly_id'])
        except ValueError as exc:
            if str(exc) not in {'missing_or_ambiguous_query_atom','query_atom_altloc_or_occupancy','unexpected_residue_atoms'}:
                raise
            omitted[pos] = str(exc)
            continue
        names = ['CA'] if metric=='CA' else ('N CA C O '+geo.SIDE[mon]).split()
        if pos==len(seq) and metric=='heavy':
            names.append('OXT')
        geo.require(len(names)==len(points), 'Atom inventory differs')
        good[pos] = list(zip(names,points))
    return good, omitted


def chain_arrays(residues,positions):
    points,ids,names = [],[],[]
    for pos in positions:
        for name, xyz in residues[pos]:
            ids.append(pos)
            points.append(xyz)
            names.append(name)
    return np.asarray(points), np.asarray(ids), names


def all_contacts(left,right,cutoff):
    x,p,_ = left
    y,q,_ = right
    sparse = cKDTree(x).sparse_distance_matrix(cKDTree(y),cutoff,output_type='coo_matrix')
    found = {tuple(sorted((int(p[i]),int(q[j])))) for i,j,d in zip(sparse.row,sparse.col,sparse.data) if d < cutoff}
    independent = set()
    for start in range(0,len(y),180):
        # Run opposite chain orientation and compare to the sparse enumeration.
        ij = np.argwhere(cdist(y[start:start+180],x) < cutoff)
        independent.update(tuple(sorted((int(q[start+i]),int(p[j])))) for i,j in ij)
    geo.require(found==independent,'Swapped dense and sparse contact maps differ')
    return found


def transition(a,b,n):
    return dict(gained=len(b-a),lost=len(a-b),retained=len(a&b),absent=n-len(a|b))


def bsa(arrays,points,rotate=False):
    model = Model.Model(0)
    for chain_id,(xyz,ids,names) in zip('AB',arrays):
        chain = Chain.Chain(chain_id)
        model.add(chain)
        for i,(x,pos,name) in enumerate(zip(xyz,ids,names)):
            key = (' ',int(pos),' ')
            if key not in chain:
                chain.add(Residue.Residue(key,'UNK',''))
            point = x@RIGID + [1.,-5.,8.] if rotate else x
            chain[key].add(Atom.Atom(name,point,0.,1.,' ',name,i,element=name[0]))
    sampler = ShrakeRupley(probe_radius=1.4,n_points=points,radii_dict=RADII)
    isolated = []
    for c in model:
        sampler.compute(c,level='C')
        isolated.append(float(c.sasa))
    sampler.compute(model,level='M')
    return dict(monomer_SASA_A2=isolated,dimer_SASA_A2=float(model.sasa),total_buried_A2=sum(isolated)-float(model.sasa))


def surface_control():
    def single(x):
        return np.array([[x,0.,0.]]),[1],['CA']
    overlap = bsa([single(0),single(4)],960)['total_buried_A2']
    separate = bsa([single(0),single(12)],960)['total_buried_A2']
    target = 4*math.pi*3.1*(3.1-2)
    geo.require(abs(overlap-target)<1.5 and abs(separate)<1e-8, 'Spherical-cap control failed')
    return dict(two_carbon_spheres_theory_A2=target,observed_A2=overlap,noninteracting_A2=separate)


def analyze(pair,questions):
    records = pair['states']
    seqs = [c['chemical_sequence'] for rec in records.values() for c in rec['chains']]
    geo.require(len(seqs)==4 and all(s==seqs[0] for s in seqs), 'Not a same-sequence homodimer')
    result = dict(pair_id=pair['pair_id'],protein_length=len(seqs[0]),metrics={},sources={})
    structures = {}
    for s,rec in records.items():
        path = geo.safe_path(TASKS,rec['path'])
        geo.require(sha256(path)==rec['sha256'], 'Coordinate file changed')
        structures[s] = geo.read_cif(path)
        geo.check_state_identity(structures[s]['doc'],rec)
        result['sources'][s] = dict(pdb_id=rec['pdb_id'],path=rec['path'],sha256=rec['sha256'],assembly_id=rec['assembly_id'],
                                   chain_operators=[[c['label_chain'],c['operation_id']] for c in rec['chains']])
    for metric,cutoff in [('CA',8.),('heavy',4.5)]:
        chains, reasons = {},{}
        for s in ('A','B'):
            chains[s],reasons[s] = [],[]
            for c in records[s]['chains']:
                good,bad = coordinates(structures[s],records[s],c,metric)
                chains[s].append(good)
                reasons[s].append(bad)
        common = sorted(set.intersection(*(set(chain) for states in chains.values() for chain in states)))
        n = len(common)*(len(common)+1)//2
        arrays = {s:[chain_arrays(c,common) for c in chains[s]] for s in ('A','B')}
        contacts = {s:all_contacts(*arrays[s],cutoff) for s in ('A','B')}
        a,b = contacts['A'],contacts['B']
        m = dict(positions=common,excluded_positions_by_state_chain=reasons,eligible_unordered_pairs=n,
                 counts=transition(a,b,n),A_contacts=len(a),B_contacts=len(b),gained_pairs=sorted(b-a),lost_pairs=sorted(a-b),
                 retained_pairs=sorted(a&b),union_jaccard=len(a&b)/len(a|b) if a|b else None)
        result['metrics'][metric] = m
        if metric == 'heavy':
            m['surface'] = {s:{k:bsa(arrays[s],p,rot) for k,p,rot in [('240',240,False),('960',960,False),('rotated960',960,True)]}
                            for s in ('A','B')}
            m['delta_total_buried_B_minus_A_A2'] = {k:m['surface']['B'][k]['total_buried_A2']-m['surface']['A'][k]['total_buried_A2']
                                                     for k in m['surface']['A']}
        else:
            matrices = {}
            for s in ('A','B'):
                d = cdist(arrays[s][0][0],arrays[s][1][0])
                matrices[s] = np.minimum(d,d.T)
            upper = np.triu(np.ones((len(common),len(common)),bool))
            da,db = matrices['A'],matrices['B']
            mask = upper & ((da<=7.5)|(da>=8.5)) & ((db<=7.5)|(db>=8.5))
            m['buffered'] = dict(pairs=int(mask.sum()),gained=int((mask&(da>=8)&(db<8)).sum()),
                                 lost=int((mask&(da<8)&(db>=8)).sum()),retained=int((mask&(da<8)&(db<8)).sum()),
                                 absent=int((mask&(da>=8)&(db>=8)).sum()))
            audit = []
            for q in questions:
                i,j = [common.index(p) for p in q['positions']]
                ds = {s:float(matrices[s][i,j]) for s in ('A','B')}
                label = geo.contact_label(ds['A'],ds['B'],'CA')
                geo.require(label==q['label'] and all(abs(ds[s]-q['distances_angstrom'][s])<1e-6 for s in ds),
                            'Mismatch on frozen interface query')
                audit.append(dict(question_id=q['question_id'],positions=q['positions'],distances_A=ds,label=label))
            m['frozen_questions'] = audit
    return result


def run(out):
    control = surface_control()
    groups = {}
    for q in read_jsonl(CASES):
        if q['pool']=='auxiliary_heldout' and q['task']=='interface':
            groups.setdefault(q['pair_id'],[]).append(q)
    geo.require(len(groups)==2 and sum(map(len,groups.values()))==19,'Cohort differs')
    pairs = {p['pair_id']:p for p in read_jsonl(TASKS/'pairs.jsonl') if p['pair_id'] in groups}
    rows = []
    for pid,qs in sorted(groups.items()):
        rows.append(analyze(pairs[pid],qs))
        print(pid,'complete',flush=True)
    write_jsonl(out/'pairs.jsonl',rows)
    dump(out/'summary.json', dict(pairs=len(rows),frozen_questions=19,control=control,protocol_sha256=sha256(PLAN),
         code_sha256=sha256(__file__),pairs_sha256=sha256(out/'pairs.jsonl'),sources={str(p.relative_to(ROOT)):sha256(p)
         for p in (CASES,TASKS/'pairs.jsonl',Path(geo.__file__))}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    run(parser.parse_args().output)
