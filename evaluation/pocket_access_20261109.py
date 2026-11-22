"""Reachability of annotated bound-ligand atom locations in paired deposited monomers."""
import argparse
from itertools import product
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.week2_pocket import RADII, fields, fit, map_site, read_atoms

PLAN = ROOT/'experiments/contact_paper_20261109/protocol.json'
COHORT = ROOT/'review/week2_20261025/pocket/candidate_decisions.jsonl'
UPSTREAM = ROOT/'data_manifest/upstream/cryptobench.json'
PILOT = ROOT/'data_manifest/pilot_manifest.jsonl'
DEFAULT = ROOT/'review/contact_paper_20261109/pocket'
STENCIL = ndimage.generate_binary_structure(3, 1)


def bound_ligand(entry, catalog):
    source = entry['source_candidate']
    matches = [r for r in catalog[source['pdb_A'].lower()]
               if r['holo_pdb_id'].upper() == source['pdb_B'] and
               r['holo_chain'] == source['reference_B']['chain'] and
               r['apo_chain'] == source['reference_A']['chain'] and r['uniprot_id'] == source['source_group'] and
               r['apo_pocket_selection'] == source['upstream_site_A'] and
               r['holo_pocket_selection'] == source['upstream_site_B']]
    identities = {(r['ligand'], r['ligand_chain'], str(r['ligand_index'])) for r in matches}
    if len(identities) != 1:
        raise ValueError('No unique source-annotated ligand instance')
    return next(iter(identities))


def atom_centers(doc, identity):
    columns = ['label_comp_id','auth_asym_id','auth_seq_id','pdbx_PDB_ins_code','label_asym_id','type_symbol',
               'label_atom_id','label_alt_id','occupancy','pdbx_PDB_model_num','Cartn_x','Cartn_y','Cartn_z']
    rows = [x for x in fields(doc, ['_atom_site.'+n for n in columns]) if x[:3] == identity and
            x[5] not in ('H','D') and x[9] == '1']
    if len(rows) < 2 or len({(x[3], x[4]) for x in rows}) != 1:
        raise ValueError('Missing or ambiguous deposited ligand')
    if len({x[6] for x in rows}) != len(rows) or any(x[7] not in ('.','?') or float(x[8]) != 1 for x in rows):
        raise ValueError('Alternative or partial ligand occupancy')
    names = [x[6] for x in rows]
    points = np.array([list(map(float, x[10:])) for x in rows])
    return names, points


def connected(free, verify):
    labels, _ = ndimage.label(free, structure=STENCIL)
    if not free[0,0,0] or any(not np.all(face) for face in
            (free[0],free[-1],free[:,0],free[:,-1],free[:,:,0],free[:,:,-1])):
        raise ValueError('Grid boundary is not exterior')
    exterior = labels == labels[0,0,0]
    if verify:
        seeds = np.zeros_like(free)
        seeds[0,0,0] = True
        check = ndimage.binary_propagation(seeds, structure=STENCIL, mask=free)
        if not np.array_equal(exterior, check):
            raise ValueError('Independent connectivity computations disagree')
    return exterior


def endpoint_access(xyz, radii, targets, spacing, probe, verify=False):
    center = targets.mean(axis=0)
    # Include a free exterior layer around the entire monomer and every query atom.
    all_xyz = np.vstack([xyz, targets])
    low = np.floor((all_xyz.min(axis=0)-center-7)/spacing).astype(int)
    high = np.ceil((all_xyz.max(axis=0)-center+7)/spacing).astype(int)
    origin = center + low*spacing
    free = np.ones(tuple(high-low+1), dtype=bool)
    axes = [origin[i]+spacing*np.arange(free.shape[i]) for i in range(3)]
    for pos, R in zip(xyz, radii+probe+0.5*math.sqrt(3)*spacing):
        lower = np.maximum(0, np.ceil((pos-R-origin)/spacing).astype(int))
        upper = np.minimum(free.shape, np.floor((pos+R-origin)/spacing).astype(int)+1)
        slices = tuple(slice(a,b) for a,b in zip(lower, upper))
        dx,dy,dz = [(axis[sl]-p)**2 for axis,sl,p in zip(axes,slices,pos)]
        free[slices] &= dx[:,None,None]+dy[None,:,None]+dz[None,None,:] >= R*R
    indices = tuple(np.rint((targets-origin)/spacing).astype(int).T)
    reachable = connected(free, verify)[indices]
    clearance = np.array([np.min(np.linalg.norm(xyz-p,axis=1)-radii) for p in targets])
    if np.any(reachable & (clearance < probe-1e-8)):
        raise ValueError('A certified endpoint intersects the protein')
    return dict(reachable=np.flatnonzero(reachable).tolist(), free_voxel=np.flatnonzero(free[indices]).tolist(),
                locally_clear=np.flatnonzero(clearance >= probe).tolist(), nearest_surface_A=clearance.tolist())


def controls():
    shell = np.ones((9,9,9), bool)
    shell[2:7,2:7,2:7] = False
    shell[3:6,3:6,3:6] = True
    if connected(shell, True)[4,4,4]:
        raise ValueError('Sealed cavity positive')
    shell[2,4,4] = True
    if not connected(shell, True)[4,4,4]:
        raise ValueError('Open channel missed')
    xyz = np.array([[0.,0.,0.],[0.,1.,0.]])
    targets = np.array([[0.,0.,0.],[10.,10.,10.]])
    radii = np.full(2,1.7)
    res = endpoint_access(xyz,radii,targets,.5,1.4,True)
    rot = np.array([[0,1,0],[0,0,1],[1,0,0]])
    shifted = endpoint_access(xyz@rot+3,radii,targets@rot+3,.5,1.4,True)
    if res['reachable'] != [1] or res['reachable'] != shifted['reachable']:
        raise ValueError('Endpoint collision or rigid-frame control failed')


def examine(entry, decision, catalog):
    holo = 'A' if entry['display_states_swapped'] else 'B'
    apo = 'B' if holo == 'A' else 'A'
    inventories = {}
    sources = {}
    for state in (apo,holo):
        path = ROOT/entry['raw_'+state]
        if sha256(path) != entry['raw_sha256_'+state]:
            raise ValueError('Changed raw CIF')
        sources[state] = dict(path=entry['raw_'+state], sha256=sha256(path))
        inventories[state] = read_atoms(path,entry['metadata_'+state]['label_chain'],entry['sequence_length'])
    site, _, problems = map_site(entry, inventories)
    if problems or site != decision['site_positions'] or not entry['chemical_sequence_identical']:
        raise ValueError('Coordinate or sequence mapping differs')
    base = dict(pair_id=entry['pair_id'], source_group=entry['source_candidate']['source_group'],
                apo_state=apo,holo_state=holo,sources=sources,biological_open_closed=None)
    try:
        ident = bound_ligand(entry,catalog)
        names, targets = atom_centers(inventories[holo]['doc'],ident)
    except ValueError as exc:
        return {**base,'status':'excluded','reason':str(exc)}, []
    base.update(ligand=dict(component=ident[0],auth_chain=ident[1],auth_seq=ident[2],
                            atoms=names,coordinates=targets.tolist()), fits={}, quality={})
    xyz, radii = {}, {}
    for state, inv in inventories.items():
        xyz[state] = np.array([point for point,_ in inv['atoms']])
        radii[state] = np.array([RADII[e] for _,e in inv['atoms']])
        base['quality'][state] = dict(full_chain_absent_residues=sum(v==['ALL_ATOMS_UNRESOLVED'] for v in inv['missing'].values()),
                                      incomplete_residues=len(inv['missing']),ambiguous_residues=len(inv['ambiguous']))
    ca = {s:inv['ca'] for s,inv in inventories.items()}
    common = sorted((set(ca[apo]) & set(ca[holo]))-set(site))
    local = [p for p in common if np.linalg.norm(ca[holo][p]-targets.mean(axis=0))<=16]
    rows = []
    holo_results = {}
    for method,anchors in [('local',local),('global',common)]:
        if len(anchors)<6:
            base['fits'][method] = dict(status='insufficient_anchors', positions=anchors)
            continue
        ref = np.array([ca[holo][p] for p in anchors])
        mov = np.array([ca[apo][p] for p in anchors])
        rotation,translation,error = fit(ref,mov)
        aligned = xyz[apo]@rotation+translation
        base['fits'][method] = dict(positions=anchors, RMSD_A=float(np.sqrt(np.mean(np.sum((mov@rotation+translation-ref)**2,axis=1)))),
                                   independent_error_A=error, rotation=rotation.tolist(), translation=translation.tolist())
        for step,probe in product([.5,.75],[1.2,1.4,1.6]):
            verify = step == .5 and probe == 1.4
            if (step,probe) not in holo_results:
                holo_results[step,probe] = endpoint_access(xyz[holo],radii[holo],targets,step,probe,verify)
            a = endpoint_access(aligned,radii[apo],targets,step,probe,verify)
            b = holo_results[step,probe]
            rows.append(dict(pair_id=entry['pair_id'],alignment=method,spacing_A=step,probe_A=probe,
                             targets=len(names),apo=a,holo=b,delta_reachable_holo_minus_apo=len(b['reachable'])-len(a['reachable'])))
    primary = next((r for r in rows if r['alignment']=='local' and r['spacing_A']==.5 and r['probe_A']==1.4),None)
    base['status'] = 'measured' if primary else 'primary_unavailable'
    if primary:
        deltas = [r['delta_reachable_holo_minus_apo'] for r in rows]
        base['primary'] = {s:{k:len(primary[s][k]) for k in ('locally_clear','free_voxel','reachable')} for s in ('apo','holo')}
        base['sensitivity_delta_range_counts'] = [min(deltas),max(deltas)]
    return base, rows


def run(out):
    controls()
    catalog = load(UPSTREAM)
    entries = {r['pair_id']:r for r in read_jsonl(PILOT)}
    cohort = read_jsonl(COHORT)
    if len(cohort)!=10 or len({r['pair_id'] for r in cohort})!=10:
        raise ValueError('Historical pocket cohort changed')
    identities, rows = [], []
    for decision in cohort:
        pair, measures = examine(entries[decision['pair_id']],decision,catalog)
        identities.append(pair)
        rows.extend(measures)
        print(pair['pair_id'],pair['status'],len(measures),flush=True)
    write_jsonl(out/'pairs.jsonl', identities)
    write_jsonl(out/'measurements.jsonl',rows)
    dump(out/'summary.json', dict(candidates=len(identities),source_groups=len({p['source_group'] for p in identities}),
         measured=sum(p['status']=='measured' for p in identities),conditions=len(rows),strict_open_closed_labels=0,
         pocket_model_accuracy=None, frozen_scope_hash=sha256(PLAN), source_hashes={p.name:sha256(p) for p in (PILOT,COHORT,UPSTREAM)},
         code_sha256=sha256(__file__), files={p:sha256(out/p) for p in ('pairs.jsonl','measurements.jsonl')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    run(parser.parse_args().output)
