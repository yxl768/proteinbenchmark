"""Recheck every measurable ligand-copy site against the deposited coordinates."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256 as hash_bytes
from itertools import product
from math import dist, isclose

import numpy as np
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation.pocket_atom_audit_20261113 import atoms
from evaluation.strict_pocket_audit_20261114 import chemical_sequence, independent_grid, obstructions, state

NAME = 'strict_remaining_ligand_copies_20261121'
OUT = ROOT / 'review' / NAME
atom_rows = lru_cache(maxsize=12)(atoms)


@lru_cache(maxsize=16)
def environments(pdb, chain):
    return obstructions(state(pdb, chain))


def aperture(rows, label, patches):
    coords = defaultdict(list)
    for atom in rows:
        if atom['label_asym_id'] == label and atom['label_atom_id'] == 'CA' and atom['label_seq_id'].isdigit():
            coords[int(atom['label_seq_id'])].append(atom['xyz'])
    centers = []
    for patch in patches:
        assert all(len(coords[pos]) == 1 for pos in patch)
        centers.append(np.mean([coords[pos][0] for pos in patch], axis=0))
    return dist(*centers)


def run():
    all_rows = read_jsonl(OUT/'geometry_cases.jsonl')
    records = [row for row in all_rows if row.get('checks')]
    measured = defaultdict(list)
    for row in read_jsonl(OUT/'measurements.jsonl'):
        measured[row['site_id']].append(row)
    assert set(measured) == {row['candidate']['site_sampling_sha256'] for row in records}
    cache = {}; verified = []
    for row in records:
        c = row['candidate']; sid = c['site_sampling_sha256']; instance = c['ligand_instance']
        inputs = row['provenance']; aperture_by_state = {}; chemistry = {}; parsed = {}
        for side, prov in inputs.items():
            path = ROOT/prov['path']; assert sha256(path) == prov['sha256']
            parsed[side] = atom_rows(path)
            chemistry[side] = chemical_sequence(path, prov['label_chain'])
            aperture_by_state[side] = aperture(parsed[side], prov['label_chain'], row['aperture_patches'])
            assert abs(aperture_by_state[side]-row['aperture'][side]) < 1e-8
        assert chemistry['R'] == chemistry['T']
        ligand = {a['label_atom_id']:a for a in parsed['R'] if a['label_asym_id']==instance['label_asym_id']
                  and a['auth_asym_id']==instance['auth_chain'] and a['auth_seq_id']==str(instance['auth_seq_id'])
                  and a['label_comp_id']==instance['CCD']}
        names = instance['atom_names']
        assert len(ligand)==len(names)==len(set(names)) and set(names)==set(ligand)
        assert all(a['label_alt_id'] in {'.','?'} and float(a['occupancy'])==1 for a in ligand.values())
        targets = np.array([ligand[atom]['xyz'] for atom in names]); assert dist(targets.mean(0),row['center']) < 1e-8
        change = aperture_by_state['T'] - aperture_by_state['R']; sign = 1 if change > 0 else -1
        assert abs(change-row['delta_aperture']) < 1e-8
        env = {'R':environments(c['holo'],c['holo_chain']), 'T':environments(c['apo'],c['apo_chain'])}
        expected = {(fit,r,t,h,p) for fit,r,t,h,p in product(('global','local_anchor'),env['R'],env['T'],(.5,.75),(1.2,1.4,1.6)) if (r=='chain')==(t=='chain')}
        comparisons = measured[sid]
        assert len(comparisons)==len(expected) and {(m['alignment'],m['R_env'],m['T_env'],m['spacing'],m['probe']) for m in comparisons}==expected
        concordance = []; margins = []; grid_comparisons = 0
        for m in comparisons:
            volume = m['T']['connected_A3'] - m['R']['connected_A3']
            fraction = abs(volume)/max(m['R']['connected_A3'],m['T']['connected_A3'],1e-8)
            ends = len(m['T']['endpoints']) - len(m['R']['endpoints'])
            mc = m['T']['mc_free_A3'] - m['R']['mc_free_A3']
            assert volume==m['delta_connected_A3'] and isclose(fraction,m['relative']) and ends==m['delta_endpoints'] and isclose(mc,m['delta_mc'])
            concordance.append(all(sign*v>0 for v in (volume,ends,mc)))
            if (m['spacing'],m['probe']) != (.5,1.4):continue
            margins.append((sign*volume,fraction))
            fit = row['fits'][m['alignment']]
            for side in ('R','T'):
                xyz, radii = env[side][m[side+'_env']]
                if side=='T':xyz=xyz@np.array(fit['rotation'])+np.array(fit['translation'])
                key=tuple(hash_bytes(x.tobytes()).digest() for x in (targets,xyz,radii))
                if key not in cache:cache[key]=independent_grid(xyz,radii,targets)
                val=cache[key]
                assert val['connected_A3']==m[side]['connected_A3'] and val['endpoints']==m[side]['endpoints']
                grid_comparisons+=1
        assert margins
        threshold = {(v,f):all(delta>=v and rel>=f for delta,rel in margins) for v,f in ((40,.15),(50,.20),(60,.25))}
        assert all(value==row['thresholds'][str(k)] for k,value in threshold.items())
        assert threshold[50,.20]==row['checks']['primary_volume'] and all(concordance)==row['checks']['directions_all']
        verified.append(dict(site=sid,pdb_pair=[c['holo'],c['apo']],aperture=aperture_by_state,
            grid_settings=len(comparisons),primary_grid_side_comparisons=grid_comparisons,
            primary_volume=threshold[50,.20],all_directions=all(concordance)))
        print('INDEPENDENT_GRID',len(verified),'/',len(records),flush=True)
    write_jsonl(OUT/'independent_grid_sites.jsonl',verified)
    result=dict(complete=True,registered_candidates=len(load(ROOT/'experiments'/NAME/'source_sample.json')),
        recomputed_aperture_sites=len(verified),unique_primary_KD_tree_grids=len(cache),
        primary_grid_state_comparisons=sum(r['primary_grid_side_comparisons'] for r in verified),
        parameter_comparisons=sum(r['grid_settings'] for r in verified),settings_per_site=dict(Counter(r['grid_settings'] for r in verified)),
        primary_volume_pass=sum(r['primary_volume'] for r in verified),directional_agreement_pass=sum(r['all_directions'] for r in verified),
        geometry_sha256=sha256(OUT/'geometry_cases.jsonl'),measurements_sha256=sha256(OUT/'measurements.jsonl'),
        site_audit_sha256=sha256(OUT/'independent_grid_sites.jsonl'),implementation_sha256=sha256(__file__))
    dump(OUT/'independent_grid_summary.json',result);print(result,flush=True)


if __name__=='__main__':
    run()
