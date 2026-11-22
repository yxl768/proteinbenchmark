"""Week 2: audit and quarantine fixed-ROI ambiguity, without cavity claims.

Only the original pilot is read. This reruns deposited-atom geometry rather than
promoting historical spherical free-space numbers to biological pocket labels.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SVDSuperimposer import SVDSuperimposer

from .io import ROOT, dump, load, read_jsonl, sha256, stamp, write_jsonl

RADII = {'C': 1.70, 'N': 1.55, 'O': 1.52, 'S': 1.80}
SIDE = dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
    ['CB', 'CB CG CD NE CZ NH1 NH2', 'CB CG ND2 OD1', 'CB CG OD1 OD2', 'CB SG',
     'CB CG CD OE1 NE2', 'CB CG CD OE1 OE2', '', 'CB CG ND1 CD2 CE1 NE2',
     'CB CG1 CG2 CD1', 'CB CG CD1 CD2', 'CB CG CD CE NZ', 'CB CG SD CE',
     'CB CG CD1 CD2 CE1 CE2 CZ', 'CB CG CD', 'CB OG', 'CB OG1 CG2',
     'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2', 'CB CG CD1 CD2 CE1 CE2 CZ OH',
     'CB CG1 CG2']))
SEED = 20261025
MC_PROPOSALS = 65536
ALPHA = .01


def fields(doc, names):
    return zip(*(doc[name] for name in names))


def read_atoms(path, label, sequence_length):
    """Keep all deposited target heavy atoms; never silently select an altloc."""
    doc = MMCIF2Dict(str(path))
    names = ['label_asym_id', 'label_seq_id', 'label_atom_id', 'label_comp_id',
             'label_alt_id', 'pdbx_PDB_model_num', 'occupancy', 'type_symbol',
             'Cartn_x', 'Cartn_y', 'Cartn_z', 'id']
    atoms, metadata, by_pos = [], [], {}
    for chain, pos, atom, mon, alt, model, occ, element, x, y, z, identifier in fields(doc, ['_atom_site.'+v for v in names]):
        if model != '1' or element in ('H', 'D') or chain != label or not pos.isdigit():
            continue
        p = int(pos)
        xyz = np.array([float(x), float(y), float(z)])
        if not np.all(np.isfinite(xyz)) or not math.isfinite(float(occ)):
            raise ValueError('NONFINITE_ATOM')
        record = {'sequence_position': p, 'atom_name': atom, 'component': mon, 'altloc': alt,
                  'occupancy': float(occ), 'element': element, 'atom_site_id': identifier}
        atoms.append((xyz, element)); metadata.append(record)
        by_pos.setdefault(p, []).append((xyz, record))
    missing, ambiguous, unexpected, ca = {}, {}, {}, {}
    for p in range(1, sequence_length+1):
        records = by_pos.get(p, [])
        if not records:
            missing[p] = ['ALL_ATOMS_UNRESOLVED']; continue
        mons = {r['component'] for _, r in records}
        observed = [r['atom_name'] for _, r in records]
        if len(mons) != 1 or next(iter(mons)) not in SIDE:
            missing[p] = ['UNSUPPORTED_RESIDUE']; continue
        expected = set(('N CA C O '+SIDE[next(iter(mons))]).split())
        if expected-set(observed): missing[p] = sorted(expected-set(observed))
        optional_terminal = {'OXT'} if p == sequence_length else set()
        extra = set(observed)-expected-optional_terminal
        if extra: unexpected[p] = sorted(extra)
        if len(set(observed)) != len(observed) or any(r['altloc'] not in ('.', '?') or r['occupancy'] != 1 for _, r in records):
            ambiguous[p] = ['ALTERNATE_OR_NONUNIT_OCCUPANCY']
        candidates = [xyz for xyz, r in records if r['atom_name'] == 'CA' and r['altloc'] in ('.', '?') and r['occupancy'] == 1]
        if len(candidates) == 1: ca[p] = candidates[0]
    # Independent CIF parser: same raw records, not normalized-cache coordinates.
    block = gemmi.cif.read_file(str(path)).sole_block()
    table = block.find('_atom_site.', names)
    independently = []
    for row in table:
        chain, pos, atom, mon, alt, model, occ, element, x, y, z, identifier = list(row)
        if model == '1' and element not in ('H', 'D') and chain == label and pos.isdigit():
            independently.append((identifier, [float(x), float(y), float(z)], element))
    if len(independently) != len(atoms): raise ValueError('INDEPENDENT_ATOM_COUNT_MISMATCH')
    maxerr = 0.
    for (xyz, element), meta, (identifier, other, other_element) in zip(atoms, metadata, independently):
        if element != other_element or identifier != meta['atom_site_id']: raise ValueError('INDEPENDENT_ATOM_ID_MISMATCH')
        maxerr = max(maxerr, math.dist(xyz, other))
    if maxerr > 1e-10: raise ValueError('INDEPENDENT_COORDINATE_MISMATCH')
    return {'atoms': atoms, 'metadata': metadata, 'by_pos': by_pos, 'missing': missing,
            'ambiguous': ambiguous, 'unexpected': unexpected, 'ca': ca, 'doc': doc, 'independent_coordinate_max_error': maxerr}


def map_site(entry, inventories):
    result, evidence = {}, {}
    for state in ('A', 'B'):
        upstream = ('B' if state == 'A' else 'A') if entry['display_states_swapped'] else state
        tokens = entry['source_candidate']['upstream_site_'+upstream]
        doc = inventories[state]['doc']; label = entry['metadata_'+state]['label_chain']
        lookup = {}
        names = ['asym_id', 'seq_id', 'pdb_strand_id', 'pdb_seq_num', 'pdb_ins_code']
        for chain, pos, auth_chain, number, ins in fields(doc, ['_pdbx_poly_seq_scheme.'+v for v in names]):
            if chain != label: continue
            key = auth_chain+'_'+number+('' if ins in ('.', '?') else ins)
            lookup.setdefault(key, []).append(int(pos))
        evidence[state] = [{'source_token': token, 'mapped_positions': lookup.get(token, [])} for token in tokens]
        if any(len(v['mapped_positions']) != 1 for v in evidence[state]):
            return None, evidence, ['SITE_MAPPING_UNAVAILABLE_OR_AMBIGUOUS']
        result[state] = sorted({v['mapped_positions'][0] for v in evidence[state]})
    if result['A'] != result['B'] or len(result['A']) < 2:
        return None, evidence, ['SITE_POSITIONS_DIFFER']
    return result['A'], evidence, []


def fit(reference, moving):
    if reference.ndim != 2 or reference.shape != moving.shape or reference.shape[1] != 3 or not np.all(np.isfinite(reference)) or not np.all(np.isfinite(moving)):
        raise ValueError('INVALID_ALIGNMENT_COORDINATES')
    if len(reference) < 3 or min(np.linalg.matrix_rank(reference-reference.mean(0)),np.linalg.matrix_rank(moving-moving.mean(0))) < 2:
        raise ValueError('INSUFFICIENT_NONCOLLINEAR_ALIGNMENT_ANCHORS')
    ac, bc = reference.mean(0), moving.mean(0)
    u, _, vt = np.linalg.svd((moving-bc).T@(reference-ac)); d = np.eye(3)
    d[-1, -1] = np.linalg.det(u@vt); r = u@d@vt; t = ac-bc@r
    check = SVDSuperimposer(); check.set(reference, moving); check.run(); rr, tt = check.get_rotran()
    error = float(np.max(np.abs(moving@r+t-(moving@rr+tt))))
    if error > 1e-9 or not math.isclose(float(np.linalg.det(r)), 1., abs_tol=1e-10):
        raise ValueError('ALIGNMENT_INDEPENDENT_CHECK_FAILED')
    return r, t, error


def free_primary(points, atoms, probe):
    answer = np.ones(len(points), dtype=bool)
    for xyz, element in atoms:
        if element not in RADII: raise ValueError('UNSUPPORTED_OBSTACLE_ELEMENT')
        answer &= np.sum((points-xyz)**2, axis=1) >= (RADII[element]+probe)**2
    return answer


def free_independent(points, atoms, probe):
    """Different traversal and distance implementation; no call to free_primary."""
    if not atoms: return np.ones(len(points), dtype=bool)
    xyz = np.array([a[0] for a in atoms]); radii = np.array([RADII[a[1]]+probe for a in atoms])
    answer = np.empty(len(points), dtype=bool)
    for start in range(0, len(points), 256):
        distances = np.linalg.norm(points[start:start+256, None, :]-xyz[None, :, :], axis=2)
        answer[start:start+256] = np.all(distances >= radii[None, :], axis=1)
    return answer


def verify_masks(points, atoms, probe, primary):
    other = free_independent(points, atoms, probe)
    differing = int(np.count_nonzero(primary != other))
    indexes = np.unique(np.linspace(0, len(points)-1, min(257, len(points)), dtype=int))
    scalar_diff = 0
    for i in indexes:
        expected = all(math.dist(points[i], xyz) >= RADII[element]+probe for xyz, element in atoms)
        scalar_diff += int(expected != bool(primary[i]))
    return {'full_mask_mismatches': differing, 'scalar_sample_points': len(indexes), 'scalar_mismatches': scalar_diff}


def grid_points(center, radius, spacing):
    if np.shape(center) != (3,) or not np.all(np.isfinite(center)) or not np.all(np.isfinite([radius,spacing])) or radius <= 0 or spacing <= 0:
        raise ValueError('Invalid grid parameters')
    extent = math.floor(radius/spacing)
    indexes = np.array([(i,j,k) for i in range(-extent, extent+1) for j in range(-extent, extent+1)
                        for k in range(-extent, extent+1) if spacing**2*(i*i+j*j+k*k) <= radius**2])
    return center+indexes*spacing


def paired_mc(mask_a, mask_b, radius):
    if mask_a.ndim != 1 or mask_b.ndim != 1 or mask_a.dtype != bool or mask_b.dtype != bool or len(mask_a) != len(mask_b) or len(mask_a) < 2:
        raise ValueError('Invalid paired MC observations')
    if not math.isfinite(radius) or radius <= 0: raise ValueError('Invalid MC radius')
    volume = 4*math.pi*radius**3/3
    difference = mask_b.astype(float)-mask_a.astype(float)
    delta = float(volume*difference.mean())
    standard_error = float(volume*difference.std(ddof=1)/math.sqrt(len(difference)))
    # Hoeffding bound for independent samples of a variable in [-1,1].
    # Covers zero observed differences; a zero plug-in variance is not certainty.
    bound = volume*math.sqrt(2*math.log(2/ALPHA)/len(difference))
    return {'delta_B_minus_A_angstrom3': delta, 'paired_standard_error_angstrom3': standard_error,
            'confidence_level': 1-ALPHA, 'finite_sample_Hoeffding_interval_angstrom3': [delta-bound, delta+bound],
            'interval_scope': 'MC sampling only; excludes experimental coordinate uncertainty and model inadequacy',
            'accepted_sphere_points': len(difference), 'sampled_changed_points': int(np.count_nonzero(difference)),
            'volumes_angstrom3': {'A': float(volume*mask_a.mean()), 'B': float(volume*mask_b.mean())}}


def classify(grid_deltas, interval, deadband, verified=True):
    if not len(grid_deltas) or len(interval) != 2 or not np.all(np.isfinite(list(grid_deltas)+list(interval)+[deadband])) or deadband < 0 or interval[0] > interval[1]:
        raise ValueError('Invalid numerical classification evidence')
    if not verified: return 'quarantine', None, ['INDEPENDENT_RECOMPUTATION_MISMATCH']
    values = list(grid_deltas)+list(interval)
    nonzero_signs = {int(np.sign(x)) for x in list(grid_deltas)+[sum(interval)/2] if abs(x) > 1e-9}
    reasons = ['METHOD_DIRECTION_CONFLICT'] if len(nonzero_signs) > 1 else []
    low, high = min(values), max(values)
    if reasons: return 'quarantine', None, reasons
    if low > deadband: return 'accept', 'increased', []
    if high < -deadband: return 'accept', 'decreased', []
    if low >= -deadband and high <= deadband: return 'accept', 'approximately_stable', []
    return 'quarantine', None, ['NUMERIC_INTERVAL_OVERLAPS_DECISION_BOUNDARY']


def measurement(inventories, site, reference, alignment, radius, probe):
    moving = 'B' if reference == 'A' else 'A'
    ca = {s: inventories[s]['ca'] for s in ('A', 'B')}
    if any(p not in ca[s] for s in ('A', 'B') for p in site):
        return {'numeric_status': 'unavailable', 'status': 'quarantine', 'reason_codes': ['SITE_CA_MISSING_OR_AMBIGUOUS']}
    center = np.mean([ca[reference][p] for p in site], axis=0)
    anchors = sorted(set(ca['A']) & set(ca['B'])-set(site))
    if alignment == 'local_non_site_8_to14A':
        anchors = [p for p in anchors if 8 <= math.dist(ca[reference][p], center) <= 14]
    try:
        rot, trans, fit_error = fit(np.array([ca[reference][p] for p in anchors]), np.array([ca[moving][p] for p in anchors]))
    except ValueError as e:
        return {'numeric_status': 'unavailable', 'status': 'quarantine', 'reason_codes': [str(e)]}
    aligned = {reference: inventories[reference]['atoms'], moving: [(x@rot+trans,e) for x,e in inventories[moving]['atoms']]}
    result = {'reference_state': reference, 'alignment': alignment, 'anchor_positions': anchors,
              'center': center.tolist(), 'radius_angstrom': radius, 'probe_radius_angstrom': probe,
              'independent_alignment_max_error_angstrom': fit_error,
              'rotation': rot.tolist(), 'translation': trans.tolist(),
              'anchor_RMSD_angstrom': float(np.sqrt(np.mean(np.sum((np.array([ca[moving][p] for p in anchors])@rot+trans-
                                                                   np.array([ca[reference][p] for p in anchors]))**2, axis=1))))}
    atom_issues, all_unresolved, local_partial = {}, {}, {}
    for state in ('A', 'B'):
        all_unresolved[state] = sorted(p for p,v in inventories[state]['missing'].items() if v == ['ALL_ATOMS_UNRESOLVED'])
        # The added 10 A is a conservative alert radius for absent side chains;
        # not an imputation or a proof that unresolved remote residues are safe.
        possible = set()
        for (xyz,_), meta in zip(aligned[state], inventories[state]['metadata']):
            if math.dist(xyz, center) <= radius+probe+1.8+10:
                possible.add(meta['sequence_position'])
        bad = set(inventories[state]['missing']) | set(inventories[state]['ambiguous']) | set(inventories[state]['unexpected'])
        local_partial[state] = sorted((possible | set(site)) & bad)
        atom_issues[state] = {'local_incomplete_or_ambiguous_positions': local_partial[state],
                             'fully_unresolved_positions_anywhere': all_unresolved[state],
                             'unexpected_standard_residue_atom_names': inventories[state]['unexpected']}
    result['atom_quality'] = atom_issues
    obstacles = {s: [(x,e) for x,e in values if math.dist(x,center) <= radius+probe+max(RADII.values())] for s,values in aligned.items()}
    measurements, validations, deltas, grid_se3 = {}, [], [], []
    r = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]); t = np.array([12.25,-7.5,3.125])
    for spacing in (1., .75, .5):
        points = grid_points(center, radius, spacing); masks = {}
        for s in ('A', 'B'):
            masks[s] = free_primary(points, obstacles[s], probe)
            validations.append({'method': 'grid', 'spacing': spacing, 'state': s, **verify_masks(points, obstacles[s], probe, masks[s])})
            grid_se3.append({'state':s,'spacing':spacing,'mismatches':int(np.count_nonzero(
                free_primary(points@r+t,[(x@r+t,e) for x,e in obstacles[s]],probe) != masks[s]))})
        values = {s: float(masks[s].sum()*spacing**3) for s in ('A','B')}
        delta = values['B']-values['A']; deltas.append(delta)
        measurements[str(spacing)] = {'volumes_angstrom3': values, 'delta_B_minus_A_angstrom3': delta, 'points': len(points)}
    rng = np.random.default_rng(SEED); proposal = rng.uniform(-radius, radius, (MC_PROPOSALS, 3))
    points = proposal[np.sum(proposal**2, axis=1) <= radius**2]+center
    masks = {s: free_primary(points, obstacles[s], probe) for s in ('A','B')}
    for s in ('A','B'): validations.append({'method':'MC', 'state':s, **verify_masks(points, obstacles[s], probe, masks[s])})
    mc = paired_mc(masks['A'], masks['B'], radius)
    # Joint SE(3): move atoms, center, grid axes AND the MC sample cloud.
    se3_mismatches = {s:int(np.count_nonzero(free_primary(points@r+t, [(x@r+t,e) for x,e in obstacles[s]], probe) != masks[s])) for s in ('A','B')}
    verified = not any(v['full_mask_mismatches'] or v['scalar_mismatches'] for v in validations) and not any(se3_mismatches.values()) and not any(v['mismatches'] for v in grid_se3)
    deadband = max(5., .02*4*math.pi*radius**3/3)
    numeric_status, label, numeric_reasons = classify(deltas, mc['finite_sample_Hoeffding_interval_angstrom3'], deadband, verified)
    reasons = list(numeric_reasons)
    if any(local_partial.values()): reasons.append('LOCAL_HEAVY_ATOMS_MISSING_ALTERNATE_OR_PARTIAL_OCCUPANCY')
    if any(all_unresolved.values()): reasons.append('UNRESOLVED_RESIDUE_LOCATION_NOT_EXCLUDED_FROM_ROI')
    result.update(numeric_status='verified' if verified else 'mismatch', grid=measurements, paired_MC=mc,
                  validations=validations, joint_SE3_mask_mismatches=se3_mismatches,
                  joint_SE3_grid_mask_mismatches=grid_se3,
                  coordinate_proxy_decision={'status':numeric_status, 'label':label, 'reason_codes':numeric_reasons},
                  status='quarantine' if reasons else 'accept', label=None if reasons else label, reason_codes=reasons,
                  numerical_deadband_angstrom3=deadband,
                  center_free={s:bool(free_primary(np.array([center]),obstacles[s],probe)[0]) for s in ('A','B')})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'review/week2_20261025/pocket')
    args = parser.parse_args(argv); out = args.out.resolve()
    if out.exists() and any(out.iterdir()): raise SystemExit('Refusing to overwrite an existing audit; use a fresh --out directory')
    entries = [r for r in read_jsonl(ROOT/'data_manifest/pilot_manifest.jsonl') if r['source']=='CryptoBench']
    old = read_jsonl(ROOT/'experiments/geometry_extension_dev_v1/site_results.jsonl')
    sensitivity_pairs = {r['pair_id'] for r in old if 'ROI_measurements' in r}
    protocol = {'created_at_utc':stamp(), 'scope':'original 10 CryptoBench pilot candidates; no held-out data or model outputs',
       'task_scope':'fixed spherical ROI free volume of deposited target-monomer heavy atoms',
       'not_validated':['segmented cavity volume','bulk-solvent/entrance accessibility','overall pocket opening','affinity','ligand binding'],
       'radii_angstrom':RADII, 'ligand_policy':'remove ALL non-target atoms in both states, including ligands, water and other chains',
       'ligand_occupancy_is_not_label':True, 'missing_atom_policy':'never impute; retain diagnostic measurement but quarantine affected/unknown positions',
       'fully_missing_residue_policy':'quarantine if even one residue is fully unresolved, because its ROI location is unproven',
       'atom_template_scope':'standard internal residue heavy atoms; terminal OXT optional only at final full-sequence position; unexpected atoms flagged; does not establish terminal protonation/chemical equivalence',
       'alignment':'proper common-CA non-site Kabsch; local sensitivity fixed 8..14 A in reference frame; no per-state ROI ranking',
       'base':{'radius':6.,'probe':1.4,'reference':'A','alignment':'global_non_site'},
       'sensitivity':{'pairs':sorted(sensitivity_pairs),'radii':[4.,6.,8.],'probes':[.5,1.4,2.],
                      'alignments':['global_non_site','local_non_site_8_to14A'],'reverse_reference_base':True},
       'grid_spacings':[1.,.75,.5], 'MC_seed':SEED, 'MC_proposals':MC_PROPOSALS,
       'MC_sampling':'same independent uniform-sphere draws shared across states, paired difference; 99% finite-sample Hoeffding interval',
       'MC_multiple_comparisons':'interval is per protocol; no simultaneous confidence or familywide claim',
       'decision':'all grid deltas and MC interval must lie in one region, signed method conflict quarantined; no majority vote',
       'deadband':'max(5 A^3, 2 percent of analytic ROI sphere volume), operational development tolerance only',
       'experimental_uncertainty':'resolution is metadata, not a coordinate-error distribution; no inferred experimental confidence interval',
       'SE3':'rotate/translate original sample cloud and atoms together; regenerating a world-axis grid is a different discretization',
       'formal_test_used':False, 'model_calls':0}
    sources = {'data_manifest/pilot_manifest.jsonl':sha256(ROOT/'data_manifest/pilot_manifest.jsonl'),
               'conformation_grounding/week2_pocket.py':sha256(Path(__file__))}
    for relative in ['experiments/geometry_extension_dev_v1/site_results.jsonl',
                     'experiments/geometry_extension_dev_v1/results.lock.json',
                     'experiments/ROI_parameter_sensitivity_dev_v1/measurements.jsonl',
                     'experiments/ROI_parameter_sensitivity_dev_v1/results.lock.json']:
        sources[relative] = sha256(ROOT/relative)
    for entry in entries:
        for s in ('A','B'):
            rel = entry['raw_'+s]
            if sha256(ROOT/rel) != entry['raw_sha256_'+s]: raise ValueError('Frozen raw source changed: '+rel)
            sources[rel] = entry['raw_sha256_'+s]
    dump(out/'protocol.json', protocol); dump(out/'input_hashes.json', sources)
    rows, decisions = [], []
    for entry in entries:
        inventories = {s:read_atoms(ROOT/entry['raw_'+s],entry['metadata_'+s]['label_chain'],entry['sequence_length']) for s in ('A','B')}
        site, mapping, errors = map_site(entry, inventories)
        audit = {'pair_id':entry['pair_id'], 'source_tokens_mapping':mapping, 'site_positions':site,
                 'mapping_reason_codes':errors, 'source_pdb':{s:entry['raw_'+s] for s in ('A','B')},
                 'resolution_angstrom':{s:entry['metadata_'+s].get('resolution_angstrom') for s in ('A','B')},
                 'independent_atom_coordinate_max_error':max(v['independent_coordinate_max_error'] for v in inventories.values()),
                 'chemical_sequence_identical':entry['chemical_sequence_identical'],
                 'pocket_interpretation':{'status':'quarantine','label':None,
                    'reason_codes':['NOT_CAVITY_SEGMENTATION','NO_VALIDATED_INTERIOR_POINT_OR_ENTRANCE','MONOMER_ONLY_ENVIRONMENT_REMOVED']}}
        if site:
            specifications = [('A','global_non_site',6.,1.4)]
            if entry['pair_id'] in sensitivity_pairs:
                specifications = [('A',a,r,p) for a in ('global_non_site','local_non_site_8_to14A') for r in (4.,6.,8.) for p in (.5,1.4,2.)]
                specifications.append(('B','global_non_site',6.,1.4))
            pair_rows = []
            for ref, align, radius, probe in specifications:
                row = {'pair_id':entry['pair_id'],'protocol_id':f'{ref}/{align}/R{radius}/P{probe}',
                       'task_scope':protocol['task_scope'], **measurement(inventories,site,ref,align,radius,probe)}
                rows.append(row); pair_rows.append(row)
            directions = {r['coordinate_proxy_decision']['label'] for r in pair_rows if r.get('coordinate_proxy_decision',{}).get('label') in ('increased','decreased')}
            audit['parameter_direction_conflict'] = len(directions)>1
            audit['numeric_protocol_counts'] = dict(Counter(r['numeric_status'] for r in pair_rows))
            audit['benchmark_protocol_counts'] = dict(Counter(r['status'] for r in pair_rows))
            audit['all_protocol_reason_codes'] = sorted({v for r in pair_rows for v in r['reason_codes']})
            if audit['parameter_direction_conflict']: audit['pocket_interpretation']['reason_codes'].append('PARAMETER_DIRECTION_CONFLICT')
            if any(not all(r.get('center_free',{}).values()) for r in pair_rows if 'center_free' in r):
                audit['pocket_interpretation']['reason_codes'].append('ROI_CENTER_BLOCKED_IN_SOME_PROTOCOLS')
        decisions.append(audit)
        print(entry['pair_id'], 'audited', flush=True)
    write_jsonl(out/'measurements.jsonl', rows); write_jsonl(out/'candidate_decisions.jsonl', decisions)
    # Preserve the historical disagreement examples explicitly, without relabeling them.
    historical = read_jsonl(ROOT/'experiments/ROI_parameter_sensitivity_dev_v1/measurements.jsonl')
    conflicts = [r for r in historical if r.get('two_method_direction_agreement') is False]
    write_jsonl(out/'historical_method_disagreements.jsonl', conflicts)
    computed = [r for r in rows if 'paired_MC' in r]
    summary = {'created_at_utc':stamp(),'candidates':len(decisions),'same_site_mapped':sum(bool(r['site_positions']) for r in decisions),
       'protocols':len(rows),'recomputed_protocols':len(computed),
       'numeric_status_counts':dict(Counter(r['numeric_status'] for r in rows)),
       'coordinate_proxy_decisions':dict(Counter(r['coordinate_proxy_decision']['status'] for r in computed)),
       'coordinate_proxy_labels':dict(Counter(r['coordinate_proxy_decision']['label'] for r in computed)),
       'benchmark_admission_counts':dict(Counter(r['status'] for r in rows)),
       'reason_code_counts':dict(Counter(v for r in rows for v in r['reason_codes'])),
       'pocket_opening_labels_accepted':0,'historical_method_conflicts':len(conflicts),
       'parameter_direction_conflict_pairs':[r['pair_id'] for r in decisions if r.get('parameter_direction_conflict')],
       'all_independent_masks_identical':all(r['numeric_status']=='verified' for r in computed),
       'full_mask_checks':sum(len(r['validations']) for r in computed),
       'full_mask_points_checked':sum(sum(v['points'] for v in r['grid'].values())*2+r['paired_MC']['accepted_sphere_points']*2 for r in computed),
       'scalar_distance_point_checks':sum(v['scalar_sample_points'] for r in computed for v in r['validations']),
       'joint_SE3_all_pass':all(not any(r['joint_SE3_mask_mismatches'].values()) and not any(v['mismatches'] for v in r['joint_SE3_grid_mask_mismatches']) for r in computed),
       'original_files_unchanged':all(sha256(ROOT/rel)==digest for rel,digest in sources.items()),
       'formal_test_used':False,'model_calls':0,'human_approvals':0,
       'completion':'Week 2 ambiguity routing implemented and exercised; genuine cavity/accessibility benchmark is deliberately not certified'}
    if not summary['original_files_unchanged']: raise ValueError('Input changed during audit')
    dump(out/'summary.json',summary)
    report = ['# 第2周：口袋歧义隔离核验','',
       f"已逐条检查 {len(decisions)} 个既有 CryptoBench 位点候选，复算 {len(computed)} 个固定协议。",
       '几何量仅表示固定球形 ROI 内，已沉积目标单体重原子未占据的探针中心空间；它不是腔体体积，也不判断入口通达性、结合或亲和力。', '',
       '## 数值核验与准入', '',
       f"独立网格/MC 掩码核验：{summary['all_independent_masks_identical']}；共同 SE(3) 核验：{summary['joint_SE3_all_pass']}。",
       f"坐标代理判定：{summary['coordinate_proxy_decisions']}；严格基准准入：{summary['benchmark_admission_counts']}。",
       '每态保留全部重原子，遇到局部缺失、备选构象或部分占有率不选择有利版本。完全未解析的残基无法由邻近已观测原子证明远离 ROI，因此单独隔离。未补坐标。',
       'MC 使用相同固定种子点云做配对差值，报告 99% 有限样本 Hoeffding 区间与配对标准误。即使采样中无差异，也不把零标准误当成确定无变化。',
       '1.0/0.75/0.5 Å 三档网格及 MC 区间必须落在同一个判定区域；方法方向冲突或区间跨边界即隔离，不作多数投票。稳定和阴性几何结果保留。',
       '相对参考帧 A/B、全局/局部非位点共同 Cα 对齐、半径和探针大小的结果逐项保留；跨协议方向冲突禁止推广成统一开放标签。',
       '分辨率仅记录为实验元数据，不能当成坐标置信区间；当前置信区间仅覆盖数值采样误差。', '',
       '## 每对状态','', '|构象对|同位点映射|数值协议|隔离原因|','|---|---|---|---|']
    for r in decisions:
        report.append(f"|{r['pair_id']}|{'通过' if r['site_positions'] else '未通过'}|{r.get('numeric_protocol_counts',{})}|{'; '.join(r.get('all_protocol_reason_codes',r['mapping_reason_codes']))}|")
    report += ['', '全部 10 个候选的综合口袋开放标签保持隔离。没有验证腔内起点/入口区域，没有对环境中的配体及伙伴占位建模，没有真实人工批准；球中心被阻挡不能解释成生物学关闭。',
       '历史 50 个已计算敏感性协议中 2 个方法方向不一致条目单独保存在 historical_method_disagreements.jsonl。原冻结标签、历史结果与正式测试权限未修改。', '',
       '复算命令：`python -m conformation_grounding.week2_pocket --out review/week2_20261025/pocket_recheck_NEW`。输出目录必须为空；无需网络或模型。']
    (out/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    dump(out/'results.lock.json',{'created_at_utc':stamp(),'files':{p.name:sha256(p) for p in out.iterdir() if p.is_file()},'input_hashes':sources})
    print(summary)


if __name__ == '__main__': main()
