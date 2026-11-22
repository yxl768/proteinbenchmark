"""All secondary deposited pairs in the previously frozen benign-species inventory.

Preflight avoids grid computation only when an unchanged necessary condition fails.
Every candidate and exclusion remains in the audit; no search-until-positive rule.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from urllib.error import URLError
import numpy as np
from scipy.spatial import cKDTree
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from conformation_grounding.io import ROOT, load, dump, fetch, sha256, read_jsonl, write_jsonl
from conformation_grounding.week2_pocket import fit
from evaluation.crossfamily_pockets_20261110 import state, examine, RAW
from evaluation import pocket_composite_20261110 as core

EXP = ROOT / 'experiments/remaining_tasks_20261113'
OUT = ROOT / 'review/remaining_tasks_20261113/cryptobench_alternates'
CCD = ROOT / 'resources/remaining_tasks_20261113/ccd'
SOURCE = ROOT / 'data_manifest/upstream/cryptobench.json'


def digest(x): return hashlib.sha256(x.encode()).hexdigest()


def freeze():
    old = load(EXP / 'cryptobench_pocket_candidates.json') + load(EXP / 'cryptobench_remaining_candidates.json')
    names = {r['uniprot_id']: r['title'] for r in old}
    prior = {r['sampling_sha256'] for r in old}
    rows = []; prior_duplicate_rows = []
    for apo, vv in load(SOURCE).items():
        for r in vv:
            if r['uniprot_id'] not in names or r.get('is_main_holo_structure'): continue
            key = '|'.join([apo, r['holo_pdb_id'], r['apo_chain'], r['holo_chain'], r['ligand']])
            h = digest(key)
            if h in prior:
                prior_duplicate_rows.append(dict(apo=apo, original_source_row=r, sampling_sha256=h))
                continue
            rows.append(dict(apo=apo.upper(), holo=r['holo_pdb_id'].upper(), apo_chain=r['apo_chain'],
                holo_chain=r['holo_chain'], ligand=r['ligand'], title=names[r['uniprot_id']],
                uniprot_id=r['uniprot_id'], sampling_sha256=h, original_source_row=r))
    rows.sort(key=lambda r: r['sampling_sha256'])
    # Different source sites may have an identical pair/ligand key. Keep their source rows,
    # but measure each physical specification once and report this denominator explicitly.
    unique = {}; source_duplicates = []
    for r in rows:
        if r['sampling_sha256'] in unique: source_duplicates.append(r)
        else: unique[r['sampling_sha256']] = r
    selected = list(unique.values())
    protocol = dict(date='2026-11-13', source_sha256=sha256(SOURCE),
        parent_candidates_sha256=[sha256(EXP / n) for n in ('cryptobench_pocket_candidates.json', 'cryptobench_remaining_candidates.json')],
        strict_geometry_protocol_sha256=sha256(ROOT / 'experiments/remaining_tasks_20261110/crossfamily_pocket_protocol.json'),
        selection='All non-main-holo rows for the same 355 previously selected UniProt sampling keys. Deduplicate exact apo|holo|apo_chain|holo_chain|ligand keys, order by SHA256, freeze before new geometry. No outcome-based stopping, species expansion or trimming of deposited sequences.',
        resource_limits=dict(max_target_residues=800, max_assembly_heavy_atoms=16000),
        preflight='Exact chemical sequence; supported unique complete full-occupancy ligand (checked against CCD); fixed lining-patch aperture; local anchors; local standard-heavy-atom completeness in both alignment frames; target assembly limits. A failed necessary condition skips expensive grids, with reason retained. Passing rows use unchanged examine().',
        labels='Unchanged strictly concordant aperture, volume, endpoint, MC, two alignments, all target assemblies, two grids and three probes. No filled atoms, geometric redefinition or apo/holo labels.',
        independence='New structure-pair curation, not 2132 new independent protein families. Family assignment is performed only from external homology/fold metadata and positives remain a curation extension.')
    for name, value in [('cryptobench_alternates_protocol.json', protocol), ('cryptobench_alternates_candidates.json', selected), ('cryptobench_alternates_duplicate_rows.json', dict(within_alternates=source_duplicates, already_in_primary_screen=prior_duplicate_rows))]:
        p = EXP / name
        if p.exists(): assert load(p) == value
        else: dump(p, value)
    return protocol, selected


def preflight(spec, limits):
    r, t = [state(spec[p], spec[c]) for p, c in [('holo', 'holo_chain'), ('apo', 'apo_chain')]]
    core.require(r['seq'] == t['seq'], 'deposited_chemical_sequences_differ')
    core.require(len(r['seq']) <= limits['max_target_residues'], 'target_length_resource_limit')
    codes = spec['ligand'].split(',')
    core.require(all(len(c) <= 3 and c.isalnum() for c in codes), 'compound_ligand_annotation_requires_separate_site_review')
    tree = cKDTree(np.array([x for x, _ in r['inv']['atoms']]))
    choices = []
    for chain in r['st'][0]:
        for residue in chain:
            if residue.name not in codes or str(residue.entity_type) != 'EntityType.NonPolymer': continue
            aa = [a for a in residue if a.element.name not in ('H', 'D')]
            if len(aa) > 2 and min(tree.query([list(a.pos) for a in aa])[0]) <= 4: choices.append((residue, aa))
    core.require(len(choices) == len(codes), 'no_unique_target_associated_ligand_instances')
    aa = [a for _, atoms in choices for a in atoms]
    core.require(all(a.altloc == '\0' and abs(a.occ - 1) < 1e-6 for a in aa), 'ambiguous_ligand_atoms')
    ccd_checks = []
    for residue, atoms in choices:
        p = CCD / (residue.name + '.cif')
        fetch('https://files.rcsb.org/ligands/download/' + residue.name + '.cif', p)
        ccd = MMCIF2Dict(str(p))
        expected = {name for name, element in zip(ccd['_chem_comp_atom.atom_id'], ccd['_chem_comp_atom.type_symbol']) if element not in ('H', 'D')}
        observed = [a.name for a in atoms]
        core.require(set(observed) == expected and len(observed) == len(expected), 'ligand_heavy_atoms_incomplete_or_duplicated')
        ccd_checks.append(dict(code=residue.name, heavy_atoms=len(observed), ccd_sha256=sha256(p)))
    targets = np.array([list(a.pos) for a in aa]); center = targets.mean(0)
    site = sorted(p for p, rr in r['inv']['by_pos'].items() if p in r['inv']['ca'] and min(cKDTree(targets).query([x for x, _ in rr])[0]) <= 5)
    core.require(len(site) >= 4, 'insufficient_lining_residues')
    ca = r['inv']['ca']
    a, b = max(((i, j) for i in site for j in site if i < j), key=lambda ij: (math.dist(ca[ij[0]], ca[ij[1]]), -ij[0], -ij[1]))
    patches = [[i for i in site if (math.dist(ca[i], ca[a]) <= math.dist(ca[i], ca[b])) == side] for side in (True, False)]
    core.require(min(map(len, patches)) >= 2, 'insufficient_aperture_patch')
    core.require(all(i in t['inv']['ca'] for g in patches for i in g), 'unresolved_aperture_CA')
    aperture = {k: math.dist(*(np.mean([s['inv']['ca'][i] for i in g], axis=0) for g in patches)) for k, s in [('R', r), ('T', t)]}
    anchors = [i for i in sorted(set(ca) & set(t['inv']['ca'])) if math.dist(ca[i], ca[a]) <= 8]
    core.require(len(anchors) >= 6, 'insufficient_fixed_local_anchors')
    defects = {}
    for name, positions in [('local_anchor', anchors), ('global', sorted(set(ca) & set(t['inv']['ca'])))]:
        rot, tr, _ = fit(np.array([ca[i] for i in positions]), np.array([t['inv']['ca'][i] for i in positions]))
        defects[name] = {k: core.defects(s, center, rot if k == 'T' else np.eye(3), tr if k == 'T' else np.zeros(3)) for k, s in [('R', r), ('T', t)]}
    result = dict(center=center.tolist(), aperture=aperture, aperture_patches=patches, local_defects=defects, ccd_checks=ccd_checks)
    if any(v for ss in defects.values() for v in ss.values()): return result | dict(eligible=False, reason='local_atoms_incomplete_or_ambiguous')
    if abs(aperture['T'] - aperture['R']) <= .5: return result | dict(eligible=False, reason='aperture_below_frozen_margin')
    core.require(all(len(xyz) <= limits['max_assembly_heavy_atoms'] for s in (r, t) for xyz, _ in core.obstructions(s).values()), 'assembly_resource_limit')
    return result | dict(eligible=True)


def main():
    protocol, selected = freeze()
    print('FROZEN', len(selected), 'pairs', len({r['uniprot_id'] for r in selected}), 'sampling_keys', flush=True)
    ids = sorted({r[k] for r in selected for k in ('apo', 'holo')})
    def download(pdb):
        try: fetch('https://files.rcsb.org/download/' + pdb + '.cif', RAW / (pdb + '.cif'))
        except Exception as exc: return pdb, type(exc).__name__ + ': ' + str(exc)
        return pdb, None
    failures = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k, (pdb, error) in enumerate(pool.map(download, ids), 1):
            if error: failures[pdb] = error
            if k % 100 == 0: print('DOWNLOADED', k, '/', len(ids), flush=True)
    dump(OUT / 'downloads.json', dict(structures=len(ids), failures=failures))
    rng = np.random.default_rng(20261110); points = rng.uniform(-6, 6, (70000, 3)); mc = points[(points * points).sum(1) <= 36][:32768]
    rows = read_jsonl(OUT / 'cases.jsonl') if (OUT / 'cases.jsonl').exists() else []
    measurements = read_jsonl(OUT / 'sensitivity.jsonl') if (OUT / 'sensitivity.jsonl').exists() else []
    assert [r['sampling_sha256'] for r in rows] == [r['sampling_sha256'] for r in selected[:len(rows)]]
    for spec in selected[len(rows):]:
        row = dict(id=spec['apo'], pdb=[spec['holo'], spec['apo']], classification='evidence_insufficient')
        try:
            core.require(not any(p in failures for p in row['pdb']), 'source_download_failure')
            pf = preflight(spec, protocol['resource_limits'])
            if pf['eligible']:
                row, mm = examine(spec, mc)
                for m in mm: m['sampling_sha256'] = spec['sampling_sha256']
                measurements.extend(mm)
                if 'aperture' in row:
                    assert row['aperture'] == pf['aperture'] and row['aperture_patches'] == pf['aperture_patches']
                    assert row['local_defects'] == pf['local_defects']
            else: row['reason'] = pf['reason']
            row['preflight'] = pf
        except (ValueError, KeyError, RuntimeError) as exc: row['reason'] = str(exc)
        except (URLError, OSError) as exc:
            row.update(reason='source_download_failure_during_preflight', source_error=type(exc).__name__ + ': ' + str(exc))
        row.update(uniprot_id=spec['uniprot_id'], sampling_sha256=spec['sampling_sha256'], source='CryptoBench alternate deposited pair; unchanged strict geometry plus explicit CCD completeness audit')
        rows.append(row)
        write_jsonl(OUT / 'cases.jsonl', rows); write_jsonl(OUT / 'sensitivity.jsonl', measurements)
        if len(rows) % 25 == 0 or 'checks' in row: print('SCREENED', len(rows), '/', len(selected), row['pdb'], row['classification'], row.get('reason'), row.get('checks'), flush=True)
    summary = dict(candidates=len(selected), screened=len(rows), complete=len(rows)==len(selected),
        original_sampling_keys=355, alternate_sampling_keys=len({r['uniprot_id'] for r in selected}),
        strict_relative_labels=sum(r['classification'] != 'evidence_insufficient' for r in rows), conditions=len(measurements),
        full_geometry_candidates=sum('checks' in r for r in rows), reasons=dict(Counter(r.get('reason', 'measured') for r in rows)),
        protocol_sha256=sha256(EXP / 'cryptobench_alternates_protocol.json'), candidates_sha256=sha256(EXP / 'cryptobench_alternates_candidates.json'))
    dump(OUT / 'summary.json', summary); print(summary, flush=True)


if __name__ == '__main__': main()
