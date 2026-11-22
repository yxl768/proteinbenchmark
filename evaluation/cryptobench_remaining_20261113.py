"""Finish the predefined benign-species primary-pair inventory with unchanged labels."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import re
import numpy as np

from conformation_grounding.io import ROOT, dump, load, fetch, sha256, read_jsonl, write_jsonl
from evaluation.crossfamily_pockets_20261110 import examine, state, RAW
from evaluation.pocket_composite_20261110 import obstructions

EXP = ROOT / 'experiments/remaining_tasks_20261113'
OUT = ROOT / 'review/remaining_tasks_20261113/cryptobench_remaining'
SOURCE = ROOT / 'data_manifest/upstream/cryptobench.json'
RES = ROOT / 'resources/remaining_tasks_20261113/uniprot'


def digest(x): return hashlib.sha256(x.encode()).hexdigest()


def freeze():
    old = load(EXP / 'cryptobench_pocket_protocol.json')
    protocol = dict(date='2026-11-13', source_sha256=sha256(SOURCE),
        original_selection_protocol_sha256=sha256(EXP / 'cryptobench_pocket_protocol.json'),
        strict_geometry_protocol_sha256=old['old_protocol_sha256'],
        selection='Finish all remaining UniProt keys from the same six-species, main-holo, one-SHA-candidate-per-key inventory. Do not stop when a positive emerges. Revisit all seven cases excluded solely by the previous 450-residue resource limit in a separately identified resource_recheck cohort.',
        resource_limits=dict(max_target_residues=800, max_assembly_heavy_atoms=16000),
        labels='Identical exact chemical sequence, local atom completeness, fixed site, aperture, volume, endpoint, Monte Carlo, alignment, assembly and parameter sensitivity checks. No imputed atoms; no apo/holo-to-label shortcut.',
        scope='Curation extension following a zero-pass 48-candidate screen. Not a new blind model test, and UniProt accessions are not independent-family labels. The previous cohort and its failures are retained.')
    pp = EXP / 'cryptobench_remaining_protocol.json'
    if pp.exists(): assert load(pp) == protocol
    else: dump(pp, protocol)
    source = load(SOURCE)
    ids = sorted({r['uniprot_id'] for vv in source.values() for r in vv})
    pattern = r'(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})'
    ids = [x for x in ids if re.fullmatch(pattern, x)]
    names = {}
    for k in range(0, len(ids), 80):
        p = RES / ('lookup_' + digest('|'.join(ids[k:k+80]))[:16] + '.json')
        assert sha256(p) == load(p.with_suffix('.json.source.json'))['sha256']
        names.update({r['primaryAccession']: r for r in load(p)['results']})
    excluded = set()
    for p in (ROOT / 'review/remaining_tasks_20261110/crossfamily_pocket/cases.jsonl',
              ROOT / 'review/remaining_tasks_20261113/pocket_extension/cases.jsonl'):
        excluded.update(r['id'].lower() for r in read_jsonl(p))
    excluded.update(s['T'].lower() for s in load(ROOT / 'experiments/original_tasks_20261110/pocket_protocol.json')['cases'])
    by_uid = defaultdict(list)
    for apo, candidates in source.items():
        if apo.lower() in excluded: continue
        for r in candidates:
            if not r.get('is_main_holo_structure') or r['uniprot_id'] not in names: continue
            if apo.upper() == r['holo_pdb_id'].upper(): continue
            key = '|'.join([apo, r['holo_pdb_id'], r['apo_chain'], r['holo_chain'], r['ligand']])
            desc = names[r['uniprot_id']].get('proteinDescription', {})
            title = desc.get('recommendedName', {}).get('fullName', {}).get('value', r['uniprot_id'])
            by_uid[r['uniprot_id']].append(dict(apo=apo.upper(), holo=r['holo_pdb_id'].upper(),
                apo_chain=r['apo_chain'], holo_chain=r['holo_chain'], ligand=r['ligand'],
                title=title, uniprot_id=r['uniprot_id'], sampling_sha256=digest(key), original_source_row=r))
    all_rows = sorted([min(v, key=lambda r:r['sampling_sha256']) for v in by_uid.values()], key=lambda r:r['sampling_sha256'])
    original = load(EXP / 'cryptobench_pocket_candidates.json')
    assert all_rows[:48] == original
    old_rows = {r['id']: r for r in read_jsonl(ROOT / 'review/remaining_tasks_20261113/cryptobench_pockets/cases.jsonl')}
    recheck = [dict(r, cohort='resource_recheck') for r in original if old_rows[r['apo']].get('reason') == 'target_length_resource_limit']
    assert len(recheck) == 7
    chosen = recheck + [dict(r, cohort='remaining_inventory') for r in all_rows[48:]]
    cp = EXP / 'cryptobench_remaining_candidates.json'
    if cp.exists(): assert load(cp) == chosen
    else: dump(cp, chosen)
    return protocol, chosen


def main():
    protocol, selected = freeze()
    print('FROZEN', len(selected), dict(Counter(r['cohort'] for r in selected)), flush=True)
    ids = sorted({r[k] for r in selected for k in ('apo', 'holo')})
    def download(pdb):
        try: fetch('https://files.rcsb.org/download/' + pdb + '.cif', RAW / (pdb + '.cif'))
        except Exception as exc: return pdb, type(exc).__name__ + ': ' + str(exc)
        return pdb, None
    failures = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k, (pdb, error) in enumerate(pool.map(download, ids), 1):
            if error: failures[pdb] = error
            if k % 40 == 0: print('DOWNLOADED', k, '/', len(ids), flush=True)
    dump(OUT / 'downloads.json', dict(structures=len(ids), failures=failures))
    rng = np.random.default_rng(20261110); points = rng.uniform(-6, 6, (70000, 3))
    mc = points[(points * points).sum(1) <= 36][:32768]
    rows = read_jsonl(OUT / 'cases.jsonl') if (OUT / 'cases.jsonl').exists() else []
    measures = read_jsonl(OUT / 'sensitivity.jsonl') if (OUT / 'sensitivity.jsonl').exists() else []
    assert [r['sampling_sha256'] for r in rows] == [r['sampling_sha256'] for r in selected[:len(rows)]]
    for spec in selected[len(rows):]:
        row = dict(id=spec['apo'], pdb=[spec['holo'], spec['apo']], classification='evidence_insufficient')
        try:
            assert not any(p in failures for p in row['pdb']), 'source_download_failure'
            states = [state(spec[p], spec[c]) for p,c in [('holo','holo_chain'),('apo','apo_chain')]]
            assert states[0]['seq'] == states[1]['seq'], 'deposited_chemical_sequences_differ'
            assert all(len(s['seq']) <= protocol['resource_limits']['max_target_residues'] for s in states), 'target_length_resource_limit'
            assert all(len(xyz) <= protocol['resource_limits']['max_assembly_heavy_atoms'] for s in states for xyz,_ in obstructions(s).values()), 'assembly_resource_limit'
            row, values = examine(spec, mc); measures.extend(values)
        except (AssertionError, ValueError, KeyError, RuntimeError) as exc:
            row['reason'] = str(exc)
        row.update(uniprot_id=spec['uniprot_id'], sampling_sha256=spec['sampling_sha256'], cohort=spec['cohort'],
                   source='Archived CryptoBench primary pair; independently recomputed strict relative geometry')
        rows.append(row)
        write_jsonl(OUT / 'cases.jsonl', rows); write_jsonl(OUT / 'sensitivity.jsonl', measures)
        print(len(rows), '/', len(selected), spec['apo'], row['classification'], row.get('reason'), row.get('checks'), flush=True)
    cohorts = {}
    for name in ('resource_recheck', 'remaining_inventory'):
        rr = [r for r in rows if r['cohort'] == name]
        cohorts[name] = dict(candidates=len(rr), strict_relative_labels=sum(r['classification'] != 'evidence_insufficient' for r in rr),
                            reasons=dict(Counter(r.get('reason', 'measured') for r in rr)))
    summary = dict(candidates=len(selected), screened=len(rows), complete=len(rows)==len(selected),
        strict_relative_labels=sum(r['classification'] != 'evidence_insufficient' for r in rows), conditions=len(measures),
        cohorts=cohorts, protocol_sha256=sha256(EXP / 'cryptobench_remaining_protocol.json'),
        candidates_sha256=sha256(EXP / 'cryptobench_remaining_candidates.json'), source_download_failures=failures)
    dump(OUT / 'summary.json', summary); print(summary, flush=True)


if __name__ == '__main__': main()
