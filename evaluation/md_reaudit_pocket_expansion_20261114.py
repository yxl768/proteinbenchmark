"""Finish metadata screening of the remaining APObind identifier pool.

Two specifications per sampling accession, broad first-pass coverage before
repeated pairs; all chosen specifications are fixed before new geometry.
"""
from __future__ import annotations
import argparse
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import sys
import numpy as np

from conformation_grounding.io import ROOT, load, dump, read_jsonl, write_jsonl, sha256
from evaluation import md_reaudit_pockets_20261114 as prior

EXP = ROOT / 'experiments/md_reaudit_20261114/apobind_expansion'
OUT = ROOT / 'review/md_reaudit_20261114/apobind_expansion'


def prepare():
    sys.path.insert(0, str(ROOT / 'resources/md_reaudit_20261114/parquet_reader'))
    import pyarrow.parquet as pq
    old = load(prior.EXP / 'discovery_protocol.json')
    old_pairs = set()
    for path in old['source_sha256']:
        p = ROOT / path
        if p.suffix != '.json':
            continue
        assert sha256(p) == old['source_sha256'][path]
        for r in load(p):
            if 'apo' in r and 'holo' in r:
                old_pairs.add(tuple(sorted((r['apo'].upper(), r['holo'].upper()))))
    previous = load(prior.EXP / 'source_pair_sample.json')
    old_pairs.update(tuple(sorted((r['apo'], r['holo']))) for r in previous)
    all_rows = []
    for split in ('train', 'test'):
        p = prior.SRC / (split + '-00000-of-00001.parquet')
        all_rows.extend(pq.read_table(p).to_pylist())
    unique = {}
    for r in all_rows:
        a, h = r['apo_id'].upper(), r['holo_id'].upper()
        key = tuple(sorted((a, h)))
        if len(a) != 4 or len(h) != 4 or a == h or key in old_pairs:
            continue
        rank = prior.digest(a + '|' + h)
        if key not in unique or rank < unique[key]['sampling_sha256']:
            unique[key] = dict(apo=a, holo=h, sampling_sha256=rank)
    selected = sorted(unique.values(), key=lambda r: r['sampling_sha256'])
    protocol = dict(date='2026-11-14', source_pool='Remaining original APObind identifier mirror, same revision and whitelist as parent.',
        parent_protocol_sha256=sha256(prior.EXP / 'discovery_protocol.json'),
        parent_results_sha256=sha256(prior.OUT / 'summary.json'),
        metadata_selection='All remaining identifier pairs; source metadata only, before geometry. Equal preliminary canonical sequence, same whitelisted natural source taxonomy, 30..800 residues, lexicographically first author chain per entity and nonbuffer reference ligands as parent.',
        geometry_selection='At most two distinct physical specifications per UniProt sampling key, ordered by SHA256(apo|holo|target chain|reference chain|ligand). First take one per key, then the second per key; global cap512. Previous physical specifications excluded. Freeze all chosen candidates before measurements; no outcome-dependent stop.',
        thresholds='Exactly unchanged CCD-aware preflight and original crossfamily examine functions. A failed necessary preflight condition is recorded and skips expensive grids. No imputation or threshold relaxation.',
        limitations='UniProt keys are sampling units, not automatically independent families. All positives require family and split-overlap audit. This is adaptive curation, not a new blinded model test.',
        strict_protocol_sha256=old['strict_geometry_protocol_sha256'], resource_limits=old['resource_limits'],
        source_code_sha256=sha256(prior.__file__), script_sha256=sha256(__file__), remaining_pairs=len(selected))
    prior.immutable(EXP / 'protocol.json', protocol)
    prior.immutable(EXP / 'source_pair_sample.json', selected)
    print('EXPANSION_FROZEN', len(selected), flush=True)


def candidates():
    sample = load(EXP / 'source_pair_sample.json')
    ids = sorted({r[k] for r in sample for k in ('apo', 'holo')})
    batches = [ids[i:i+30] for i in range(0, len(ids), 30)]
    chunks = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, chunk in enumerate(pool.map(prior.metadata_batch, batches), 1):
            chunks.append(chunk)
            if i % 20 == 0:
                print('METADATA_BATCHES', i, '/', len(batches), flush=True)
    entries = {r['rcsb_id']: r for chunk in chunks for r in chunk if r}
    specs = defaultdict(dict)
    reasons = Counter()
    old_keys = {r['physical_sampling_sha256'] for r in load(prior.EXP / 'candidates.json')}
    for pair in sample:
        a, h = entries.get(pair['apo']), entries.get(pair['holo'])
        if a is None or h is None:
            reasons['metadata_missing'] += 1
            continue
        count = 0
        for re, te in product(h.get('polymer_entities') or [], a.get('polymer_entities') or []):
            rx, tx = re.get('entity_poly') or {}, te.get('entity_poly') or {}
            taxes = {s['ncbi_taxonomy_id'] for e in (re, te) for s in e.get('rcsb_entity_source_organism') or []}
            seq = ''.join(rx.get('pdbx_seq_one_letter_code_can', '').split())
            if rx.get('rcsb_entity_polymer_type') != 'Protein' or tx.get('rcsb_entity_polymer_type') != 'Protein' or not taxes or not taxes <= prior.TAXA:
                continue
            if seq != ''.join(tx.get('pdbx_seq_one_letter_code_can', '').split()) or not (30 <= len(seq) <= 800):
                continue
            rc, tc = re['rcsb_polymer_entity_container_identifiers'], te['rcsb_polymer_entity_container_identifiers']
            rchain, tchain = sorted(rc['auth_asym_ids'])[0], sorted(tc['auth_asym_ids'])[0]
            uid = '|'.join(sorted(rc.get('uniprot_ids') or ['entry_'+pair['holo']+'_'+rc['entity_id']]))
            for lig in h.get('nonpolymer_entities') or []:
                code = lig['pdbx_entity_nonpoly']['comp_id']
                if code in prior.BUFFERS:
                    continue
                rank = prior.digest('|'.join((pair['apo'], pair['holo'], tchain, rchain, code)))
                if rank in old_keys:
                    continue
                specs[uid][rank] = dict(**pair, apo_chain=tchain, holo_chain=rchain, ligand=code,
                    uniprot_id=uid, title=re['rcsb_polymer_entity']['pdbx_description'],
                    physical_sampling_sha256=rank, source_taxonomy_ids=sorted(taxes),
                    source_pfams=re.get('pfams'), source_sequence_length=len(seq))
                count += 1
        reasons['metadata_eligible' if count else 'metadata_not_eligible'] += 1
    groups = {uid: sorted(v.values(), key=lambda r: r['physical_sampling_sha256']) for uid, v in specs.items()}
    chosen = []
    for ix in (0, 1):
        chosen.extend(sorted((rr[ix] for rr in groups.values() if len(rr) > ix), key=lambda r: r['physical_sampling_sha256']))
    chosen = chosen[:512]
    prior.immutable(EXP / 'candidates.json', chosen)
    dump(OUT / 'metadata_summary.json', dict(source_pairs=len(sample), distinct_entries=len(entries),
        metadata_batches=len(batches), eligible_specs=sum(map(len, groups.values())), eligible_sampling_keys=len(groups),
        selected_specs=len(chosen), selected_sampling_keys=len({r['uniprot_id'] for r in chosen}),
        reasons=dict(reasons), candidates_sha256=sha256(EXP / 'candidates.json')))
    print('EXPANSION_CANDIDATES', len(chosen), 'keys', len({r['uniprot_id'] for r in chosen}), flush=True)


def screen():
    protocol = load(EXP / 'protocol.json')
    assert protocol['script_sha256'] == sha256(__file__)
    assert protocol['source_code_sha256'] == sha256(prior.__file__)
    selected = load(EXP / 'candidates.json')
    ids = sorted({r[k] for r in selected for k in ('apo', 'holo')})
    def download(pdb):
        try:
            prior.fetch('https://files.rcsb.org/download/' + pdb + '.cif', prior.RAW / (pdb + '.cif'))
            return pdb, None
        except Exception as e:
            return pdb, type(e).__name__ + ':' + str(e)
    with ThreadPoolExecutor(max_workers=4) as pool:
        errors = {p: e for p, e in pool.map(download, ids) if e}
    rng = np.random.default_rng(20261110)
    samples = rng.uniform(-6, 6, (70000, 3))
    mc = samples[(samples * samples).sum(1) <= 36][:32768]
    path = OUT / 'cases.jsonl'
    rows = read_jsonl(path) if path.exists() else []
    ms = read_jsonl(OUT / 'measurements.jsonl') if (OUT / 'measurements.jsonl').exists() else []
    assert [r['candidate']['physical_sampling_sha256'] for r in rows] == [r['physical_sampling_sha256'] for r in selected[:len(rows)]]
    for spec in selected[len(rows):]:
        row = dict(candidate=spec, classification='evidence_insufficient')
        try:
            if any(p in errors for p in (spec['apo'], spec['holo'])):
                raise ValueError('source_download_failure')
            pf = prior.preflight(spec, protocol['resource_limits'])
            row['preflight'] = pf
            if not pf['eligible']:
                row['reason'] = pf['reason']
            else:
                result, measure = prior.examine(spec, mc)
                row.update(result)
                row['source'] = 'APObind-derived identifiers, RCSB original atoms'
                for m in measure:
                    m['candidate_id'] = spec['physical_sampling_sha256']
                ms.extend(measure)
        except (ValueError, KeyError, RuntimeError, OSError) as e:
            row['reason'] = type(e).__name__ + ':' + str(e)
        rows.append(row)
        write_jsonl(path, rows)
        write_jsonl(OUT / 'measurements.jsonl', ms)
        print('EXPANSION_SCREEN', len(rows), '/', len(selected), row['classification'], row.get('reason'), flush=True)
    summary = dict(complete=len(rows) == len(selected), candidates=len(rows), sampling_keys=len({r['candidate']['uniprot_id'] for r in rows}),
        strict_positive_specs=sum(r['classification'] != 'evidence_insufficient' for r in rows),
        positives=[r['candidate'] for r in rows if r['classification'] != 'evidence_insufficient'],
        reasons=dict(Counter(r.get('reason', 'measured') for r in rows)), measurements=len(ms), source_errors=errors,
        protocol_sha256=sha256(EXP / 'protocol.json'), candidates_sha256=sha256(EXP / 'candidates.json'), GPU_seconds=0)
    dump(OUT / 'summary.json', summary)
    print('EXPANSION_COMPLETE', summary['strict_positive_specs'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'candidates', 'screen', 'all'])
    args = p.parse_args()
    if args.mode == 'all':
        prepare()
        candidates()
        screen()
    else:
        globals()[args.mode]()
