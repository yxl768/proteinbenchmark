"""New APObind-derived candidate source, original RCSB atoms, unchanged strict screen."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
import requests

from conformation_grounding.io import ROOT, dump, load, sha256, read_jsonl, write_jsonl
from evaluation.cryptobench_alternates_20261113 import preflight
from evaluation.crossfamily_pockets_20261110 import examine, RAW

EXP = ROOT / 'experiments/md_reaudit_20261114/apobind'
OUT = ROOT / 'review/md_reaudit_20261114/apobind'
RES = ROOT / 'resources/md_reaudit_20261114/apobind'
SRC = ROOT / 'resources/md_reaudit_20261114/source_discovery'
TAXA = {9606, 9913, 9823, 10116, 10090, 9031, 9796, 9986, 4932, 3702, 4530, 7955, 7227}
BUFFERS = {'HOH', 'DOD', 'GOL', 'EDO', 'PEG', 'PGE', 'PG4', 'SO4', 'PO4', 'ACT', 'FMT', 'TRS', 'MES', 'HEP', 'MPD', 'DMS', 'EOH', 'IPA', 'BME', 'ACE', 'CL', 'NA', 'MG', 'CA', 'ZN', 'MN', 'K', 'NI', 'CD', 'CU', 'FE', 'CO'}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def immutable(path, value):
    if path.exists():
        assert load(path) == value, 'Frozen discovery specification differs'
    else:
        dump(path, value)


def fetch(url, path):
    if path.exists():
        return
    for retry in range(3):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            if path.suffix == '.cif':
                assert r.content.lstrip().startswith(b'data_'), 'Not an mmCIF response'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            dump(path.with_suffix(path.suffix + '.source.json'), dict(url=url, sha256=sha256(path), bytes=path.stat().st_size))
            return
        except (requests.RequestException, AssertionError):
            if retry == 2:
                raise
            time.sleep(1)


def select():
    sys.path.insert(0, str(ROOT / 'resources/md_reaudit_20261114/parquet_reader'))
    import pyarrow.parquet as pq
    files = [SRC / (s + '-00000-of-00001.parquet') for s in ('train', 'test')]
    metadata = load(SRC / 'curated_metadata.json')
    assert metadata['sha'] == '7e3ef52d7bdd45b4449cd0ec3827af8003f54ae0'
    rows = [r for p in files for r in pq.read_table(p).to_pylist()]
    old_paths = [ROOT / 'experiments/remaining_tasks_20261113' / (s + '.json') for s in
                 ('cryptobench_pocket_candidates', 'cryptobench_remaining_candidates', 'cryptobench_alternates_candidates', 'pocket_sequence_matched_candidates')]
    old_paths += [ROOT / 'experiments/remaining_tasks_20261114/pocket_next48/candidates.json',
                  ROOT / 'experiments/remaining_tasks_20261114/pocket_remainder/candidates.json']
    # Some previous frozen filenames differ; include each actual candidate ledger.
    old_paths = [p for p in old_paths if p.exists()]
    old_pairs = set()
    for p in old_paths:
        rr = load(p)
        if isinstance(rr, dict):
            rr = rr.get('candidates', [])
        for r in rr:
            if 'apo' in r and 'holo' in r:
                old_pairs.add(tuple(sorted([r['apo'].upper(), r['holo'].upper()])))
    unique = {}
    for r in rows:
        a, h = r['apo_id'].upper(), r['holo_id'].upper()
        if len(a) != 4 or len(h) != 4 or a == h:
            continue
        key = tuple(sorted([a, h]))
        if key in old_pairs:
            continue
        rank = digest(a + '|' + h)
        if key not in unique or rank < unique[key]['sampling_sha256']:
            unique[key] = dict(apo=a, holo=h, sampling_sha256=rank)
    selected = sorted(unique.values(), key=lambda r: r['sampling_sha256'])[:512]
    protocol = dict(date='2026-11-14', scope='Prospective curation extension specified before any new geometry; not an untouched model test.',
        original_source='https://github.com/devalab/Apobind',
        candidate_mirror='https://huggingface.co/datasets/dakauf/APOBind_curated', mirror_revision=metadata['sha'],
        mirror_limits='Community mirror used only for PDB pair identifiers; no mirrored coordinates, completed residues, or apo/holo opening labels are used. All coordinates and source metadata come independently from RCSB.',
        source_sha256={str(p.relative_to(ROOT)): sha256(p) for p in files + old_paths},
        selection='First512 unique unordered APObind PDB pairs absent from recorded previous candidate lists, SHA256(apo|holo) order. Metadata-filter target proteins from fixed benign-species whitelist, canonical-sequence-equal preliminary pairing and length<=800. Exact full chemical sequence and local atoms subsequently verified from original mmCIF. At most one author-chain per matched entity selected lexicographically. All unique nonbuffer reference ligands are candidates; no aperture/volume inspected before freezing candidates. First256 physical candidate specifications by SHA; evaluate all.',
        taxonomy_ids=sorted(TAXA), excluded_buffer_components=sorted(BUFFERS),
        strict_geometry_protocol_sha256=sha256(ROOT / 'experiments/remaining_tasks_20261110/crossfamily_pocket_protocol.json'),
        screening='Original CCD preflight and original strict examine function, all settings unchanged. Both primary and neighboring thresholds reported. No atom filling, sequence trimming, threshold relaxation or source apo/holo label substitution.',
        resource_limits=dict(max_target_residues=800, max_assembly_heavy_atoms=16000),
        independent_families='PDB pairs and UniProt accessions are not independent families. Any positives require external Pfam/CATH and sequence/group overlap audit before a cross-family claim.',
        script_sha256=sha256(__file__), sample_size=len(selected), total_source_rows=len(rows), unseen_unique_pairs=len(unique))
    immutable(EXP / 'discovery_protocol.json', protocol)
    immutable(EXP / 'source_pair_sample.json', selected)
    print('APOBIND_FROZEN', len(rows), len(unique), len(selected), flush=True)


def metadata_batch(ids):
    path = RES / 'metadata' / (digest('|'.join(ids)) + '.json')
    if path.exists():
        return load(path)['data']['entries']
    query = '{entries(entry_ids:' + json.dumps(ids) + '''){
        rcsb_id struct{title}
        polymer_entities{
            rcsb_polymer_entity{pdbx_description}
            rcsb_polymer_entity_container_identifiers{entity_id asym_ids auth_asym_ids uniprot_ids}
            entity_poly{pdbx_seq_one_letter_code_can rcsb_entity_polymer_type}
            rcsb_entity_source_organism{ncbi_taxonomy_id ncbi_scientific_name}
            pfams{rcsb_pfam_accession rcsb_pfam_description}
        }
        nonpolymer_entities{pdbx_entity_nonpoly{comp_id name}}
    }}'''
    for retry in range(3):
        try:
            res = requests.post('https://data.rcsb.org/graphql', json={'query': query}, timeout=60)
            res.raise_for_status()
            result = res.json()
            assert not result.get('errors'), str(result.get('errors'))
            assert 'data' in result, 'No GraphQL data'
            dump(path, result)
            dump(path.with_suffix('.source.json'), dict(url='https://data.rcsb.org/graphql', query=query, sha256=sha256(path)))
            return result['data']['entries']
        except (requests.RequestException, AssertionError):
            if retry == 2:
                raise
            time.sleep(1)


def candidates():
    sample = load(EXP / 'source_pair_sample.json')
    ids = sorted({r[k] for r in sample for k in ('apo', 'holo')})
    with ThreadPoolExecutor(max_workers=4) as pool:
        chunks = list(pool.map(metadata_batch, [ids[i:i+30] for i in range(0, len(ids), 30)]))
    entries = {r['rcsb_id']: r for chunk in chunks for r in chunk if r is not None}
    eligibility, specs = [], {}
    for pair in sample:
        a, h = entries.get(pair['apo']), entries.get(pair['holo'])
        status = dict(**pair, eligible_specs=0)
        if a is None or h is None:
            status['reason'] = 'entry_metadata_missing'
            eligibility.append(status)
            continue
        for re, te in product(h.get('polymer_entities') or [], a.get('polymer_entities') or []):
            rx, tx = re.get('entity_poly') or {}, te.get('entity_poly') or {}
            if rx.get('rcsb_entity_polymer_type') != 'Protein' or tx.get('rcsb_entity_polymer_type') != 'Protein':
                continue
            taxes = {s['ncbi_taxonomy_id'] for e in (re, te) for s in (e.get('rcsb_entity_source_organism') or [])}
            if not taxes or not taxes <= TAXA:
                continue
            seq = ''.join(rx.get('pdbx_seq_one_letter_code_can', '').split())
            if seq != ''.join(tx.get('pdbx_seq_one_letter_code_can', '').split()) or not (30 <= len(seq) <= 800):
                continue
            rc, tc = re['rcsb_polymer_entity_container_identifiers'], te['rcsb_polymer_entity_container_identifiers']
            rchain, tchain = sorted(rc['auth_asym_ids'])[0], sorted(tc['auth_asym_ids'])[0]
            uid = '|'.join(sorted(rc.get('uniprot_ids') or ['entry_'+pair['holo']+'_'+rc['entity_id']]))
            for lig in h.get('nonpolymer_entities') or []:
                code = lig['pdbx_entity_nonpoly']['comp_id']
                if code in BUFFERS:
                    continue
                key = '|'.join([pair['apo'], pair['holo'], tchain, rchain, code])
                rank = digest(key)
                specs[rank] = dict(**pair, apo_chain=tchain, holo_chain=rchain, ligand=code,
                    title=re['rcsb_polymer_entity']['pdbx_description'], uniprot_id=uid,
                    source='APObind community identifier mirror + original RCSB', physical_sampling_sha256=rank,
                    source_taxonomy_ids=sorted(taxes), source_pfams=re.get('pfams'), source_sequence_length=len(seq))
                status['eligible_specs'] += 1
        status['reason'] = 'preliminary_metadata_eligible' if status['eligible_specs'] else 'no_whitelisted_sequence_equal_entity_and_nonbuffer_ligand'
        eligibility.append(status)
    chosen = sorted(specs.values(), key=lambda r: r['physical_sampling_sha256'])[:256]
    immutable(EXP / 'candidates.json', chosen)
    write_jsonl(OUT / 'metadata_eligibility.jsonl', eligibility)
    dump(OUT / 'metadata_summary.json', dict(source_pairs=len(sample), metadata_entries=len(entries),
        eligible_specs=len(specs), selected_specs=len(chosen), selected_pairs=len({tuple(sorted([r['apo'], r['holo']])) for r in chosen}),
        selected_sampling_keys=len({r['uniprot_id'] for r in chosen}), reasons=dict(Counter(r['reason'] for r in eligibility)),
        candidate_sha256=sha256(EXP / 'candidates.json')))
    print('APOBIND_CANDIDATES', len(chosen), 'keys', len({r['uniprot_id'] for r in chosen}), flush=True)


def screen():
    protocol = load(EXP / 'discovery_protocol.json')
    selected = load(EXP / 'candidates.json')
    assert protocol['script_sha256'] == sha256(__file__)
    ids = sorted({r[k] for r in selected for k in ('apo', 'holo')})
    def download(pdb):
        try:
            fetch('https://files.rcsb.org/download/' + pdb + '.cif', RAW / (pdb + '.cif'))
            return pdb, None
        except Exception as e:
            return pdb, type(e).__name__ + ':' + str(e)
    with ThreadPoolExecutor(max_workers=4) as pool:
        errors = {pdb: error for pdb, error in pool.map(download, ids) if error}
    rng = np.random.default_rng(20261110)
    samples = rng.uniform(-6, 6, (70000, 3))
    mc = samples[(samples * samples).sum(1) <= 36][:32768]
    path = OUT / 'cases.jsonl'
    rows = read_jsonl(path) if path.exists() else []
    assert [r['candidate']['physical_sampling_sha256'] for r in rows] == [r['physical_sampling_sha256'] for r in selected[:len(rows)]]
    measures = read_jsonl(OUT / 'measurements.jsonl') if (OUT / 'measurements.jsonl').exists() else []
    for spec in selected[len(rows):]:
        row = dict(candidate=spec, classification='evidence_insufficient')
        if any(p in errors for p in (spec['apo'], spec['holo'])):
            row['reason'] = 'source_download_failure'
            row['source_errors'] = {p: errors[p] for p in (spec['apo'], spec['holo']) if p in errors}
        else:
            try:
                pre = preflight(spec, protocol['resource_limits'])
                measured, ms = examine(spec, mc)
                row.update(measured)
                row['preflight'] = pre
                row['source'] = 'APObind-derived PDB identifiers; original RCSB coordinates; unchanged strict geometry'
                for m in ms:
                    m['candidate_id'] = spec['physical_sampling_sha256']
                measures.extend(ms)
            except (ValueError, KeyError, RuntimeError, requests.RequestException) as e:
                row['reason'] = str(e)
        rows.append(row)
        write_jsonl(path, rows)
        write_jsonl(OUT / 'measurements.jsonl', measures)
        print('APOBIND_SCREEN', len(rows), '/', len(selected), spec['holo'], spec['apo'], row['classification'], row.get('reason'), flush=True)
    summary = dict(completed=len(rows) == len(selected), candidates=len(rows),
        sampling_keys=len({r['candidate']['uniprot_id'] for r in rows}),
        strict_positive_specs=sum(r['classification'] != 'evidence_insufficient' for r in rows),
        positives=[r['candidate'] for r in rows if r['classification'] != 'evidence_insufficient'],
        reasons=dict(Counter(r.get('reason', 'measured_but_rejected' if r['classification'] == 'evidence_insufficient' else 'strict_positive') for r in rows)),
        protocol_sha256=sha256(EXP / 'discovery_protocol.json'), candidate_sha256=sha256(EXP / 'candidates.json'),
        measurements=len(measures), errors=errors, GPU_seconds=0, model_generations=0)
    dump(OUT / 'summary.json', summary)
    print('APOBIND_COMPLETE', len(rows), summary['strict_positive_specs'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['select', 'candidates', 'screen'])
    args = parser.parse_args()
    globals()[args.mode]()
