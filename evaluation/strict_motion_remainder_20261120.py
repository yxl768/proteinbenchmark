"""Screen every remaining pair in the frozen high-local-motion discovery frame."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import re

import numpy as np

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import strict_motion_search_20261120 as first
from evaluation.pocket_family_blind_20261115 import freeze

base = first.base
NAME = 'strict_motion_remainder_20261120'
EXP, OUT, RES = (ROOT / d / NAME for d in ('experiments', 'review', 'resources'))
TEXT = {'sequence', 'sequence_apo', 'uniprot_id', 'uniprot_id_apo', 'auth_asym_id',
        'auth_asym_id_apo', 'rcsb_id', 'rcsb_id_apo', 'ligandId'}
NUMERIC = {'alphafold', 'resolution', 'resolution_apo', 'rmsd_local'}


def source_columns():
    bank = base.bank
    path, blocks, axes = bank.source.run()
    names = axes[0].args[1]['data'].state[4]
    length = axes[1].args[1]['stop']
    columns = {}
    with path.open('rb') as stream:
        for block in blocks:
            data, placement = block.args[:2]
            indices = range(*placement.args) if placement.kind == 'builtins.slice' else bank.numeric(placement, path)
            for j, idx in enumerate(indices):
                name = names[idx]
                if name in TEXT:
                    assert data.kind.endswith('NDArrayBacked')
                    dtype, codes, _ = data.state
                    category = dtype.state['categories'].args[1]['data']
                    if category.kind.endswith('NDArrayBacked'):
                        category = category.state[1]
                    levels = []
                    for value in category.state[4]:
                        if isinstance(value, bank.source.Buffer):
                            assert name in {'sequence', 'sequence_apo'} and value.size > 144
                            stream.seek(value.offset)
                            value = stream.read(value.size).decode('utf8')
                        assert isinstance(value, str)
                        levels.append(value)
                    data_codes = bank.numeric(codes, path)
                    assert data_codes.min() >= -1 and data_codes.max() < len(levels)
                    columns[name] = (levels + [''], data_codes)
                elif name in NUMERIC:
                    if data.kind.endswith(('BooleanArray', 'IntegerArray', 'FloatingArray')):
                        values = np.ma.array(bank.numeric(data.state['_data'], path),
                                             mask=bank.numeric(data.state['_mask'], path), copy=False)
                    else:
                        assert data.kind.endswith('._frombuffer')
                        values = bank.numeric(data, path)
                        if values.ndim == 2:
                            values = values[j]
                    columns[name] = (None, values)
    assert set(columns) == TEXT | NUMERIC and all(len(v) == length for _, v in columns.values())
    return length, columns


def full_pool(parent_protocol, excluded_pdbs, excluded_families):
    measured = set()
    for path, expected in parent_protocol['geometry_exclusion_inputs'].items():
        assert sha256(ROOT/path) == expected
        for row in read_jsonl(ROOT/path):
            s = row['candidate']
            measured.add(tuple(sorted((s['apo'], s['holo']))))
    for batch in (first.PREV.name, 'strict_promise_20261120'):
        for s in load(ROOT/'experiments'/batch/'source_sample.json'):
            measured.add(tuple(sorted((s['apo'], s['holo']))))
    accessions = set(load(first.EXP/'model_organism_accessions.json'))
    old_source_pairs = set()
    for path in base.prior_lists():
        for r in base.source_rows(path):
            if isinstance(r, dict) and 'apo' in r and 'holo' in r:
                old_source_pairs.add(tuple(sorted((r['apo'], r['holo']))))
    n, columns = source_columns()
    mask = ~np.ma.filled(columns['alphafold'][1], True).astype(bool)
    for name in ('resolution', 'resolution_apo'):
        x = np.ma.filled(columns[name][1], np.nan)
        mask &= (x > 0) & (x <= 1.8)
    motion = np.ma.filled(columns['rmsd_local'][1], np.nan)
    mask &= np.isfinite(motion) & (motion >= .5) & (motion <= 20)
    for name in ('uniprot_id', 'uniprot_id_apo'):
        levels, codes = columns[name]
        mask &= np.array([u in accessions for u in levels])[codes]
    solvents = first.original.BUFFERS | first.continuous.SOLVENT_CODES
    specimens = {}
    for i in np.flatnonzero(mask):
        s = {k: columns[k][0][int(columns[k][1][i])] for k in TEXT}
        seq, uid = s['sequence'], s['uniprot_id']
        if not seq or seq != s['sequence_apo'] or uid != s['uniprot_id_apo']:
            continue
        a, h = s['rcsb_id_apo'].upper(), s['rcsb_id'].upper()
        ac, hc, lig = s['auth_asym_id_apo'], s['auth_asym_id'], s['ligandId']
        pair = tuple(sorted((a, h)))
        if a == h or pair in measured or {a, h} & excluded_pdbs or not ac or not hc or lig in solvents:
            continue
        if not re.fullmatch('[A-Z0-9]{1,3}', lig) or not all(re.fullmatch('[0-9][A-Z0-9]{3}', p) for p in pair):
            continue
        key = first.original.digest('|'.join((a, h, ac, hc, lig)))
        rank = (-float(motion[i]), key, int(i))
        if key in specimens and specimens[key][0] <= rank:
            continue
        specimens[key] = (rank, dict(apo=a, holo=h, apo_chain=ac, holo_chain=hc, ligand=lig, uniprot_id=uid,
            physical_sampling_sha256=key, source_row=int(i), source_rmsd_local_A=float(motion[i]),
            source_sequence_sha256=first.original.digest(seq), previously_listed_source_pair=pair in old_source_pairs,
            source_resolutions=[float(columns[k][1][i]) for k in ('resolution','resolution_apo')]))
    pdbs = {r[k] for _, r in specimens.values() for k in ('apo', 'holo')}
    mapping = first.ecod.official_chain_mapper(pdbs)
    occupied, eligible = set(), []
    for _, r in sorted(specimens.values(), key=lambda item: item[0]):
        groups = [base.ecod_keys(mapping, r[side], r[side+'_chain']) for side in ('apo', 'holo')]
        if not groups[0] or groups[0] != groups[1] or groups[0] & excluded_families:
            continue
        pair = tuple(sorted((r['apo'], r['holo'])))
        if pair not in occupied:
            occupied.add(pair)
            r['source_ECOD_H'] = sorted(map(list, groups[0]))
            eligible.append(r)
    return n, len(specimens), eligible


def select():
    pp = load(first.EXP/'selection_protocol.json')
    protocol = dict(parent=base.relative(first.EXP/'selection_protocol.json'),
        parent_sha256=sha256(first.EXP/'selection_protocol.json'), prior_ranking_sha256=sha256(first.EXP/'ranked_candidates.json'),
        original_plan_sha256=pp['original_plan_sha256'], registry_sha256=pp['registry_sha256'], sequences_sha256=pp['sequences_sha256'],
        selection='Entire remainder of the previously frozen source-local-motion frame, after removing every previously ranked unordered PDB pair. Reconstruct the frame and verify the earlier ranking before handling the remainder. No per-accession sampling cap. All admission, family and geometry criteria inherited.',
        implementation_sha256=pp['implementation_sha256'], explicit_site_kernel_sha256=pp['explicit_site_kernel_sha256'],
        classifier_sha256=pp['classifier_sha256'], shared_qualification_sha256=pp['shared_qualification_sha256'],
        source=pp['source'], selection_code_sha256=sha256(__file__))
    freeze(EXP/'selection_protocol.json', protocol)
    for name in ('exclusion_registry.json', 'excluded_ECOD_H.json', 'excluded_sequences.fasta'):
        source, dest = first.EXP/name, EXP/name
        if dest.is_file():
            assert sha256(source) == sha256(dest)
        else:
            dest.write_bytes(source.read_bytes())
    excluded = load(EXP/'exclusion_registry.json')
    n, before_domains, pool = full_pool(pp, set(excluded['PDB']), set(map(tuple, load(EXP/'excluded_ECOD_H.json'))))
    first_stats = load(first.OUT/'selection.json')
    assert (n, before_domains, len(pool)) == (first_stats['source_archive_rows'], first_stats['source_specs_before_domain_filter'], first_stats['unused_domain_qualified_pairs'])
    families = defaultdict(list)
    for r in pool:
        families[tuple(map(tuple, r['source_ECOD_H']))].append(r)
    replay, counts, family_counts = [], Counter(), Counter()
    for rank in range(max(map(len, families.values()), default=0)):
        for family in sorted(families, key=lambda k: first.original.digest(str(k))):
            if rank >= len(families[family]) or family_counts[family] >= pp['maximum_per_ECOD_set']:
                continue
            r = families[family][rank]
            if counts[r['uniprot_id']] >= pp['maximum_per_accession']:
                continue
            if len(replay) == pp['total_cap']:
                break
            replay.append(dict(r, cohort='source_local_motion'))
            family_counts[family] += 1
            counts[r['uniprot_id']] += 1
    assert replay == load(first.EXP/'ranked_candidates.json')
    prior_keys = {r['physical_sampling_sha256'] for r in replay}
    remainder = [dict(r, cohort='remaining_source_local_motion') for r in pool if r['physical_sampling_sha256'] not in prior_keys]
    freeze(EXP/'remainder_before_current_scope.json', remainder)
    ids = sorted({r[s] for r in remainder for s in ('apo','holo')})
    entries = {}
    with ThreadPoolExecutor(max_workers=3) as pool_runner:
        for batch in pool_runner.map(base.fetch_entries, [ids[i:i+20] for i in range(0,len(ids),20)]):
            entries.update((e['rcsb_id'], e) for e in batch)
    sample, audits = [], []
    for r in remainder:
        pair = [r['apo'], r['holo']]
        decision = 'eligible'
        if not all(p in entries for p in pair):
            decision = 'current_metadata_unavailable'
        elif not all(first.in_scope(e) for p in pair for e in entries[p]['polymer_entities'] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein'):
            decision = 'outside_current_protein_scope'
        if decision == 'eligible':
            sample.append(r)
        audits.append(dict(id=r['physical_sampling_sha256'], pair=pair, decision=decision))
    freeze(EXP/'source_sample.json', sample)
    write_jsonl(OUT/'current_scope_audit.jsonl', audits)
    result = dict(source_archive_rows=n, distinct_eligible_source_pairs=len(pool), prior_ranking_replayed=len(replay),
        remaining_source_pairs=len(remainder), unexamined_source_pairs=len(pool)-len(replay)-len(audits),
        current_scope_decisions=dict(Counter(r['decision'] for r in audits)), source_specs=len(sample),
        distinct_remainder_accessions=len({r['uniprot_id'] for r in remainder}),
        previously_listed_source_pairs=sum(r['previously_listed_source_pair'] for r in sample))
    dump(OUT/'selection.json', result)
    print('MOTION_REMAINDER_COMPLETE', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('select','metadata','measure'))
    stage = parser.parse_args().stage
    base.EXP, base.OUT, base.RES = EXP, OUT, RES
    {'select': select, 'metadata': base.metadata, 'measure': base.qualify_and_measure}[stage]()
