"""Outcome-blind 48-candidate extension using the already archived CryptoBench list."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import re
from urllib.parse import urlencode
import gemmi
import numpy as np
from conformation_grounding.io import ROOT, dump, load, fetch, sha256, write_jsonl
from evaluation.crossfamily_pockets_20261110 import examine, state, RAW
from evaluation.pocket_composite_20261110 import obstructions

EXP = ROOT / 'experiments/remaining_tasks_20261113'
OUT = ROOT / 'review/remaining_tasks_20261113/cryptobench_pockets'
RES = ROOT / 'resources/remaining_tasks_20261113/uniprot'
SOURCE = ROOT / 'data_manifest/upstream/cryptobench.json'


def digest(x): return hashlib.sha256(x.encode()).hexdigest()


def main():
    protocol = dict(date='2026-11-13', source_sha256=sha256(SOURCE), source='https://osf.io/download/ta2ju/',
        species_taxonomy_ids=[9606, 10090, 4932, 9031, 9913, 9823],
        selection='Public primary-pair rows only, human/mouse/budding yeast/chicken/cow/pig via UniProt taxonomy. One candidate per UniProt: first deterministic SHA256(apo|holo|apo_chain|holo_chain|ligand). First 48 UniProt candidates by the same SHA. Previously examined apo IDs excluded. Freeze selected rows before any new coordinate measurements. UniProt identity is a sampling key, not an independent-family assertion.',
        exclusions_before_measurement='Target sequence <=450 residues, at most 16000 heavy protein atoms in each target-containing assembly; retain source/network failures explicitly. No fitted atoms, no truncation.',
        old_protocol_sha256=sha256(ROOT / 'experiments/remaining_tasks_20261110/crossfamily_pocket_protocol.json'),
        labels='Unchanged Nov10 strict relative-opening protocol; same ligand uniqueness, sequence, aperture, local completeness, grid, probe, alignments, assemblies, volume, endpoint and MC criteria. Source apo/holo names do not supply labels.',
        caveat='Expanded curation cohort, not an unseen-family model test. Do not stop or change criteria after encountering a passing example.')
    protocol_path = EXP / 'cryptobench_pocket_protocol.json'
    if protocol_path.exists(): assert load(protocol_path) == protocol
    else: dump(protocol_path, protocol)
    source = load(SOURCE)
    all_ids = sorted({r['uniprot_id'] for vv in source.values() for r in vv})
    pattern = r'(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})'
    ids = [x for x in all_ids if re.fullmatch(pattern, x)]
    dump(EXP / 'cryptobench_metadata_exclusions.json', dict(
        reason='Not a single valid UniProtKB accession; composite protein IDs cannot serve as one sampling/family key.',
        identifiers=[x for x in all_ids if x not in ids]))
    # UniProt permits at most 100 OR clauses, including the six taxonomy terms.
    batches = [ids[k:k+80] for k in range(0, len(ids), 80)]
    def lookup(item):
        i, values = item
        query = '(' + ' OR '.join('accession:' + x for x in values) + ') AND (' + ' OR '.join('taxonomy_id:' + str(x) for x in protocol['species_taxonomy_ids']) + ')'
        url = 'https://rest.uniprot.org/uniprotkb/search?' + urlencode(dict(query=query, format='json', fields='accession,organism_id,protein_name', size=500))
        path = RES / ('lookup_' + digest('|'.join(values))[:16] + '.json')
        fetch(url, path)
        return load(path)['results']
    with ThreadPoolExecutor(max_workers=4) as pool:
        metadata = [r for rows in pool.map(lookup, enumerate(batches)) for r in rows]
    names = {r['primaryAccession']: r for r in metadata}
    excluded = set()
    for path in [ROOT / 'review/remaining_tasks_20261110/crossfamily_pocket/cases.jsonl',
                 ROOT / 'review/remaining_tasks_20261113/pocket_extension/cases.jsonl']:
        from conformation_grounding.io import read_jsonl
        excluded.update(r['id'].lower() for r in read_jsonl(path))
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
    selected = sorted([min(v, key=lambda r: r['sampling_sha256']) for v in by_uid.values()], key=lambda r:r['sampling_sha256'])[:48]
    chosen_path = EXP / 'cryptobench_pocket_candidates.json'
    if chosen_path.exists(): assert load(chosen_path) == selected
    else: dump(chosen_path, selected)
    print('SELECTED', len(selected), 'from', len(by_uid), 'eligible UniProt entries', flush=True)
    coordinates = sorted({r[k] for r in selected for k in ('apo', 'holo')})
    failures = {}
    def download(i):
        try: fetch('https://files.rcsb.org/download/' + i + '.cif', RAW / (i + '.cif'))
        except Exception as exc: return i, type(exc).__name__ + ': ' + str(exc)
        return i, None
    with ThreadPoolExecutor(max_workers=4) as pool:
        failures = {i:e for i,e in pool.map(download, coordinates) if e}
    rng=np.random.default_rng(20261110); points=rng.uniform(-6,6,(70000,3)); mc=points[(points*points).sum(1)<=36][:32768]
    rows=[]; measures=[]
    for spec in selected:
        row=dict(id=spec['apo'], pdb=[spec['holo'],spec['apo']], classification='evidence_insufficient')
        try:
            assert not any(p in failures for p in row['pdb']), 'source_download_failure'
            states=[state(spec[p],spec[c]) for p,c in [('holo','holo_chain'),('apo','apo_chain')]]
            assert all(len(s['seq'])<=450 for s in states), 'target_length_resource_limit'
            assert all(len(xyz)<=16000 for s in states for xyz,_ in obstructions(s).values()), 'assembly_resource_limit'
            row,values=examine(spec,mc); measures.extend(values)
        except (AssertionError,ValueError,KeyError,RuntimeError) as exc:
            row['reason']=str(exc)
        row['uniprot_id']=spec['uniprot_id']; row['source']='Archived CryptoBench primary pair; strict geometry independently measured'
        row['sampling_sha256']=spec['sampling_sha256']; rows.append(row)
        write_jsonl(OUT/'cases.jsonl',rows); write_jsonl(OUT/'sensitivity.jsonl',measures)
        print(len(rows),spec['apo'],spec['uniprot_id'],row['classification'],row.get('reason'),row.get('checks'),flush=True)
    summary=dict(candidates=len(selected),screened=len(rows),strict_relative_labels=sum(r['classification']!='evidence_insufficient' for r in rows),
        conditions=len(measures),reasons=dict(Counter(r.get('reason','measured') for r in rows)),source_download_failures=failures,
        protocol_sha256=sha256(protocol_path),candidates_sha256=sha256(chosen_path))
    dump(OUT/'summary.json',summary); print(summary,flush=True)


if __name__=='__main__': main()
