"""Read public domain annotations, never model-score or reselect by holdout labels."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .io import ROOT, dump, fetch, load, read_jsonl, sha256, stamp, write_jsonl
from .probe_controls import validate_split

OUT = ROOT/'review/domain_release_audit_v1'

def keys_for(annotations):
    keys = set()
    for a in annotations:
        kind = a.get('type')
        depth = {'CATH': 4, 'SCOP': 3, 'ECOD': 3}.get(kind)
        if depth is None:
            continue
        for item in a.get('annotation_lineage', []):
            if item.get('depth') == depth:
                keys.add((kind, str(a.get('assignment_version')), str(item['id'])))
    return sorted(keys)

def retrieve(ref):
    pdb, chain = ref
    path = ROOT/'resources/rcsb_instance_annotations'/f'{pdb}_{chain}.json'
    url = f'https://data.rcsb.org/rest/v1/core/polymer_entity_instance/{pdb}/{chain}'
    try:
        fetch(url, path)
        value = load(path)
        annotations = [a for a in value.get('rcsb_polymer_instance_annotation', [])
                       if a.get('type') in ('CATH', 'ECOD', 'SCOP', 'SCOP2')]
        return {'pdb': pdb, 'label_chain': chain, 'status': 'retrieved',
                'url': url, 'source_sha256': sha256(path), 'annotations': annotations,
                'homology_keys': keys_for(annotations),
                'domain_features': [a for a in value.get('rcsb_polymer_instance_feature', [])
                                    if a.get('type') in ('CATH', 'ECOD', 'SCOP', 'SCOP2')]}
    except Exception as error:
        return {'pdb': pdb, 'label_chain': chain, 'status': 'failed', 'url': url,
                'error': str(error), 'homology_keys': []}

def main():
    if (OUT/'audit.lock.json').exists():
        raise SystemExit('Completed audit is immutable; choose a new version')
    split = validate_split()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {'scope': 'public metadata release audit, no holdout coordinates or predictions',
                'split_lock_sha256': sha256(ROOT/'splits/family_holdout_v2/split.lock.json'),
                'rule': 'Shared CATH homologous superfamily depth4, SCOP superfamily depth3, or ECOD H-group depth3 at same source version flags cross-split risk. No fold-level merging.',
                'missing_annotation_policy': 'Unknown, not evidence of isolation',
                'authority': 'https://data.rcsb.org/index.html', 'formal_authorization_changed': False}
    if (OUT/'protocol.json').exists():
        assert load(OUT/'protocol.json') == protocol
    else:
        dump(OUT/'protocol.json', protocol)
    manifests = {d: {r['pair_id']: r for r in read_jsonl(ROOT/d/'data_manifest/pilot_manifest.jsonl')}
                 for d in {r['dataset_root'] for r in split}}
    refs = {}
    for row in split:
        entry = manifests[row['dataset_root']][row['pair_id']]
        refs[(row['dataset_root'], row['pair_id'])] = [
            (Path(entry['raw_'+s]).stem.upper(), entry['metadata_'+s]['label_chain']) for s in ('A','B')]
    unique = sorted({ref for values in refs.values() for ref in values})
    records = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i, item in enumerate(executor.map(retrieve, unique), 1):
            records.append(item)
            if i % 30 == 0:
                print('DOMAIN', i, '/', len(unique), flush=True)
    indexed = {(r['pdb'], r['label_chain']): r for r in records}
    owners = defaultdict(list)
    samples = []
    for row in split:
        sources = [indexed[x] for x in refs[(row['dataset_root'], row['pair_id'])]]
        keys = sorted({tuple(k) for source in sources for k in source['homology_keys']})
        sample = {**row, 'domain_keys': keys,
                  'both_sources_retrieved': all(x['status'] == 'retrieved' for x in sources),
                  'both_states_annotated': all(x['homology_keys'] for x in sources),
                  'references': [{'pdb': x['pdb'], 'label_chain': x['label_chain']} for x in sources]}
        samples.append(sample)
        for key in keys:
            owners[key].append(sample)
    conflicts = []
    flagged = set()
    for key, members in sorted(owners.items()):
        if len({r['split'] for r in members}) > 1:
            conflicts.append({'domain_key': key, 'splits': sorted({r['split'] for r in members}),
                              'members': [{k: r[k] for k in ('dataset_root','pair_id','split','family_component_id')}
                                          for r in members]})
            if any(r['split'] != 'test_candidate' for r in members):
                flagged.update((r['dataset_root'], r['pair_id']) for r in members if r['split'] == 'test_candidate')
    # Transitive domain/component edges can bridge exposed and test samples.
    from .family_split import UnionFind
    uf = UnionFind({r['family_component_id'] for r in samples})
    for members in owners.values():
        for row in members[1:]:
            uf.union(members[0]['family_component_id'], row['family_component_id'])
    exposed = {uf.find(r['family_component_id']) for r in samples if r['split'] != 'test_candidate'}
    for row in samples:
        row['domain_component_id'] = uf.find(row['family_component_id'])
        row['quarantine_cross_split_domain_component'] = row['split'] == 'test_candidate' and row['domain_component_id'] in exposed
    test = [r for r in samples if r['split'] == 'test_candidate']
    quarantine = [r for r in test if r['quarantine_cross_split_domain_component']]
    unresolved = [r for r in test if not r['both_states_annotated']]
    summary = {'created_at_utc': stamp(), 'pairs': len(samples), 'public_instances': len(records),
               'retrieval_status': dict(Counter(r['status'] for r in records)),
               'pairs_with_any_domain_key': sum(bool(r['domain_keys']) for r in samples),
               'cross_split_domain_keys': len(conflicts), 'test_candidate_pairs': len(test),
               'direct_cross_split_test_pairs': len(flagged), 'transitive_quarantine_test_pairs': len(quarantine),
               'test_pairs_without_both_state_domain_annotation': len(unresolved),
               'test_pairs_clear_of_detected_conflicts_and_both_annotated': sum(not r['quarantine_cross_split_domain_component'] and r['both_states_annotated'] for r in test),
               'evaluation_authorized': False, 'status': 'NOT_APPROVED',
               'limitations': 'Database annotation is evidence for conservative quarantine, not expert validation. Missing annotations and inter-database contradictions need review. Existing split and labels remain unchanged.'}
    write_jsonl(OUT/'instance_annotations.jsonl', records)
    write_jsonl(OUT/'pair_audit.jsonl', samples)
    write_jsonl(OUT/'cross_split_conflicts.jsonl', conflicts)
    dump(OUT/'summary.json', summary)
    dump(OUT/'audit.lock.json', {'files': {p.name: sha256(p) for p in OUT.iterdir() if p.is_file()}})
    print(summary, flush=True)

if __name__ == '__main__':
    main()
