"""Resolve new-target entity identity without altering frozen discovery records."""
from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256


def main():
    out = ROOT/'review/pocket_blind_remainder_20261116'
    rows = [r for r in read_jsonl(out/'cases.jsonl') if r['classification'] != 'evidence_insufficient']
    entries = {}
    sources = {}
    for p in (ROOT/'resources/pocket_blind_remainder_20261116/metadata').glob('*.json'):
        if p.name.endswith('.source.json'):
            continue
        entries.update({e['rcsb_id']: e for e in load(p)['data']['entries'] if e})
        sources[p.relative_to(ROOT).as_posix()] = sha256(p)
    resolved = []
    for row in rows:
        c = row['candidate']
        matches = [e for e in entries[c['apo']]['polymer_entities']
                   if c['apo_chain'] in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
        assert len(matches) == 1
        e = matches[0]
        seq = ''.join(e['entity_poly']['pdbx_seq_one_letter_code_can'].split())
        assert seq == c['sequence']
        actual = e['rcsb_polymer_entity_container_identifiers']['entity_id']
        resolved.append(dict(candidate_id=c['physical_sampling_sha256'], pdb=c['apo'],
                             author_chain=c['apo_chain'], verified_entity_id=actual,
                             inherited_reference_candidate_entity_id=c.get('target_entity'),
                             inherited_entity_field_matches=(actual == c.get('target_entity')),
                             exact_canonical_sequence=True, canonical_sequence_length=len(seq)))
    report = dict(cases=len(resolved), records=resolved, source_hashes=sources,
                  inherited_metadata_mismatches=sum(not r['inherited_entity_field_matches'] for r in resolved),
                  disposition='The frozen extension copied reference metadata, including target_entity. '
                              'Resolve new target from actual author chain and original RCSB entity table. '
                              'Geometry used the exact-chain mmCIF search; the independent domain audit '
                              'enumerated actual new-target entities. No label, blind admission, or model result changes.',
                  historical_records_modified=False, geometry_cases_sha256=sha256(out/'cases.jsonl'),
                  script_sha256=sha256(__file__))
    dump(out/'resolved_target_identity.json', report)
    print(dict(cases=report['cases'], inherited_metadata_mismatches=report['inherited_metadata_mismatches'],
               verified_target_entities=sorted({r['verified_entity_id'] for r in resolved})))


if __name__ == '__main__':
    main()
