"""Re-run original strict geometry on every candidate recoverable from the released CATH data."""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256
from evaluation import cath_released_domain_audit_20261121 as release
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_cath_released_20261121'
EXP,OUT,RES=(ROOT/folder/NAME for folder in ('experiments','review','resources'))


def run():
    census=release.recent.census;family=census.idx.parent.base.family
    src=release.OUT/'pocket_candidates.jsonl';audit=load(release.OUT/'summary.json')
    nomination=read_jsonl(src);assert len(nomination)==audit['qualifying_for_recheck']
    origin='Released CATH 4.4 same-construct annotations recovered for previously unresolved experimental pocket candidates'
    census.register(EXP,origin,dict(official_source_files=audit['direct_release_sources'],candidate_sha256=sha256(src),source_protocol=sha256(release.EXP/'protocol.json'),
        implementation_sha256=sha256(EXP/'implementation_initial.py'),selection='All author-release recovered samples. Use only experimental PDB domains from the released CATH classification and exact SEQRES ranges. Previous native PDBe CATH assignments remain in scope. If a nonempty previous classified superfamily set conflicts with the release, exclude the candidate before any geometry. Keep all original Pfam, E6, ECOD, MMseqs2, ligand, complete chemical construct, partner, atom, volume and aperture checks. Physically identical sites do not count twice.'))
    selected=[];domain_maps=defaultdict(dict);entries={};used=set();decisions=[]
    source_map=family.mappings
    @lru_cache
    def unmodified(p):
        ann=source_map(p)
        filename=family.RES/'mappings'/(p+'.json')
        assert sha256(filename)==load(filename.with_suffix('.source.json'))['sha256']
        return ann
    for item in nomination:
        n=item['source_cohort'];r=item['original_spec']
        if n not in used:
            entries.update(load(ROOT/'experiments'/n/'original_entries.json'));used.add(n)
        why=[]
        for check in item['checks']:
            pdb,chain=check['pdb'],check['chain']
            assert check['coverage']>=.8 and not check['prior_overlap'] and not check['boundary_exceeds_construct']
            if chain in domain_maps[pdb]:assert domain_maps[pdb][chain]==check['domains']
            domain_maps[pdb][chain]=check['domains']
            old={k for k,v in unmodified(pdb).get('CATH',{}).items() if k.split('.')[0] in {'1','2','3','4'} and any(m.get('chain_id')==chain for m in v['mappings'])}
            if old and old!=set(check['CATH']):why.append([pdb,chain,sorted(old),check['CATH']])
        decisions.append(dict(key=r['physical_sampling_sha256'],conflicts=why))
        if not why:selected.append(dict(r,source_cohort=n,cohort=NAME))
    freeze(EXP/'cath_conflict_audit.json',decisions);freeze(EXP/'source_sample.json',selected)
    ids={r[k] for r in selected for k in ('apo','holo')}
    @lru_cache
    def with_released(pdb):
        value=deepcopy(unmodified(pdb));cath=value.setdefault('CATH',{})
        for chain,domains in domain_maps[pdb].items():
            for domain,sf,ranges in domains:
                bucket=cath.setdefault(sf,{'mappings':[]})['mappings']
                for a,b in ranges:
                    mapping=dict(chain_id=chain,start={'residue_number':a},end={'residue_number':b},domain=domain,source='CATH v4.4.0 SEQRES')
                    bucket.append(mapping)
        return value
    checksums={}
    for pdb in sorted(ids):
        p=RES/'released_mappings'/(pdb+'.json');freeze(p,with_released(pdb));checksums[pdb]=sha256(p)
    freeze(EXP/'released_mapping_checksums.json',checksums)
    refreshed=census.entry_metadata(RES/'full_entry_metadata',ids)
    assert set(refreshed)==ids and all('rcsb_entry_info' in e for e in refreshed.values())
    def entity_identity(entry):
        return sorted((tuple(sorted(e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'])),
                       ''.join(e['entity_poly']['pdbx_seq_one_letter_code_can'].split()))
                      for e in entry['polymer_entities'] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein')
    assert all(entity_identity(refreshed[p])==entity_identity(entries[p]) for p in ids)
    original=EXP/'original_entries.json';first=EXP/'original_entries_preflight.json';proto=EXP/'protocol.json';first_proto=EXP/'protocol_preflight.json'
    if not first.exists() and original.is_file() and any('rcsb_entry_info' not in e for e in load(original).values()):
        assert not (OUT/'geometry_cases.jsonl').exists() and load(proto)['metadata_sha256']==sha256(original)
        assert sha256(original)=='91bb9ed90cd1813dec2813e141cadf17ba9f36304468ee5631ff0f6c87c9f46c'
        original.rename(first)
    if first.is_file() and not first_proto.is_file() and proto.is_file() and load(proto)['metadata_sha256']==sha256(first):
        assert not (OUT/'geometry_cases.jsonl').exists();proto.rename(first_proto)
    freeze(EXP/'metadata_amendment.json',dict(original_implementation=sha256(EXP/'implementation_initial.py'),active_implementation=sha256(__file__),
        preregistered_selection=sha256(EXP/'source_sample.json'),preflight_entry_sha256=sha256(first) if first.is_file() else None,
        old_protocol_sha256=sha256(first_proto) if first_proto.is_file() else None,canonical_construct_checks=len(ids),
        sources={p.name:sha256(p) for p in (RES/'full_entry_metadata').glob('*.source.json')},
        purpose='Earlier cached GraphQL selections omitted the resolution field for some old entries. Before any geometry, re-fetch the full original official query for all frozen PDB IDs. All deposited canonical protein sequences and author chain IDs match. Preserve both preflight snapshots and original thresholds.'))
    summary=dict(official_release_recovered=len(nomination),conflicting_CATH_sources=len(nomination)-len(selected),
        selected_specs=len(selected),distinct_PDB_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in selected}),raw_entries=len(ids))
    dump(OUT/'selection.json',summary);print('CATH_RECOVERY_SELECTED',summary,flush=True)
    scope=census.idx.parent.motion.TAXA|set(release.recent.siblings.earlier.CROPS)
    with patch.object(family,'mappings',with_released),patch.object(census.idx.parent.motion,'TAXA',scope):
        census.family_and_geometry(EXP,OUT,RES,refreshed,origin)
    print('CATH_RECOVERY_GEOMETRY',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
