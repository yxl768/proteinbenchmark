"""Enumerate the unused APObind pairs, then run the frozen family and atom checks."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import re
import sys
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, sha256, write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import md_reaudit_pockets_20261114 as source
from evaluation import rcsb_discovery_queries_20261120 as api
from evaluation import strict_animal_proteomes_20261121 as animal
from evaluation import strict_cryptobench_full_20261120 as parent
from evaluation.pocket_family_blind_20261115 import freeze

NAME = 'strict_apobind_remainder_20261121'
EXP, OUT, RES = (ROOT / folder / NAME for folder in ('experiments', 'review', 'resources'))
ORIGIN = 'APObind curated PDB pair identifiers with independent original RCSB coordinates'
REGISTRY_FILES = ('exclusion_registry.json', 'excluded_sequences.fasta', 'excluded_ECOD_H.json')


def prepare():
    previous = load(animal.EXP / 'selection_protocol.json')
    seen, earlier = animal.previous_pairs(previous)
    animals = animal.EXP / 'source_sample.json'
    earlier[animals.relative_to(ROOT).as_posix()] = sha256(animals)
    seen.update(tuple(sorted((r['apo'], r['holo']))) for r in load(animals))
    files = [source.SRC / (label+'-00000-of-00001.parquet') for label in ('train','test')]
    snapshot = load(source.EXP / 'discovery_protocol.json')
    assert snapshot['mirror_revision'] == load(source.SRC/'curated_metadata.json')['sha']
    for p in files:
        assert sha256(p) == snapshot['source_sha256'][str(p.relative_to(ROOT))]
    registry = {n:sha256(animal.EXP/n) for n in REGISTRY_FILES}
    freeze(EXP/'selection_protocol.json', dict(
        original_plan_sha256=previous['original_plan_sha256'], source=ORIGIN,
        source_revision=snapshot['mirror_revision'], source_files_sha256={p.name:sha256(p) for p in files},
        source_authors=snapshot['original_source'], source_index=snapshot['candidate_mirror'],
        selection='Inspect the entire train and test pair index as a discovery source. Exclude all prior measured pairs, the registered recent source selections and exposed PDBs. Retain every author-chain combination with identical nonempty ECOD H domains outside the expanded all-history registry. Before examining coordinates require natural model-organism protein entities, the same actual deposited sequence and chemical construct, an accession in common and both resolutions at most 2.5 A. Enumerate every non-solvent RCSB holo CCD and all associated instances using the frozen nomination rule. The source ligand SMILES and source apo/holo assignment are not opening labels.',
        previous_pair_sources=earlier, previous_geometry_sources=previous['geometry_exclusions'],
        exclusion_files_sha256=registry, source_code_sha256=sha256(__file__),
        qualification_sha256=sha256(parent.__file__),
        implementation_sha256=previous['implementation_sha256'], explicit_site_kernel_sha256=previous['explicit_site_kernel_sha256'],
        classifier_sha256=previous['classifier_sha256']))
    for name in REGISTRY_FILES:
        dst=EXP/name
        if not dst.exists(): dst.write_bytes((animal.EXP/name).read_bytes())
        assert sha256(dst)==registry[name]
    sys.path.insert(0, str(ROOT/'resources/md_reaudit_20261114/parquet_reader'))
    import pyarrow.parquet as pq
    rows=[r for p in files for r in pq.read_table(p, columns=['apo_id','holo_id']).to_pylist()]
    assert len(rows)==snapshot['total_source_rows']
    pairs=sorted({(r['apo_id'].upper(),r['holo_id'].upper()) for r in rows})
    occupied=set(load(EXP/'exclusion_registry.json')['PDB'])
    excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    novel=[(a,h) for a,h in pairs if a!=h and all(re.fullmatch('[0-9][A-Z0-9]{3}',p) for p in (a,h))
           and not ({a,h}&occupied) and tuple(sorted((a,h))) not in seen]
    mapping=official_chain_mapper({p for pair in novel for p in pair})
    domains=defaultdict(lambda:defaultdict(list))
    for (p,ch),ann in mapping.items():
        key=frozenset(map(tuple,ann['domain_keys']))
        if key and not key & excluded: domains[p][key].append(ch)
    chain_pairs={}
    for a,h in novel:
        shared=domains[a].keys() & domains[h].keys()
        matches=sorted((ac,hc) for key in shared for ac in domains[a][key] for hc in domains[h][key])
        if matches:chain_pairs[(a,h)]=matches
    ids=sorted({p for pair in chain_pairs for p in pair})
    print('SOURCE',len(rows),'UNUSED',len(novel),'ECOD_PAIRS',len(chain_pairs),'ENTRIES',len(ids),flush=True)
    entries={}
    with ThreadPoolExecutor(max_workers=3) as workers:
        batches=(ids[i:i+18] for i in range(0,len(ids),18))
        for batch in workers.map(lambda ids:api.entries(RES/'metadata',ids),batches):
            entries.update((e['rcsb_id'],e) for e in batch)
    solvents=source.BUFFERS|parent.motion.continuous.SOLVENT_CODES
    checks=[]; specs={}
    for (a,h),matches in chain_pairs.items():
        pair=[a,h]
        log=dict(pair=pair,domain_chain_pairs=len(matches),decision='retained',specifications=0)
        checks.append(log)
        if any(p not in entries for p in pair):
            log['decision']='current_entry_missing';continue
        proteins=[[e for e in entries[p]['polymer_entities'] or [] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein'] for p in pair]
        if not all(es and all(parent.motion.in_scope(e) for e in es) for es in proteins):
            log['decision']='outside_original_model_organism_scope';continue
        res=[entries[p]['rcsb_entry_info']['resolution_combined'] or [] for p in pair]
        if not all(v and 0<min(v)<=2.5 for v in res):
            log['decision']='resolution';continue
        codes={e['pdbx_entity_nonpoly']['comp_id'] for e in entries[h]['nonpolymer_entities'] or []}
        codes={c for c in codes-solvents if re.fullmatch('[A-Z0-9]{1,3}',c)}
        if not codes:
            log['decision']='no_reference_CCD';continue
        for ac,hc in matches:
            targets=[[e for e in es if ch in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']] for es,ch in zip(proteins,(ac,hc))]
            if any(len(x)!=1 for x in targets):continue
            apo,holo=(v[0] for v in targets)
            seq=parent.base.bank.sequence(apo)
            if seq!=parent.base.bank.sequence(holo) or not 30<=len(seq)<=800:continue
            chemistry=[''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split()) for e in (apo,holo)]
            if chemistry[0]!=chemistry[1]:continue
            uids=[set(e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []) for e in (apo,holo)]
            if len(uids[0] & uids[1])!=1:continue
            uid,=uids[0]&uids[1]
            for c in sorted(codes):
                key=source.digest('|'.join((a,h,ac,hc,c)))
                specs[key]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=c,uniprot_id=uid,cohort=NAME,physical_sampling_sha256=key)
                log['specifications']+=1
        if not log['specifications']:log['decision']='no_equal_chemical_construct_and_unambiguous_accession'
    selected=[specs[key] for key in sorted(specs)]
    freeze(EXP/'source_sample.json',selected)
    write_jsonl(OUT/'source_pair_audit.jsonl',checks)
    dump(OUT/'selection.json',dict(source_rows=len(rows),source_directional_pairs=len(pairs),unused_directional_pairs=len(novel),
        novel_matching_ECOD_pairs=len(chain_pairs),metadata_entries_requested=len(ids),metadata_entries_returned=len(entries),
        decisions=dict(Counter(r['decision'] for r in checks)),selected_specs=len(selected),
        selected_distinct_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in selected}),
        selected_accessions=sorted({r['uniprot_id'] for r in selected}),source_pair_audit_sha256=sha256(OUT/'source_pair_audit.jsonl')))
    print('REGISTERED',len(selected),'SPECS',flush=True)


def run():
    prepare()
    def record(path,value):
        if path==EXP/'candidates.json':value=[dict(r,source=ORIGIN) for r in value]
        freeze(path,value)
    with patch.multiple(parent,EXP=EXP,OUT=OUT,RES=RES,freeze=record), patch.multiple(
        parent.base,EXP=EXP,OUT=OUT,RES=RES,fetch_entries=lambda b:api.entries(RES/'metadata',b)):
        parent.metadata()
        parent.base.qualify_and_measure()
    print('FINAL',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
