"""Examine other ligand-bearing reference states and chain copies of the four new accessions."""
from collections import Counter, defaultdict
from itertools import combinations, product
import json
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256
from evaluation import strict_apobind_siblings_20261121 as siblings
from evaluation.pocket_family_blind_20261115 import freeze

index=siblings.index
NAME='strict_alternate_references_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def run():
    plan=load(siblings.EXP/'selection_protocol.json')
    registered=set()
    for name,digest in plan['prior_geometry'].items():
        assert sha256(ROOT/name)==digest
        for row in read_jsonl(ROOT/name):
            c=row['candidate'];registered.add(c.get('parent_physical_sampling_sha256',c['physical_sampling_sha256']))
    sources=dict(plan['prior_selections'])
    p=siblings.EXP/'source_sample.json';sources[p.relative_to(ROOT).as_posix()]=sha256(p)
    for path,digest in sources.items():
        assert sha256(ROOT/path)==digest
        registered.update(r['physical_sampling_sha256'] for r in load(ROOT/path))
    refs=siblings.references()
    approved=defaultdict(set)
    for (uid,*rest),construct in refs.items():approved[uid].add(construct)
    entries={}
    receipts={}
    ids=sorted(set().union(*(index.api.search_accession(siblings.RES/'accessions',u) for u in approved)))
    for start in range(0,len(ids),18):
        batch=ids[start:start+18]
        query='{entries(entry_ids:'+json.dumps(batch)+'){'+index.parent.base.ENTRY_FIELDS+'}}'
        data=siblings.RES/'metadata'/(index.source.digest(query)+'.json')
        receipts[data.relative_to(ROOT).as_posix()]=sha256(data)
        receipt=load(data.with_suffix('.source.json'))
        assert receipt['query']==query and receipts[data.relative_to(ROOT).as_posix()]==receipt['sha256']
        entries.update((e['rcsb_id'],e) for e in load(data)['data']['entries'] if e)
    assert set(entries)==set(ids) and len(entries)==load(siblings.OUT/'selection.json')['source_entries']
    freeze(EXP/'selection_protocol.json',dict(
        source='All RCSB entries returned for the accessions in the two new family-qualified source cohorts',
        selection='Use all accession-indexed deposits matching any previously qualified chemical and canonical construct, independent of pocket measurements or model scores. Both resolution ceilings are 2.5 A and all protein entities must satisfy the registered organism restriction. For every unordered pair of different PDB entries, take both directions, all author-chain copy combinations and every nonbuffer reference CCD absent from the other deposit. Remove only identical previously registered chain/ligand/direction specifications, preserving different physical measurements within a PDB pair. Run every remaining specification with the same benchmark family, chemical, geometric and assembly checks.',
        source_entries_sha256=receipts,prior_selection_sha256=sources,prior_geometry_sha256=plan['prior_geometry'],
        parent_protocol_sha256=sha256(siblings.EXP/'selection_protocol.json'),
        original_plan_sha256=plan['original_plan_sha256'],implementation_sha256=plan['implementation_sha256'],
        explicit_site_kernel_sha256=plan['explicit_site_kernel_sha256'],classifier_sha256=plan['classifier_sha256'],
        exclusion_files_sha256=plan['exclusion_files_sha256'],source_code_sha256=sha256(__file__)))
    for name in index.REGISTRY_FILES:
        dst=EXP/name
        if not dst.exists():dst.write_bytes((siblings.EXP/name).read_bytes())
        assert sha256(dst)==plan['exclusion_files_sha256'][name]
    occupied=set(load(EXP/'exclusion_registry.json')['PDB'])
    solvents=index.source.BUFFERS|index.parent.motion.continuous.SOLVENT_CODES
    by_construct=defaultdict(list)
    for pdb,e in sorted(entries.items()):
        res=e['rcsb_entry_info']['resolution_combined'] or []
        if pdb in occupied or not res or not 0<min(res)<=2.5:continue
        proteins=[r for r in e['polymer_entities'] if r['entity_poly']['rcsb_entity_polymer_type']=='Protein']
        if not proteins or not all(index.parent.motion.in_scope(p) for p in proteins):continue
        ligands={p['pdbx_entity_nonpoly']['comp_id'] for p in e['nonpolymer_entities'] or []}
        chains=defaultdict(set)
        for r in proteins:
            ident=r['rcsb_polymer_entity_container_identifiers']
            chem=(index.parent.base.bank.sequence(r),''.join(r['entity_poly']['pdbx_seq_one_letter_code'].split()))
            for uid in set(ident['uniprot_ids'] or []) & approved.keys():
                if chem in approved[uid]:chains[uid,chem].update(ident['auth_asym_ids'])
        for k,cs in chains.items():by_construct[k].append((pdb,sorted(cs),ligands))
    specs={};prior=0;pair_pool=set()
    for (uid,chem),members in by_construct.items():
        for left,right in combinations(members,2):
            for (a,acs,a_lig),(h,hcs,h_lig) in ((left,right),(right,left)):
                for lig in sorted(h_lig-a_lig-solvents):
                    if not re.fullmatch('[A-Z0-9]{1,3}',lig):continue
                    pair_pool.add(tuple(sorted((a,h))))
                    for ac,hc in product(acs,hcs):
                        key=index.source.digest('|'.join((a,h,ac,hc,lig)))
                        if key in registered:prior+=1;continue
                        assert key not in specs
                        specs[key]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,uniprot_id=uid,ligand=lig,physical_sampling_sha256=key,cohort=NAME)
    chosen=[specs[k] for k in sorted(specs)]
    freeze(EXP/'source_sample.json',chosen)
    selected=dict(source_entries=len(entries),accessions=sorted(approved),eligible_unordered_pairs=len(pair_pool),
        selected_specs=len(specs),previously_registered_specs=prior,
        selected_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in chosen}),
        by_accession=dict(Counter(r['uniprot_id'] for r in chosen)),unexamined_registered_specifications=0)
    dump(OUT/'selection.json',selected);print('REGISTERED',selected,flush=True)
    def save(p,value):
        if p==EXP/'candidates.json':value=[dict(r,source='Alternative ligand-bearing RCSB reference and explicit author-chain copies') for r in value]
        freeze(p,value)
    with patch.multiple(index.parent,EXP=EXP,OUT=OUT,RES=RES,freeze=save), patch.multiple(
        index.parent.base,EXP=EXP,OUT=OUT,RES=RES,fetch_entries=lambda b:[entries[p] for p in b]):
        index.parent.metadata();index.parent.base.qualify_and_measure()
    print('FINAL',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
