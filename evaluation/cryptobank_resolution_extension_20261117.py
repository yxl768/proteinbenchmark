"""High-resolution experimental candidates extending beyond the archived metadata intersection."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from pathlib import Path
import argparse,json,re
import numpy as np
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import cryptobank_pocket_screen_20261117 as initial
from evaluation import pocket_family_blind_20261115 as family
from evaluation import pocket_blind_geometry_20261115 as geometry
from evaluation import md_reaudit_pockets_20261114 as original

EXP=ROOT/'experiments/cryptobank_high_resolution_20261117'
OUT=ROOT/'review/cryptobank_high_resolution_20261117'
RES=ROOT/'resources/cryptobank_high_resolution_20261117'
MAX_SPEC_PER_ACCESSION=6
MAX_TOTAL=384

def select():
    known,hashes=initial.metadata()
    registry=load(initial.EXP/'exclusion_registry.json');old_pdb=set(registry['PDB'])
    accession_pool=set()
    for entry in known.values():
        for ent in entry['polymer_entities'] or []:
            tax={v['ncbi_taxonomy_id'] for v in ent.get('rcsb_entity_source_organism') or []}
            pf={v['rcsb_pfam_accession'] for v in ent.get('pfams') or []}
            if tax and tax<=original.TAXA and pf and not pf.intersection(registry['Pfam']):
                accession_pool.update(ent['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])
    selection_protocol=dict(source=load(initial.source.RES/'data_receipt.json'),original_metadata_sha256=hashes,registry_sha256=sha256(initial.EXP/'exclusion_registry.json'),
        scope='Additional adaptive discovery cohort. Both states experimental, external crypticity flag true, both resolutions positive and <=1.80 A. At least one PDB outside the previous 14,674-entry metadata archive. Restrict to matched single UniProt accession with a previous approved source-taxonomy and nonoverlapping Pfam record. Recheck the actual two constructs, domains and all long partners before labeling.',
        sample='Remove all exposed benchmark PDB IDs, retain distinct PDBs, nonbuffer ligand. Select up to six distinct unordered PDB pairs per accession by physical-spec SHA; round-robin in SHA(accession) order up to 384 specs. No new geometric outcomes used for selection.',
        label='External prediction only nominates coordinates. Use exactly the original frozen CCD/full-atom, volume, aperture, probe, two fits, all assemblies and Monte Carlo rules.')
    family.freeze(EXP/'selection_protocol.json',selection_protocol)
    columns={'rcsb_id','rcsb_id_apo','auth_asym_id','auth_asym_id_apo','ligandId','alphafold','crypticity','uniprot_id','uniprot_id_apo','resolution','resolution_apo'}
    total,col=initial.external_columns(columns)
    def cell(name,index):
        levels,codes=col[name];i=int(codes[index]);return levels[i] if i>=0 else ''
    mask=np.ma.filled(col['crypticity'][1],False).astype(bool) & ~np.ma.filled(col['alphafold'][1],True).astype(bool)
    for name in ('resolution','resolution_apo'):
        raw=np.ma.filled(col[name][1],np.nan);mask &= (raw>0)&(raw<=1.8)
    for name in ('uniprot_id','uniprot_id_apo'):
        levels,codes=col[name];qual=np.array([v in accession_pool for v in levels]+[False]);mask &= qual[codes]
    levels_h,hcodes=col['rcsb_id'];levels_a,acodes=col['rcsb_id_apo']
    def flags(levels,registry):
        return np.array([v.upper() in registry for v in levels]+[False])
    mask &= ~(flags(levels_h,known)[hcodes] & flags(levels_a,known)[acodes])
    mask &= ~(flags(levels_h,old_pdb)[hcodes] | flags(levels_a,old_pdb)[acodes])
    unique=defaultdict(dict);eligible_rows=0
    for index in np.flatnonzero(mask):
        uid=cell('uniprot_id',index)
        if uid!=cell('uniprot_id_apo',index):continue
        a,h=[cell(n,index).upper() for n in ('rcsb_id_apo','rcsb_id')]
        ac,hc,lig=[cell(n,index) for n in ('auth_asym_id_apo','auth_asym_id','ligandId')]
        if a==h or not all(re.fullmatch('[0-9][A-Z0-9]{3}',v) for v in (a,h)) or not ac or not hc or not lig or lig in original.BUFFERS:continue
        eligible_rows+=1;key=original.digest('|'.join((a,h,ac,hc,lig)));pair=tuple(sorted((a,h)))
        old=unique[uid].get(pair)
        if old is None or key<old['physical_sampling_sha256']:
            unique[uid][pair]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,physical_sampling_sha256=key,source_row=int(index),source_resolutions=[float(col[n][1][index]) for n in ('resolution','resolution_apo')])
    pools={k:sorted(rows.values(),key=lambda r:r['physical_sampling_sha256']) for k,rows in unique.items()}
    selected=[]
    for depth in range(MAX_SPEC_PER_ACCESSION):
        for uid in sorted(pools,key=original.digest):
            if depth<len(pools[uid]) and len(selected)<MAX_TOTAL:selected.append(pools[uid][depth])
    family.freeze(EXP/'source_sample.json',selected)
    report=dict(source_rows=total,qualifying_source_rows=eligible_rows,unique_source_accessions=len(pools),eligible_pdb_pairs_by_accession=sum(len(v) for v in pools.values()),selected=len(selected),selected_accessions=len({r['uniprot_id'] for r in selected}),new_to_metadata_archive=len({r[k] for r in selected for k in ('apo','holo') if r[k] not in known}))
    dump(OUT/'selection.json',report);print(report,flush=True)

def prepare():
    selected=load(EXP/'source_sample.json')
    entries,_=initial.metadata();ids=sorted({r[k] for r in selected for k in ('apo','holo')})
    missing=sorted(set(ids)-entries.keys());original.RES=RES
    blocks=[missing[i:i+25] for i in range(0,len(missing),25)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(original.metadata_batch,blocks):
            entries.update({e['rcsb_id']:e for e in batch if e})
    relevant={k:entries[k] for k in ids if k in entries};family.freeze(EXP/'original_entries.json',relevant)
    parent=initial.EXP
    for n in ['exclusion_registry.json','excluded_sequences.fasta']:
        p=EXP/n;raw=(parent/n).read_bytes()
        if p.exists():assert p.read_bytes()==raw
        else:p.write_bytes(raw)
    reg=load(EXP/'exclusion_registry.json')
    from Bio import SeqIO
    seqs={str(r.seq) for r in SeqIO.parse(str(EXP/'excluded_sequences.fasta'),'fasta')}
    audit=[];specs=[]
    for r in selected:
        row=dict(candidate_id=r['physical_sampling_sha256']);audit.append(row)
        if any(r[k] not in entries for k in ('apo','holo')):row['status']='metadata_unavailable';continue
        targets=[];tax=set()
        for pdb,ch in [(r['holo'],r['holo_chain']),(r['apo'],r['apo_chain'])]:
            hits=[e for e in entries[pdb]['polymer_entities'] or [] if ch in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'] and e['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            if len(hits)!=1:break
            e=hits[0];t={v['ncbi_taxonomy_id'] for v in e.get('rcsb_entity_source_organism') or []}
            if not t or not t<=original.TAXA or r['uniprot_id'] not in (e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []):break
            targets.append(e);tax.update(t)
        if len(targets)!=2:row['status']='source_chain_taxon_or_accession_mismatch';continue
        ref,tar=targets;seq=initial.sequence(ref)
        if seq!=initial.sequence(tar) or not 30<=len(seq)<=800:row['status']='full_sequence_or_length';continue
        if r['ligand'] not in {v['pdbx_entity_nonpoly']['comp_id'] for v in entries[r['holo']].get('nonpolymer_entities') or []}:row['status']='ligand_not_in_deposit';continue
        pf={v['rcsb_pfam_accession'] for e in targets for v in e.get('pfams') or []}
        if seq in seqs or pf.intersection(reg['Pfam']):row['status']='old_sequence_or_Pfam';continue
        row['status']='eligible_metadata'
        specs.append(dict(r,source='CryptoBank 19099155 high-resolution extension',sequence=seq,source_sequence_length=len(seq),source_pfams=sorted(pf),
            source_taxonomy_ids=sorted(tax),title=ref['rcsb_polymer_entity']['pdbx_description'],family_prescreen='eligible_metadata',
            reference_entity=ref['rcsb_polymer_entity_container_identifiers']['entity_id'],target_entity=tar['rcsb_polymer_entity_container_identifiers']['entity_id']))
    write_jsonl(OUT/'metadata_audit.jsonl',audit);family.freeze(EXP/'candidates.json',specs)
    protocol=load(parent/'protocol.json')
    family.freeze(EXP/'protocol.json',dict(selection_sha256=sha256(EXP/'selection_protocol.json'),selected_sha256=sha256(EXP/'source_sample.json'),metadata_sha256=sha256(EXP/'original_entries.json'),guard='Original domain coverage, Pfam/CATH, all long-partner MMseqs homology and geometry rules.',resource_limits=protocol['resource_limits'],strict_screen_sha256=protocol['strict_screen_sha256']))
    print('Original metadata',len(relevant),'/',len(ids),dict(Counter(r['status'] for r in audit)),flush=True)

def compute(spec):
    geometry.EXP=EXP;geometry.OUT=OUT
    return geometry.compute(spec)

def screen():
    family.EXP=geometry.EXP=EXP;family.OUT=geometry.OUT=OUT
    family.family_audit()
    entries=load(EXP/'original_entries.json')
    # The original domain coverage implementation only needs an RCSB metadata directory.
    complete_dir=RES/'combined_for_coverage';single=complete_dir/'metadata/snapshot.json'
    family.freeze(single,{'data':{'entries':list(entries.values())}})
    original.RES=complete_dir
    geometry.qualify()
    initial.EXP,initial.OUT=EXP,OUT
    specs=initial.partner_check(load(EXP/'qualified_candidates.json'),entries)
    ids=sorted({r[k] for r in specs for k in ('apo','holo')})
    def fetch(pdb):
        original.fetch('https://files.rcsb.org/download/'+pdb+'.cif',original.RAW/(pdb+'.cif'))
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,ids))
    from evaluation.cryptobench_alternates_20261113 import CCD,fetch as fetch_ccd
    for ligand in sorted({r['ligand'] for r in specs}):fetch_ccd('https://files.rcsb.org/ligands/download/'+ligand+'.cif',CCD/(ligand+'.cif'))
    rows=[];measurements=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(compute,specs):
            row=result['row'];row['source']='Original coordinates, CryptoBank high-resolution discovery cohort';rows.append(row)
            measurements.extend(dict(m,candidate_id=row['candidate']['physical_sampling_sha256']) for m in result['measurements'])
    write_jsonl(OUT/'geometry_cases.jsonl',rows);write_jsonl(OUT/'measurements.jsonl',measurements)
    technical=[r['reason'] for r in rows if r.get('reason','').startswith(('OSError','PermissionError','ConnectionError','HTTPError','Timeout'))];assert not technical
    pos=[r for r in rows if r['classification']!='evidence_insufficient']
    summary=dict(selected=len(load(EXP/'source_sample.json')),metadata_eligible=len(load(EXP/'candidates.json')),qualified_specs=len(specs),qualified_domain_sets=sorted({r['conservative_family'] for r in specs}),positive_specs=len(pos),positive_domain_sets=sorted({r['candidate']['conservative_family'] for r in pos}),reasons=dict(Counter(r.get('reason','measured') for r in rows)),sensitivity_measurements=len(measurements),complete=len(rows)==len(specs),model_generations=0)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['select','prepare','screen']);step=parser.parse_args().step
    {'select':select,'prepare':prepare,'screen':screen}[step]()
