"""Prospective broader source stratum, with unchanged strict pocket geometry."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import re
import numpy as np
from Bio import SeqIO
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from evaluation import cryptobank_pocket_screen_20261117 as source
from evaluation import md_reaudit_pockets_20261114 as original
from evaluation import pocket_family_blind_20261115 as family
from evaluation import strict_resolution_remaining_20261118 as screen_impl

NAME='strict_broad_taxa_20261119'
EXP,OUT,RES=[ROOT/d/NAME for d in ['experiments','review','resources']]
PARENT=ROOT/'experiments/strict_resolution_remaining_20261118'
ADDITIONAL_PRIOR=[]
MAX_ACCESSIONS=128


def select():
    OUT.mkdir(parents=True,exist_ok=True)
    for n in ['exclusion_registry.json','excluded_sequences.fasta']:
        p=EXP/n;p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():assert p.read_bytes()==(PARENT/n).read_bytes()
        else:p.write_bytes((PARENT/n).read_bytes())
    prior_files=[ROOT/'experiments'/s/n for s,n in [
        ('cryptobank_pocket_20261117','candidates.json'),('cryptobank_remainder_20261117','candidates.json'),
        ('cryptobank_high_resolution_20261117','source_sample.json'),('strict_resolution_remaining_20261118','source_sample.json'),
        ('strict_reference_extension_20261118','candidates.json'),('strict_test_family_extension_20261118','source_sample.json')]]
    prior_files=[p for p in prior_files+ADDITIONAL_PRIOR if p.exists()]
    seen_keys={r['physical_sampling_sha256'] for p in prior_files for r in load(p)}
    seen_uid={r['uniprot_id'] for p in prior_files for r in load(p) if r.get('uniprot_id')}
    family.freeze(EXP/'selection_protocol.json',dict(
        source=load(source.source.RES/'data_receipt.json'),
        previous_candidates_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in prior_files},
        exclusion_registry_sha256=sha256(EXP/'exclusion_registry.json'),
        acquisition='Separate prospective source cohort: remove the earlier13-taxonomy whitelist and archived-metadata-intersection filter. All experimental, author crypticity=true, both resolutions positive<=1.8A, exact matched nonempty accession. Exclude all previously sampled accessions, physical specifications and exposed PDBs. Require experimental source-organism metadata but do not select by species. This is an acquisition expansion, not a geometry threshold change.',
        selection=f'Minimum physical-spec SHA per unordered PDB pair; at most3 pairs per accession; first{MAX_ACCESSIONS} accessions in SHA order, then round-robin by depth, at most{MAX_ACCESSIONS*3}specifications. Full canonical construct equality, ligand presence, CATH/Pfam/MMseqs and official ECOD checked before original geometry. No model output or geometry used for selection.',
        geometry='Unchanged CCD, full-heavy-atom, aperture, volume, all assemblies, independent fit/probe/grid and Monte Carlo requirements; chemical adducts and unmatched modifications excluded after geometry as well. Source cryptic annotations never supply a study label.',
        scope='Discovery only until geometry, chemical state and family independence pass, followed by a separately frozen blind QA generation and scoring. Zero qualified specimens is not completion of blind QA.',
        max_accessions=MAX_ACCESSIONS,max_specs_per_accession=3,max_specs=MAX_ACCESSIONS*3,
        excluded_previous_accessions=len(seen_uid),thresholds_unchanged=True,model_generations=0))
    wanted={'rcsb_id','rcsb_id_apo','auth_asym_id','auth_asym_id_apo','ligandId','alphafold','crypticity','uniprot_id','uniprot_id_apo','resolution','resolution_apo'}
    total,col=source.external_columns(wanted)
    def cell(name,i):
        levels,codes=col[name];k=int(codes[i]);return levels[k] if k>=0 else ''
    mask=np.ma.filled(col['crypticity'][1],False).astype(bool)&~np.ma.filled(col['alphafold'][1],True).astype(bool)
    for n in ['resolution','resolution_apo']:
        val=np.ma.filled(col[n][1],np.nan);mask&=(val>0)&(val<=1.8)
    registry=load(EXP/'exclusion_registry.json');old_pdb=set(registry['PDB'])
    pools=defaultdict(dict)
    for i in np.flatnonzero(mask):
        uid=cell('uniprot_id',i)
        if not uid or uid!=cell('uniprot_id_apo',i) or uid in seen_uid:continue
        a,h=[cell(n,i).upper() for n in ['rcsb_id_apo','rcsb_id']]
        ac,hc,lig=[cell(n,i) for n in ['auth_asym_id_apo','auth_asym_id','ligandId']]
        if a==h or a in old_pdb or h in old_pdb or not ac or not hc or not lig or lig in original.BUFFERS:continue
        if not all(re.fullmatch('[0-9][A-Z0-9]{3}',p) for p in [a,h]):continue
        key=original.digest('|'.join([a,h,ac,hc,lig]));pair=tuple(sorted([a,h]))
        if key in seen_keys:continue
        old=pools[uid].get(pair)
        if old is None or key<old['physical_sampling_sha256']:
            pools[uid][pair]=dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,ligand=lig,uniprot_id=uid,
                physical_sampling_sha256=key,source_row=int(i),source_resolutions=[float(col[n][1][i]) for n in ['resolution','resolution_apo']])
    ordered=sorted(pools,key=original.digest)[:MAX_ACCESSIONS]
    ranked={uid:sorted(pools[uid].values(),key=lambda r:r['physical_sampling_sha256'])[:3] for uid in ordered}
    selected=[ranked[u][d] for d in range(3) for u in ordered if len(ranked[u])>d]
    family.freeze(EXP/'source_sample.json',selected)
    result=dict(source_rows=total,eligible_accessions=len(pools),selected_accessions=len(ordered),selected=len(selected),previous_accessions_excluded=len(seen_uid))
    dump(OUT/'selection.json',result);print(json.dumps(result),flush=True)


def prepare():
    selected=load(EXP/'source_sample.json');entries,_=source.metadata()
    ids={r[k] for r in selected for k in ['apo','holo']};missing=sorted(ids-entries.keys());original.RES=RES
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in pool.map(original.metadata_batch,[missing[i:i+25] for i in range(0,len(missing),25)]):
            entries.update({r['rcsb_id']:r for r in batch if r})
    relevant={p:entries[p] for p in sorted(ids) if p in entries};family.freeze(EXP/'original_entries.json',relevant)
    seqs={str(r.seq) for r in SeqIO.parse(str(EXP/'excluded_sequences.fasta'),'fasta')}
    registry=load(EXP/'exclusion_registry.json');specs=[];audit=[]
    for r in selected:
        row=dict(candidate_id=r['physical_sampling_sha256']);audit.append(row)
        if any(r[k] not in relevant for k in ['apo','holo']):row['status']='metadata_unavailable';continue
        targets=[];tax=set()
        for pdb,ch in [(r['holo'],r['holo_chain']),(r['apo'],r['apo_chain'])]:
            hit=[e for e in relevant[pdb]['polymer_entities'] or [] if e['entity_poly']['rcsb_entity_polymer_type']=='Protein' and ch in e['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            if len(hit)!=1:break
            e=hit[0];t={v['ncbi_taxonomy_id'] for v in e.get('rcsb_entity_source_organism') or []}
            if not t or r['uniprot_id'] not in (e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []):break
            targets.append(e);tax|=t
        if len(targets)!=2:row['status']='source_chain_organism_or_accession_mismatch';continue
        ref,tar=targets;seq=source.sequence(ref)
        if seq!=source.sequence(tar) or not 30<=len(seq)<=800:row['status']='full_sequence_or_length';continue
        if r['ligand'] not in {e['pdbx_entity_nonpoly']['comp_id'] for e in relevant[r['holo']].get('nonpolymer_entities') or []}:row['status']='ligand_not_in_deposit';continue
        pf={v['rcsb_pfam_accession'] for e in targets for v in e.get('pfams') or []}
        if seq in seqs or pf&set(registry['Pfam']):row['status']='old_sequence_or_Pfam';continue
        row['status']='eligible_metadata'
        specs.append(dict(r,source='CryptoBank experimental broad-taxonomy discovery20261119',sequence=seq,source_sequence_length=len(seq),source_pfams=sorted(pf),
            source_taxonomy_ids=sorted(tax),title=ref['rcsb_polymer_entity']['pdbx_description'],family_prescreen='eligible_metadata',
            reference_entity=ref['rcsb_polymer_entity_container_identifiers']['entity_id'],target_entity=tar['rcsb_polymer_entity_container_identifiers']['entity_id']))
    write_jsonl(OUT/'metadata_audit.jsonl',audit);family.freeze(EXP/'candidates.json',specs)
    protocol=load(PARENT/'protocol.json')
    family.freeze(EXP/'protocol.json',dict(selection_sha256=sha256(EXP/'selection_protocol.json'),selected_sha256=sha256(EXP/'source_sample.json'),metadata_sha256=sha256(EXP/'original_entries.json'),
        guard='Original domain coverage, Pfam/CATH, long-partner MMseqs and official ECOD requirements; no taxonomy whitelist.',resource_limits=protocol['resource_limits'],strict_screen_sha256=protocol['strict_screen_sha256']))
    report=dict(metadata_records=len(relevant),requested=len(ids),metadata_missing=len(ids-set(relevant)),reasons=dict(Counter(r['status'] for r in audit)),eligible=len(specs))
    dump(OUT/'metadata_summary.json',report);print(json.dumps(report),flush=True)


def screen():
    screen_impl.EXP,screen_impl.OUT,screen_impl.RES=EXP,OUT,RES
    screen_impl.screen()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['select','prepare','screen']);a=p.parse_args();{'select':select,'prepare':prepare,'screen':screen}[a.step]()
