"""Test the published ligand chain of natural, exact-sequence PLINDER apo/holo pairs."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import re

from Bio import SeqIO
from conformation_grounding.io import ROOT,dump,load,sha256
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import plinder_source_20261121 as src
from evaluation import strict_rcsb_census_20261121 as census
from evaluation.pocket_family_blind_20261115 import freeze

idx=census.idx
NAME='strict_plinder_20261121'
EXP,OUT,RES=(ROOT/p/NAME for p in ('experiments','review','resources'))
METADATA='entry_metadata';CHAINS='entry_chains';LINKS='linked_apo_structures'
CAP=10


def batches(table,columns):
    f=src.pq.ParquetFile(src.RES/(table+'.parquet'))
    for batch in f.iter_batches(batch_size=8192,columns=columns):
        yield from batch.to_pylist()


def labels(field):
    items=field.split('_')
    if not all(re.fullmatch(r'[A-Za-z0-9,-]+\.[A-Za-z0-9]+',i) for i in items):return ()
    return tuple(sorted({i.split('.')[-1] for i in items}))


def nonpolymer_entries(batch):
    fields='rcsb_id nonpolymer_entities{pdbx_entity_nonpoly{comp_id} rcsb_nonpolymer_entity_container_identifiers{asym_ids}}'
    q='{entries(entry_ids:'+json.dumps(batch)+'){'+fields+'}}'
    path=RES/'ligand_annotations'/(idx.source.digest(q)+'.json')
    if not path.exists():
        url='https://data.rcsb.org/graphql';data=idx.api.fetch_json(url,{'query':q})
        freeze(path,data);freeze(path.with_suffix('.source.json'),dict(query=q,url=url,sha256=sha256(path)))
    assert sha256(path)==load(path.with_suffix('.source.json'))['sha256']
    return {e['rcsb_id']:{c:ent['pdbx_entity_nonpoly']['comp_id'] for ent in e['nonpolymer_entities'] or []
            for c in ent['rcsb_nonpolymer_entity_container_identifiers']['asym_ids']} for e in load(path)['data']['entries'] if e}


def run():
    origin='PLINDER-2026-09 deposited apo-chain links and explicit holo-system ligand chain'
    sources={n:sha256(src.get_table(n)) for n in (METADATA,CHAINS,LINKS)}
    seen=census.register(EXP,origin,dict(index_sha256=sources,source_code_sha256=sha256(__file__),maximum_per_ECOD_set=CAP,
        design='Read all archived apo-chain links. Require X-ray structures at <=2.5 A, both deposited organisms in the original model-organism scope, exact canonical and chemical protein sequences, matched UniProt accession, matching ECOD H outside the complete history, and no previous benchmark PDB or measured pair. Use the receptor and ligand label chains encoded by PLINDER. Nominate original RCSB heavy atoms only on the named ligand chain. Exclude overlapping pairs with the parallel RCSB census pool independent of geometry. Within each novel ECOD combination rank distinct pairs by fewest total unresolved chain positions, then lower source pocket sequence-compatible structure lDDT, higher experimental resolution, PLINDER rank and digest. Sample up to ten pairs per group, rotating receptor accession; keep eligible untested pool. Family, chemistry, grid, probe, sensitivity and evidence controls identical to frozen benchmark.'))
    cfile=census.EXP/'eligible_pool.json'
    assert cfile.is_file()
    freeze(EXP/'parallel_source_exclusion.json',dict(path=cfile.relative_to(ROOT).as_posix(),sha256=sha256(cfile)))
    seen.update(tuple(sorted((r['apo'],r['holo']))) for r in load(cfile))
    reg=load(EXP/'exclusion_registry.json');occupied=set(reg['PDB']);excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    seqs={str(r.seq) for r in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    allowed=idx.parent.motion.TAXA
    meta={};n=0
    for r in batches(METADATA,['entry_pdb_id','entry_source_taxonomy_ids','entry_resolution','entry_determination_method']):
        n+=1;p=r['entry_pdb_id'].upper();tax=set(r['entry_source_taxonomy_ids'] or [])
        if p in occupied or not tax&allowed or tax-(allowed|{562}):continue
        if r['entry_determination_method']=='X-RAY DIFFRACTION' and r['entry_resolution'] and 0<r['entry_resolution']<=2.5:
            meta[p]=r['entry_resolution']
    assert n==load((src.RES/(METADATA+'.parquet')).with_suffix('.source.json'))['rows']
    links=[];needed=set();dispositions=Counter()
    for r in batches(LINKS,['reference_system_id','source_entry_id','source_chain_asym_id','source_chain_auth_id','rank','min_protein_lddt_weighted_sum']):
        parts=r['reference_system_id'].split('__');a=r['source_entry_id'].upper();h=parts[0].upper()
        if a==h or a not in meta or h not in meta or tuple(sorted((a,h))) in seen:
            dispositions['entry_scope_resolution_or_previous_pair']+=1;continue
        if len(parts)!=4 or not labels(parts[2]) or not labels(parts[3]):
            dispositions['unresolved_system_layout']+=1;continue
        receptors=labels(parts[2]);ligands=labels(parts[3]);key=(a,r['source_chain_asym_id'])
        links.append((key,r['source_chain_auth_id'],h,receptors,ligands,r['rank'],r['min_protein_lddt_weighted_sum'],r['reference_system_id']))
        needed.add(key);needed.update((h,c) for c in receptors);dispositions['retained_for_source_chain_check']+=1
    assert sum(dispositions.values())==load((src.RES/(LINKS+'.parquet')).with_suffix('.source.json'))['rows']
    chains={}
    for r in batches(CHAINS,['entry_pdb_id','chain_asym_id','chain_auth_id','chain_receptor_type','chain_sequence','chain_sequence_noncanonical','chain_uniprot_ids','chain_num_unresolved_residues']):
        key=(r['entry_pdb_id'].upper(),r['chain_asym_id'])
        if key not in needed or r['chain_receptor_type']!='protein':continue
        uids=r['chain_uniprot_ids'] or [];seq=r['chain_sequence'];chem=r['chain_sequence_noncanonical']
        if len(uids)!=1 or not seq or not chem or not 30<=len(seq)<=800 or seq in seqs:continue
        record=(r['chain_auth_id'],uids[0],seq,chem,r['chain_num_unresolved_residues'])
        assert key not in chains or chains[key]==record
        chains[key]=record
    matched=[]
    for (a,al),ac,h,receptors,ligands,rank,lddt,system in links:
        aa=chains.get((a,al))
        if not aa or aa[0]!=ac:continue
        for label in receptors:
            hh=chains.get((h,label))
            if not hh or aa[1:4]!=hh[1:4]:continue
            missing=sum(int(x) if x is not None else 10000 for x in (aa[4],hh[4]))
            matched.append((a,ac,h,hh[0],aa[1],ligands,missing,rank,lddt,system))
    mapping=official_chain_mapper({p for r in matched for p in (r[0],r[2])})
    eligible=[]
    for row in matched:
        a,ac,h,hc=row[:4]
        ka,kb=(idx.parent.base.ecod_keys(mapping,p,c) for p,c in ((a,ac),(h,hc)))
        if ka and ka==kb and not ka&excluded:eligible.append((tuple(sorted(ka)),row))
    print('PLINDER',sum(dispositions.values()),'MATCHED',len(matched),'NOVEL_DOMAIN',len(eligible),flush=True)
    ids=sorted({x[1][2] for x in eligible});components={}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for m in workers.map(nonpolymer_entries,[ids[i:i+20] for i in range(0,len(ids),20)]):components.update(m)
    solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    specs={}
    for fam,(a,ac,h,hc,uid,ligands,missing,rank,lddt,system) in eligible:
        for label in ligands:
            code=components.get(h,{}).get(label)
            if not code or not re.fullmatch('[A-Z0-9]{1,3}',code) or code in solvents:continue
            key=idx.source.digest('|'.join((a,h,ac,hc,code)))
            priority=(missing,lddt if lddt is not None else 101,max(meta[a],meta[h]),rank,key)
            if key not in specs:specs[key]=dict(score=priority,family=fam,labels=set(),systems=set(),a=a,ac=ac,h=h,hc=hc,uid=uid,code=code)
            spec=specs[key];assert (spec['family'],spec['uid'])==(fam,uid)
            spec['score']=min(spec['score'],priority);spec['labels'].add(label);spec['systems'].add(system)
    by_family=defaultdict(dict)
    for key,s in specs.items():
        rec=dict(apo=s['a'],holo=s['h'],apo_chain=s['ac'],holo_chain=s['hc'],uniprot_id=s['uid'],ligand=s['code'],cohort=NAME,
            physical_sampling_sha256=key,source_ligand_labels=sorted(s['labels']),published_systems=sorted(s['systems']),selection_rank=list(s['score']))
        pair=tuple(sorted((s['a'],s['h'])));store=by_family[s['family']]
        if pair not in store or tuple(store[pair]['selection_rank'])>s['score']:store[pair]=rec
    pool=[];chosen=[]
    for fam,choices in sorted(by_family.items()):
        groups=defaultdict(list)
        for rec in sorted(choices.values(),key=lambda r:r['selection_rank']):groups[rec['uniprot_id']].append(rec)
        buckets=sorted(groups.values(),key=lambda rows:rows[0]['selection_rank'])
        ordered=[rows[i] for i in range(max(map(len,buckets))) for rows in buckets if i<len(rows)]
        pool.extend(ordered);chosen.extend(ordered[:CAP])
    freeze(EXP/'eligible_pool.json',pool);freeze(EXP/'source_sample.json',chosen)
    summary=dict(source_entries=n,source_links=sum(dispositions.values()),entry_matched=len(links),exact_source_chain_matches=len(matched),
                 novel_ECOD_matches=len(eligible),receptor_and_ligand_specs=len(specs),eligible_pool=len(pool),
                 candidate_families=len(by_family),selected_specs=len(chosen),remaining=len(pool)-len(chosen),source_decisions=dict(dispositions))
    dump(OUT/'selection.json',summary);print('REGISTERED',summary,flush=True)
    entries=census.entry_metadata(RES/'metadata',{r[k] for r in chosen for k in ('apo','holo')})
    census.family_and_geometry(EXP,OUT,RES,entries,origin,lambda row,site:site['label_asym_id'] in row['source_ligand_labels'])
    print('FINAL',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
