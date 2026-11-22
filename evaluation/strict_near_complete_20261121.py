"""Search additional nearly complete deposits, preserving every local atomic/geometry rule."""
from collections import defaultdict
from itertools import combinations
import re

from Bio import SeqIO
from conformation_grounding.io import ROOT,dump,load,sha256
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_plinder_20261121 as pl
from evaluation.strict_complete_sites_20261121 import PARENTS,NAME as COMPLETE
from evaluation.pocket_family_blind_20261115 import freeze

census=pl.census;idx=census.idx
NAME='strict_near_complete_20261121'
EXP,OUT,RES=(ROOT/p/NAME for p in ('experiments','review','resources'))
CAP=24


def run():
    tables={n:sha256(pl.src.get_table(n)) for n in (pl.METADATA,pl.CHAINS)}
    files=[ROOT/'experiments'/n/'source_sample.json' for n in (*PARENTS,COMPLETE)]
    origin='Whole PLINDER deposited-chain census with at least 95 percent of each construct resolved'
    seen=census.register(EXP,origin,dict(archived_sources_sha256=tables,additional_exclusions={p.relative_to(ROOT).as_posix():sha256(p) for p in files},
        design='All original eukaryotic model organism X-ray deposits <=2.5 A, at least 95% of the target modeled in both; local heavy atom, all-partner and chemistry rules unchanged. Exact deposited canonical sequence, chemical sequence, accession and ECOD matching. Select new PDB pairs based on differing non-buffer CCD, with one direction and reference site CCD per physical pair per family, ranked by larger difference in resolution-independent ligand inventory, then fewer missing residues, then best limiting resolution and SHA. Across accession/CCD combinations round-robin, up to 24 distinct pairs per new domain combination. Seal pool before physical measurement and model outputs.',
        cap_per_domain_set=CAP,implementation_sha256=sha256(__file__)))
    for p in files:seen.update(tuple(sorted((r['apo'],r['holo']))) for r in load(p))
    reg=load(EXP/'exclusion_registry.json');pdbs=set(reg['PDB']);pfs=set(reg['Pfam']);excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    seen_seqs={str(r.seq) for r in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    taxa=idx.parent.motion.original.TAXA|{559292};res={}
    for r in pl.batches(pl.METADATA,['entry_pdb_id','entry_source_taxonomy_ids','entry_resolution','entry_determination_method']):
        p=r['entry_pdb_id'].upper();t=set(r['entry_source_taxonomy_ids'] or [])
        if p not in pdbs and t and t<=taxa and r['entry_determination_method']=='X-RAY DIFFRACTION' and r['entry_resolution'] and 0<r['entry_resolution']<=2.5:res[p]=r['entry_resolution']
    raw=defaultdict(list)
    for r in pl.batches(pl.CHAINS,['entry_pdb_id','chain_receptor_type','chain_auth_id','chain_sequence','chain_sequence_noncanonical','chain_uniprot_ids','chain_num_unresolved_residues']):
        p=r['entry_pdb_id'].upper();n=r['chain_num_unresolved_residues'];seq=r['chain_sequence'];chem=r['chain_sequence_noncanonical'];uids=r['chain_uniprot_ids'] or []
        if p not in res or r['chain_receptor_type']!='protein' or n is None or not seq or not chem or not 30<=len(seq)<=800 or seq in seen_seqs or n<0 or n*20>len(seq) or len(uids)!=1:continue
        raw[uids[0],seq,chem].append((p,r['chain_auth_id'],n))
    repeats={s:rows for s,rows in raw.items() if len({p for p,c,n in rows})>=2}
    mapper=official_chain_mapper({p for rows in repeats.values() for p,c,n in rows})
    domain=defaultdict(dict)
    for k,rows in repeats.items():
        for p,c,n in rows:
            fam=idx.parent.base.ecod_keys(mapper,p,c)
            if not fam or fam&excluded:continue
            group=domain[k,tuple(sorted(fam))]
            if p not in group or (n,c)<group[p]:group[p]=(n,c)
    qualified={k:x for k,x in domain.items() if len(x)>=2}
    entries=census.entry_metadata(RES/'metadata',{p for g in qualified.values() for p in g});solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    print('NEAR_COMPLETE',len(res),len(repeats),len(qualified),len(entries),flush=True)
    families=defaultdict(dict)
    for ((uid,seq,chem),fam),pdb in qualified.items():
        valid={}
        for p,(n,c) in pdb.items():
            e=entries[p];proteins=[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            if not proteins or not all(idx.parent.motion.in_scope(t) for t in proteins):continue
            target=[t for t in proteins if c in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
            if len(target)!=1 or idx.parent.base.bank.sequence(target[0])!=seq or {v['rcsb_pfam_accession'] for v in target[0].get('pfams') or []}&pfs:continue
            lig={t['pdbx_entity_nonpoly']['comp_id'] for t in e['nonpolymer_entities'] or []}-solvents
            valid[p]=(n,c,lig)
        for a,b in combinations(sorted(valid),2):
            if (a,b) in seen:continue
            for apo,h in ((a,b),(b,a)):
                na,ac,al=valid[apo];nh,hc,hl=valid[h]
                for lig in sorted(hl-al):
                    if not re.fullmatch('[A-Z0-9]{1,3}',lig):continue
                    key=idx.source.digest('|'.join((apo,h,ac,hc,lig)))
                    rank=(-len(al^hl),na+nh,max(res[apo],res[h]),key);earlier=families[fam].get((a,b))
                    if earlier and earlier[0]<=rank:continue
                    r=dict(apo=apo,holo=h,apo_chain=ac,holo_chain=hc,uniprot_id=uid,ligand=lig,cohort=NAME,
                        physical_sampling_sha256=key,unresolved_positions=[na,nh],selection_rank=rank)
                    families[fam][a,b]=(rank,r)
    chosen=[];pool=[]
    for fam,members in sorted(families.items()):
        strata=defaultdict(list)
        for rank,r in sorted(members.values(),key=lambda x:x[0]):strata[r['uniprot_id'],r['ligand']].append((rank,r))
        buckets=sorted(strata.values(),key=lambda g:g[0][0])
        ordered=[g[i][1] for i in range(max(map(len,buckets))) for g in buckets if i<len(g)]
        chosen.extend(ordered[:CAP]);pool.extend(ordered)
    # Freeze JSON-compatible ranks so an interrupted run can be resumed verbatim.
    for r in pool:r['selection_rank']=list(r['selection_rank'])
    freeze(EXP/'eligible_pool.json',pool);freeze(EXP/'source_sample.json',chosen)
    summary=dict(deposition_scope=len(res),repeated_constructs=len(repeats),domain_qualified_constructs=len(qualified),source_metadata=len(entries),
        eligible_pool=len(pool),family_domain_sets=len(families),selected_specs=len(chosen),remaining=len(pool)-len(chosen))
    dump(OUT/'selection.json',summary);print('REGISTERED',summary,flush=True)
    census.family_and_geometry(EXP,OUT,RES,entries,origin)
    print('FINAL',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
