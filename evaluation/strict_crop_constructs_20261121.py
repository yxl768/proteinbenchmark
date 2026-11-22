"""Screen exact deposited constructs from ten named crop species with unchanged family and site rules."""
from collections import defaultdict
from itertools import combinations
import re
from unittest.mock import patch

from Bio import SeqIO
from conformation_grounding.io import ROOT, dump, load, sha256
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_plinder_20261121 as pl
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation.strict_complete_sites_20261121 import PARENTS, NAME as CLEAN_REFERENCE


NAME = 'strict_crop_constructs_20261121'
EXP, OUT, RES = (ROOT / d / NAME for d in ('experiments', 'review', 'resources'))
CROPS = {3562:'Spinacia oleracea', 3708:'Brassica napus', 3847:'Glycine max', 3880:'Medicago truncatula',
         3888:'Pisum sativum', 4081:'Solanum lycopersicum', 4113:'Solanum tuberosum', 4513:'Hordeum vulgare',
         4565:'Triticum aestivum', 4577:'Zea mays'}


def run():
    idx, census = pl.census.idx, pl.census
    tables = {n:sha256(pl.src.get_table(n)) for n in (pl.METADATA, pl.CHAINS)}
    earlier = (*PARENTS, CLEAN_REFERENCE, 'strict_near_complete_20261121', 'strict_near_remainder_20261121')
    parents = [ROOT/'experiments'/n/'source_sample.json' for n in earlier]
    origin = 'Experimental diffraction deposits of ten crop species in the PLINDER chain archive'
    previous = census.register(EXP, origin, dict(taxonomy={str(k):v for k,v in CROPS.items()}, index_sha256=tables, code_sha256=sha256(__file__),
        previous_selections={p.relative_to(ROOT).as_posix():sha256(p) for p in parents},
        design='Enumerate all homogeneous crop-species X-ray entries <=2.5 A. Require exact accession, canonical and chemical construct and known, equal ECOD H sets outside all historical exposures. For every unused pair retain both reference directions, all non-buffer CCDs (even if present in both entries) and the lexicographically first author chain per construct and domain. All source criteria are independent of target geometry and model results. Keep prior family and partner guards, local atom quality and all strict geometry thresholds. Report as a supplementary taxonomic source.'))
    for p in parents:
        previous.update(tuple(sorted((r['holo'],r['apo']))) for r in load(p))
    reg=load(EXP/'exclusion_registry.json'); pdbs=set(reg['PDB']); pf=set(reg['Pfam'])
    excluded=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    seqs={str(r.seq) for r in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    deposits={}
    fields=['entry_pdb_id','entry_source_taxonomy_ids','entry_resolution','entry_determination_method']
    for r in pl.batches(pl.METADATA,fields):
        p=r['entry_pdb_id'].upper(); taxa=set(r['entry_source_taxonomy_ids'] or [])
        if (p not in pdbs and len(taxa)==1 and taxa<=CROPS.keys() and r['entry_determination_method']=='X-RAY DIFFRACTION'
                and r['entry_resolution'] and 0<r['entry_resolution']<=2.5):
            deposits[p]=next(iter(taxa))
    groups=defaultdict(set)
    for r in pl.batches(pl.CHAINS,['entry_pdb_id','chain_auth_id','chain_receptor_type','chain_sequence','chain_sequence_noncanonical','chain_uniprot_ids']):
        p=r['entry_pdb_id'].upper(); seq=r['chain_sequence']; chem=r['chain_sequence_noncanonical']; ids=r['chain_uniprot_ids'] or []
        if (p in deposits and r['chain_receptor_type']=='protein' and seq and 30<=len(seq)<=800 and chem and seq not in seqs and len(ids)==1):
            groups[deposits[p],ids[0],seq,chem].add((p,r['chain_auth_id']))
    repeated={k:rows for k,rows in groups.items() if len({p for p,_ in rows})>=2}
    mapped=official_chain_mapper({p for rows in repeated.values() for p,c in rows})
    buckets=defaultdict(lambda: defaultdict(list))
    for construct, rows in repeated.items():
        for p,c in rows:
            family=idx.parent.base.ecod_keys(mapped,p,c)
            if family and not family & excluded:
                buckets[construct,tuple(sorted(family))][p].append(c)
    groups={k:rows for k,rows in buckets.items() if len(rows)>=2}
    entries=census.entry_metadata(RES/'metadata',{p for rows in groups.values() for p in rows})
    solvents=idx.source.BUFFERS | idx.parent.motion.continuous.SOLVENT_CODES
    rows={}
    with patch.object(idx.parent.motion,'TAXA',set(CROPS)):
        for ((taxon,uid,seq,chem),family),members in sorted(groups.items()):
            usable={}
            for p,chains in sorted(members.items()):
                if p not in entries:continue
                e=entries[p]; proteins=[s for s in e['polymer_entities'] or [] if s['entity_poly']['rcsb_entity_polymer_type']=='Protein']
                if not proteins or not all(idx.parent.motion.in_scope(s) for s in proteins):continue
                targets=[s for s in proteins if idx.parent.base.bank.sequence(s)==seq and not {f['rcsb_pfam_accession'] for f in s.get('pfams') or []}&pf]
                eligible=sorted(c for c in chains if any(c in s['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'] for s in targets))
                if eligible:
                    codes={s['pdbx_entity_nonpoly']['comp_id'] for s in e['nonpolymer_entities'] or []}-solvents
                    usable[p]=(eligible[0],codes)
            for a,b in combinations(sorted(usable),2):
                if (a,b) in previous:continue
                for apo,holo in ((a,b),(b,a)):
                    ac,al=usable[apo]; hc,hl=usable[holo]
                    for ligand in sorted(hl):
                        if not re.fullmatch(r'[A-Z0-9]{1,3}',ligand):continue
                        key=idx.source.digest('|'.join((apo,holo,ac,hc,ligand)))
                        rows[key]=dict(apo=apo,holo=holo,apo_chain=ac,holo_chain=hc,ligand=ligand,uniprot_id=uid,
                            physical_sampling_sha256=key,cohort=NAME,present_in_comparison_entry=ligand in al,source_taxon=taxon)
        sample=[rows[k] for k in sorted(rows)]; freeze(EXP/'source_sample.json',sample)
        result=dict(source_entries=len(deposits),by_species={name:sum(t==tax for t in deposits.values()) for tax,name in CROPS.items()},
            repeated_constructs=len(repeated),family_qualified_constructs=len(groups),selected_specs=len(rows),
            physical_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in sample}),shared_reference_CCD=sum(r['present_in_comparison_entry'] for r in sample))
        dump(OUT/'selection.json',result); print('CROP_SELECTION',result,flush=True)
        census.family_and_geometry(EXP,OUT,RES,entries,origin)
    print(NAME,load(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    run()
