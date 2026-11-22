"""Find experimental pocket pairs in the independently selected families of the ATLAS catalogue."""
from collections import defaultdict
from itertools import combinations
import re
from unittest.mock import patch

from conformation_grounding.io import ROOT, dump, load, sha256
from evaluation import atlas_family_panel_20261121 as atlas
from evaluation import strict_plinder_20261121 as pl
from evaluation.strict_all_reference_states_20261121 import PARENTS, NAME as ALL_STATES
from evaluation.pocket_family_blind_20261115 import freeze


NAME='strict_catalog_families_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def run():
    census,idx=pl.census,pl.idx
    roster=atlas.EXP/'eligible.json'; roots=(*PARENTS,ALL_STATES,'strict_source_recovery_20261121')
    prev=[ROOT/'experiments'/n/'source_sample.json' for n in roots]
    tables={k:sha256(pl.src.get_table(k)) for k in (pl.CHAINS,pl.METADATA)}
    origin='Experimental diffraction structures sharing accessions with independently family-screened ATLAS catalogue proteins'
    previous=census.register(EXP,origin,dict(roster_sha256=sha256(roster),source_tables=tables,source_sha256=sha256(__file__),
        previous_samples={s.relative_to(ROOT).as_posix():sha256(s) for s in prev},cap_per_accession=36,
        design='Use every benign model-organism accession passing the ATLAS family and sequence screen, independent of MD selection or trajectory outcomes. In deposited experimental chains search all pairs of identical canonical and chemical constructs with that accession; require diffraction <=2.5 A in both states. Exclude earlier sampled physical pairs. Nominate one direction and nonbuffer ligand per physical pair, prioritizing a ligand absent in the comparison then limiting resolution and archived unresolved residues, with hash ties. Round robin over accession/CCD, up to 36 physical pairs per accession. Save the whole eligible pool. Reverify target/partner chemistry and domain isolation and perform all original fixed-site geometry checks on real coordinates.'))
    for p in prev:previous.update(tuple(sorted((r['apo'],r['holo']))) for r in load(p))
    rows=load(roster);uids={r['uniprot'] for r in rows};pdbs={r['id'][:4].upper() for r in rows}
    metadata=census.entry_metadata(RES/'metadata',pdbs);allowed=defaultdict(set)
    for r in rows:
        p,ch=r['id'].split('_');e=metadata[p.upper()]
        target,=[t for t in e['polymer_entities'] or [] if ch in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
        assert idx.parent.base.bank.sequence(target)==r['sequence']
        tax={t['ncbi_taxonomy_id'] for t in target['rcsb_entity_source_organism'] or []};assert tax
        allowed[r['uniprot']].update(tax)
    taxa=set().union(*allowed.values());occupied=set(load(EXP/'exclusion_registry.json')['PDB']); screened={}
    for r in pl.batches(pl.METADATA,['entry_pdb_id','entry_resolution','entry_source_taxonomy_ids','entry_determination_method']):
        p=r['entry_pdb_id'].upper();t=set(r['entry_source_taxonomy_ids'] or []);v=r['entry_resolution']
        if p not in occupied and t and t<=taxa and v and 0<v<=2.5 and r['entry_determination_method']=='X-RAY DIFFRACTION':screened[p]=(v,t)
    groups=defaultdict(dict)
    for r in pl.batches(pl.CHAINS,['entry_pdb_id','chain_auth_id','chain_receptor_type','chain_uniprot_ids','chain_sequence','chain_sequence_noncanonical','chain_num_unresolved_residues']):
        p=r['entry_pdb_id'].upper();u=r['chain_uniprot_ids'] or [];seq=r['chain_sequence'];chem=r['chain_sequence_noncanonical']
        if (p not in screened or r['chain_receptor_type']!='protein' or len(u)!=1 or u[0] not in uids or not seq or not 30<=len(seq)<=800 or not chem
                or not screened[p][1]&allowed[u[0]]):continue
        c=r['chain_auth_id'];n=r['chain_num_unresolved_residues'];rank=(n if n is not None else len(seq),c)
        members=groups[u[0],seq,chem]
        if p not in members or rank<members[p]:members[p]=rank
    repeats={k:m for k,m in groups.items() if len(m)>1};ids={p for m in repeats.values() for p in m}
    metadata.update(census.entry_metadata(RES/'metadata',ids));solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    prot=idx.parent.motion; pool=defaultdict(dict)
    with patch.object(prot,'TAXA',prot.TAXA|taxa):
        for (uid,seq,chem),members in repeats.items():
            valid={}
            for p,(n,c) in members.items():
                if p not in metadata:continue
                e=metadata[p];proteins=[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
                if not proteins or not all(prot.in_scope(t) for t in proteins):continue
                target=[t for t in proteins if c in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']]
                if len(target)!=1 or idx.parent.base.bank.sequence(target[0])!=seq:continue
                ligand={t['pdbx_entity_nonpoly']['comp_id'] for t in e['nonpolymer_entities'] or []}-solvents
                valid[p]=(n,c,ligand)
            for a,b in combinations(sorted(valid),2):
                if (a,b) in previous:continue
                for apo,holo in ((a,b),(b,a)):
                    na,ac,al=valid[apo];nh,hc,hl=valid[holo]
                    for ccd in sorted(hl):
                        if not re.fullmatch('[A-Z0-9]{1,3}',ccd):continue
                        key=idx.source.digest('|'.join((apo,holo,ac,hc,ccd)))
                        rank=(ccd in al,max(screened[apo][0],screened[holo][0]),na+nh,key)
                        prior=pool[uid].get((a,b))
                        if prior and prior[0]<=rank:continue
                        pool[uid][a,b]=(rank,dict(apo=apo,holo=holo,apo_chain=ac,holo_chain=hc,ligand=ccd,uniprot_id=uid,cohort=NAME,
                            physical_sampling_sha256=key,shared_CCD=ccd in al))
        selected=[];eligible=[]
        for uid,group in sorted(pool.items()):
            by_ccd=defaultdict(list)
            for rank,r in sorted(group.values(),key=lambda e:e[0]):by_ccd[r['ligand']].append((rank,r))
            strata=sorted(by_ccd.values(),key=lambda b:b[0][0]);ordered=[block[i][1] for i in range(max(map(len,strata))) for block in strata if i<len(block)]
            selected.extend(ordered[:36]);eligible.extend(ordered)
        freeze(EXP/'eligible_pool.json',eligible);freeze(EXP/'source_sample.json',selected)
        freeze(EXP/'source_taxa.json',sorted(taxa));dump(OUT/'selection.json',dict(catalog_accessions=len(uids),source_domains=len(rows),
            repeated_constructs=len(repeats),verified_metadata_entries=len(ids),accessions_with_candidates=len(pool),eligible_pool=len(eligible),
            selected_specs=len(selected),remaining=len(eligible)-len(selected)))
        print('REGISTERED',load(OUT/'selection.json'),flush=True)
        census.family_and_geometry(EXP,OUT,RES,metadata,origin)
    print(NAME,load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
