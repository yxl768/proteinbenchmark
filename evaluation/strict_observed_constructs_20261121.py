"""Search fully observed eukaryotic constructs independently of published apo/holo links."""
from collections import defaultdict
from itertools import combinations
import re

from Bio import SeqIO
from conformation_grounding.io import ROOT, dump, load, sha256
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_plinder_20261121 as plinder
from evaluation.pocket_family_blind_20261115 import freeze

census = plinder.census
idx = census.idx
NAME = 'strict_observed_constructs_20261121'
EXP, OUT, RES = (ROOT / d / NAME for d in ('experiments','review','resources'))


def run():
    fields = [plinder.METADATA, plinder.CHAINS]
    tables = {f: sha256(plinder.src.get_table(f)) for f in fields}
    prior = [m.EXP / 'eligible_pool.json' for m in (census,plinder)]
    origin = 'All pairs of complete eukaryotic protein constructs in the PLINDER entry-chain archive, regardless of published system links'
    seen = census.register(EXP, origin, dict(index_sha256=tables, source_code_sha256=sha256(__file__),
        additional_exclusions={p.relative_to(ROOT).as_posix():sha256(p) for p in prior},
        sampling='All original eukaryotic model-organism X-ray entries <=2.0 A, no source-reported unresolved residues in either target, same source UniProt, canonical and chemical sequence, no historical PDB or measured pair. Check official family, chemistry and all partners. Try every distinct eligible receptor-chain pair and direction/CCD for each family (one representative author chain per entry and domain combination). Metadata alone selects samples; use the original strict site/grid pipeline.'))
    for p in prior:
        seen.update(tuple(sorted((r['apo'], r['holo']))) for r in load(p))
    reg = load(EXP/'exclusion_registry.json')
    occupied, pfam = set(reg['PDB']), set(reg['Pfam'])
    excluded = set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    seqs = {str(r.seq) for r in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    taxa = idx.parent.motion.original.TAXA | {559292}
    resolutions = {}
    for r in plinder.batches(plinder.METADATA,['entry_pdb_id','entry_source_taxonomy_ids','entry_resolution','entry_determination_method']):
        p = r['entry_pdb_id'].upper()
        organisms = set(r['entry_source_taxonomy_ids'] or [])
        if (p not in occupied and organisms and organisms <= taxa and r['entry_determination_method']=='X-RAY DIFFRACTION'
                and r['entry_resolution'] and 0 < r['entry_resolution'] <= 2.0):
            resolutions[p] = r['entry_resolution']
    constructs = defaultdict(set)
    for r in plinder.batches(plinder.CHAINS,['entry_pdb_id','chain_auth_id','chain_receptor_type','chain_sequence','chain_sequence_noncanonical',
                                             'chain_uniprot_ids','chain_num_unresolved_residues']):
        p = r['entry_pdb_id'].upper()
        if p not in resolutions or r['chain_receptor_type']!='protein' or r['chain_num_unresolved_residues']!=0: continue
        ids, seq, chem = r['chain_uniprot_ids'] or [], r['chain_sequence'], r['chain_sequence_noncanonical']
        if len(ids)==1 and seq and chem and 30<=len(seq)<=800 and seq not in seqs:
            constructs[ids[0],seq,chem].add((p,r['chain_auth_id']))
    repeated = {k:v for k,v in constructs.items() if len({p for p,c in v})>=2}
    mapping = official_chain_mapper({p for v in repeated.values() for p,c in v})
    domains = defaultdict(lambda:defaultdict(list))
    for k,members in repeated.items():
        for p,c in members:
            family = idx.parent.base.ecod_keys(mapping,p,c)
            if family and not family & excluded:
                domains[k,tuple(sorted(family))][p].append(c)
    repeated_domains = {k:v for k,v in domains.items() if len(v)>=2}
    entries = census.entry_metadata(RES/'metadata',{p for members in repeated_domains.values() for p in members})
    print('COMPLETE_TARGETS',len(resolutions),len(repeated),len(repeated_domains),len(entries),flush=True)
    solvents = idx.source.BUFFERS | idx.parent.motion.continuous.SOLVENT_CODES
    pool = {}
    families = set()
    for ((uid,seq,chem),family),members in sorted(repeated_domains.items()):
        valid = {}
        for p,chains in sorted(members.items()):
            e = entries[p]
            entities = [r for r in e['polymer_entities'] or [] if r['entity_poly']['rcsb_entity_polymer_type']=='Protein']
            if not entities or not all(idx.parent.motion.in_scope(r) for r in entities): continue
            targets = [r for r in entities if idx.parent.base.bank.sequence(r)==seq and not {v['rcsb_pfam_accession'] for v in r.get('pfams') or []}&pfam]
            accepted = sorted(c for c in chains if any(c in r['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'] for r in targets))
            if not accepted: continue
            lig = {n['pdbx_entity_nonpoly']['comp_id'] for n in e['nonpolymer_entities'] or []} - solvents
            valid[p] = (accepted[0],lig)
        for l,r in combinations(valid,2):
            if tuple(sorted((l,r))) in seen:continue
            for a,h in ((l,r),(r,l)):
                ac,al = valid[a]; hc,hl = valid[h]
                for ligand in sorted(hl-al):
                    if not re.fullmatch('[A-Z0-9]{1,3}',ligand):continue
                    key = idx.source.digest('|'.join((a,h,ac,hc,ligand)))
                    row = dict(apo=a,holo=h,apo_chain=ac,holo_chain=hc,uniprot_id=uid,ligand=ligand,cohort=NAME,physical_sampling_sha256=key)
                    assert key not in pool or pool[key]==row
                    pool[key] = row;families.add(family)
    rows = [pool[k] for k in sorted(pool)]
    freeze(EXP/'source_sample.json',rows)
    summary = dict(scope_entries=len(resolutions),repeated_complete_constructs=len(repeated),novel_domain_constructs_with_two_entries=len(repeated_domains),
        domain_candidate_entries=len(entries),eligible_domain_sets=len(families),selected_specs=len(rows),
        distinct_PDB_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in rows}),unsampled=0)
    dump(OUT/'selection.json',summary);print('REGISTERED',summary,flush=True)
    census.family_and_geometry(EXP,OUT,RES,entries,origin)
    print('FINAL',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
