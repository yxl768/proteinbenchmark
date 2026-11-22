"""Test experimental siblings of five literature-nominated food and industrial lipases."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import re
from unittest.mock import patch

from Bio import SeqIO
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_rcsb_census_20261121 as census
from evaluation import strict_reaudit_evidence_20261121 as evidence
from evaluation import strict_released_siblings_20261121 as siblings
from evaluation.pocket_family_blind_20261115 import freeze


NAME = 'strict_food_lipases_20261122'
EXP, OUT, RES = (ROOT / d / NAME for d in ('experiments', 'review', 'resources'))
SOURCE = 'Experimental structures of five naturally occurring fungal lipases with published lid or pocket data'
SEEDS = {'5A71':'P41365', '2VEO':'W3VKA4', '1EIN':'O59952', '1THG':'P22394', '3O0D':'Q9P8F7'}


def run():
    idx = census.idx
    family = idx.parent.base.family
    previous = [ROOT/'experiments'/name/'source_sample.json' for name in (*evidence.COHORTS, *evidence.FORMAL_RECOVERIES) if name != NAME]
    history = ROOT/'review/remaining_units_20261120/latest_verified.json'
    census.register(EXP, SOURCE, dict(implementation=sha256(__file__), seed_entries=SEEDS,
        RCSB_sources={p:'https://www.rcsb.org/structure/'+p for p in SEEDS},
        prior_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in [history,*previous]},
        selection='Use every current RCSB sibling of the five registered lipases. Single natural metabolic protein in the source organism. Both X-ray states <=2.5 A, equal accession, canonical sequence and full deposited chemical sequence, different PDB entries. Use all chain copies in both states and every nonbuffer ligand CCD. Exclude historical sites, deposits, sequence, Pfam, ECOD H and CATH superfamilies. Preserve classified CATH v4.4.0 and compatible PDBe ranges. Apply the same atomic, assembly, local accessibility, volume and sensitivity tests. Published lid descriptions only nominate accessions.'))
    seed_entries = census.entry_metadata(RES/'seeds',set(SEEDS))
    tax = {}
    for pdb,uid in SEEDS.items():
        target, = [t for t in seed_entries[pdb]['polymer_entities'] if (t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])==[uid]]
        tax[uid], = {o['ncbi_taxonomy_id'] for o in target['rcsb_entity_source_organism']}
    with ThreadPoolExecutor(max_workers=3) as pool:
        accessions = dict(zip(tax,pool.map(lambda u:sorted(idx.api.search_accession(RES/'accessions',u)),tax)))
    freeze(EXP/'source_entries.json',accessions)
    ids = set().union(*map(set,accessions.values()))
    entries = census.entry_metadata(RES/'metadata',ids)
    assert set(entries)==ids
    reg = load(EXP/'exclusion_registry.json')
    exposed = set(reg['PDB'])
    released, old_cath = siblings.domain_ranges(ids,exposed)
    old_cath.update(reg['CATH'])
    old_ecod = set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    old_seq = {str(s.seq) for s in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    ecod = official_chain_mapper(ids)
    solvent = idx.source.BUFFERS | idx.parent.motion.continuous.SOLVENT_CODES
    seen = {siblings.earlier.unit(r) for p in previous for r in load(p)}
    for path,digest in load(history)['strict_pockets']['inputs_sha256'].items():
        if path.endswith('.jsonl') and not path.endswith('/measurements.jsonl'):
            assert sha256(ROOT/path)==digest
            seen.update(siblings.earlier.unit(r['candidate']) for r in read_jsonl(ROOT/path) if 'candidate' in r)
    def allowed(t):
        u=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
        organism={o['ncbi_taxonomy_id'] for o in t['rcsb_entity_source_organism'] or []}
        return len(u)==1 and u[0] in tax and organism=={tax[u[0]]}
    mapped = {}
    records = []
    groups = defaultdict(list)
    for pdb,entry in sorted(entries.items()):
        r=dict(pdb=pdb);records.append(r)
        proteins=[t for t in entry['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
        resolution=entry['rcsb_entry_info']['resolution_combined'] or []
        if pdb in exposed: r['reason']='historical_deposit';continue
        if not resolution or min(resolution)>2.5 or not any(m['method']=='X-RAY DIFFRACTION' for m in entry['exptl']):r['reason']='method_or_resolution';continue
        if len(proteins)!=1 or not allowed(proteins[0]):r['reason']='different_partner_or_source';continue
        t=proteins[0];ident=t['rcsb_polymer_entity_container_identifiers'];uid,=ident['uniprot_ids']
        seq=idx.parent.base.bank.sequence(t);chemical=''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split())
        if not 30<=len(seq)<=800 or seq in old_seq or {d['rcsb_pfam_accession'] for d in t['pfams'] or []}&set(reg['Pfam']):r['reason']='sequence_length_or_historical_Pfam';continue
        r['chains']={}
        for ch in sorted(ident['auth_asym_ids']):
            ek=idx.parent.base.ecod_keys(ecod,pdb,ch)
            if not ek or ek&old_ecod:r['chains'][ch]='unresolved_or_historical_ECOD';continue
            if pdb not in mapped:mapped[pdb]=family.mappings(pdb)
            cath=mapped[pdb].setdefault('CATH',{})
            online={k for k,v in cath.items() if k.split('.')[0] in {'1','2','3','4'} and any(m.get('chain_id')==ch for m in v['mappings'])}
            domains=released[pdb].get(ch,[]);official={k for _,k,_ in domains}
            if (online|official)&old_cath or (online and official and online!=official) or not (online|official) or any(b>len(seq) for _,_,ranges in domains for _,b in ranges):
                r['chains'][ch]='unresolved_conflicting_or_historical_CATH';continue
            for dom,sf,ranges in domains:
                for a,b in ranges:cath.setdefault(sf,{'mappings':[]})['mappings'].append(dict(chain_id=ch,domain=dom,start={'residue_number':a},end={'residue_number':b},source='CATH v4.4.0 SEQRES'))
            ligands=sorted({v['pdbx_entity_nonpoly']['comp_id'] for v in entry['nonpolymer_entities'] or []}-solvent)
            groups[uid,seq,chemical,tuple(sorted(ek)),tuple(sorted(online|official))].append((pdb,ch,ligands))
            r['chains'][ch]='eligible'
        r['reason']='eligible' if 'eligible' in r['chains'].values() else 'domain_gate'
    write_jsonl(OUT/'entry_audit.jsonl',records)
    selected={}
    for (uid,*_),states in groups.items():
        for (a,ac,_),(h,hc,ligs) in permutations(states,2):
            if a==h:continue
            for lig in ligs:
                key=(a,h,ac,hc,lig)
                if not re.fullmatch(r'[A-Z0-9]{1,3}',lig) or key in seen:continue
                tag=idx.source.digest('|'.join(key))
                selected[tag]=dict(zip(('apo','holo','apo_chain','holo_chain','ligand'),key),uniprot_id=uid,cohort=NAME,physical_sampling_sha256=tag)
    freeze(EXP/'source_sample.json',[selected[k] for k in sorted(selected)])
    report=dict(deposits=len(ids),accession_deposits={k:len(v) for k,v in accessions.items()},seed_count=len(SEEDS),
        selected_specs=len(selected),selected_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in selected.values()}),
        entry_reasons=dict(Counter(r['reason'] for r in records)),chain_decisions=dict(Counter(v for r in records for v in r.get('chains',{}).values())))
    dump(OUT/'selection.json',report);print('LIPASE_DEPOSITS',report,flush=True)
    with patch.object(family,'mappings',lambda p:mapped[p]),patch.object(idx.parent.motion,'in_scope',allowed):
        census.family_and_geometry(EXP,OUT,RES,entries,SOURCE)
    print('LIPASE_SITES',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
