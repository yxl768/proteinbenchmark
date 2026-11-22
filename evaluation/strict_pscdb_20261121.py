"""Recompute the authors' PSCDB sites after project-wide construct and family isolation."""
from collections import Counter,defaultdict
from copy import deepcopy
import csv
from functools import lru_cache
from io import TextIOWrapper
import json
import re
from unittest.mock import patch
from zipfile import ZipFile

from Bio import SeqIO
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_ahoj_enzyme_species_20261121 as enzymes
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_pscdb_20261121'
EXP,OUT,RES=(ROOT/f/NAME for f in ('experiments','review','resources'))
ORIGIN='PSCDB published ligand-free and ligand-bound diffraction structures across all seven motion categories'
SOURCE='https://dbarchive.biosciencedbc.jp/data/pscdb/LATEST/pscdb.zip'


def run():
    ahoj=enzymes.ahoj;green=ahoj.plants;cpu=ahoj.pl.census;idx=cpu.idx;family=idx.parent.base.family
    archive=RES/'pscdb.zip'
    assert sha256(archive)==load(archive.with_suffix('.zip.source.json'))['sha256']=='c1aa6d4313bef582d219420c98b26216595d0cd69e0831480f9df75a0d2ccedd'
    tax={int(k) for k in load(enzymes.EXP/'source_taxa.json')['taxa']}|idx.parent.motion.TAXA|set(green.crop.CROPS)|set(map(int,load(green.EXP/'source_taxa_and_entries.json')['taxa']))
    history=ROOT/'review/remaining_units_20261120/latest_verified.json'
    predecessors=(*green.evidence.COHORTS,'strict_cath_released_20261121','strict_released_siblings_20261121','strict_cryptosite_curated_20261121',
                  green.NAME,ahoj.NAME,'strict_ahoj_remainder_20261121',enzymes.NAME,'strict_enzyme_constructs_20261121')
    previous_files=[ROOT/'experiments'/n/'source_sample.json' for n in predecessors]
    cpu.register(EXP,ORIGIN,dict(source=SOURCE,article='https://doi.org/10.1093/nar/gkr966',public_archive=sha256(archive),code_sha256=sha256(__file__),
        prior_exposures={p.relative_to(ROOT).as_posix():sha256(p) for p in [history,*previous_files]},taxa=sorted(tax),
        selection='All 839 author paired entries and seven named motion categories. Use the actual directional author chains, both different deposited PDBs, and each specified single nonbuffer CCD. Exclude peptide or nucleic ligand mixtures. Restrict to exact constructs of ordinary metabolic and nutrient-binding proteins from listed source species. Both experimental datasets must have X-ray resolution <=2.5 A and equal canonical and full chemical target and protein partner constructs, no earlier target or folded-partner family overlap. Keep every previously unregistered direction/chain/CCD after ECOD, CATH and Pfam checks. Do not use author motion category as a truth label. Apply the unchanged registered local atomic, ligand, aperture, ROI, accessibility and sensitivity checks.'))
    with ZipFile(archive) as z:
        assert z.testzip() is None
        with z.open('pscdb.csv') as file: rows=list(csv.DictReader(TextIOWrapper(file,encoding='utf-8-sig')))
    pairs={}
    for r in rows:
        key=r['PSCID'];identity=(r['FreeID'],r['BoundID'],r['Ligands'])
        assert key not in pairs or pairs[key]==identity
        pairs[key]=identity
    assert (len(rows),len(pairs))==(1084,839)
    previous={ahoj.sibling.earlier.unit(r) for file in previous_files for r in load(file)}
    for f,h in load(history)['strict_pockets']['inputs_sha256'].items():
        if not f.endswith('.jsonl') or f.endswith('/measurements.jsonl'):continue
        assert sha256(ROOT/f)==h
        previous.update(ahoj.sibling.earlier.unit(r['candidate']) for r in read_jsonl(ROOT/f) if 'candidate' in r)
    registry=load(EXP/'exclusion_registry.json');oldp=set(registry['PDB']);oldpf=set(registry['Pfam'])
    oldseq={str(s.seq) for s in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')};olds=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    ids={p.split('_')[0].upper() for a,b,_ in pairs.values() for p in (a,b)}
    entries=cpu.entry_metadata(RES/'metadata',ids);ecod=official_chain_mapper(ids);rel,seen=ahoj.sibling.domain_ranges(ids,oldp);seen.update(registry['CATH'])
    solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    proteins=lambda e:[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein']
    def matches_scope(t):
        name=t['rcsb_polymer_entity']['pdbx_description'] or ''
        source={s['ncbi_taxonomy_id'] for s in t['rcsb_entity_source_organism'] or []}
        return bool(source and source<=tax and re.search(enzymes.ANNOTATION,name,re.I) and not re.search(green.EXCLUDE,name,re.I))
    def chemistry(t):
        ident=t['rcsb_polymer_entity_container_identifiers']
        return tuple(sorted(ident['uniprot_ids'] or [])),idx.parent.base.bank.sequence(t),''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split())
    raw_map=family.mappings;map_receipts={}
    @lru_cache(None)
    def overlay(p):
        doc=deepcopy(raw_map(p));cath=doc.setdefault('CATH',{});bad=set();path=family.RES/'mappings'/(p+'.json')
        assert sha256(path)==load(path.with_suffix('.source.json'))['sha256']
        for t in proteins(entries[p]):
            for chain in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']:
                old={k for k,v in cath.items() if k.split('.')[0] in {'1','2','3','4'} and any(m.get('chain_id')==chain for m in v['mappings'])}
                domains=rel[p].get(chain,[]);released={sf for _,sf,_ in domains}
                if (old and released and old!=released) or (old|released)&seen or any(b>len(chemistry(t)[1]) for _,_,ranges in domains for _,b in ranges):
                    bad.add(chain);continue
                for dom,sf,ranges in domains:
                    for a,b in ranges:cath.setdefault(sf,{'mappings':[]})['mappings'].append(dict(chain_id=chain,start={'residue_number':a},end={'residue_number':b},domain=dom,source='CATH v4.4.0 SEQRES'))
        map_receipts[p]=dict(PDBe=sha256(path),released=rel[p],excluded_chains=sorted(bad))
        return doc,bad
    audit=[];selected={}
    for psid,(free,bound,ligs) in sorted(pairs.items()):
        a,ac=free.upper().split('_');h,hc=bound.upper().split('_')
        log=dict(PSCID=psid,apo=a,holo=h,source_ligands=ligs);audit.append(log)
        codes={re.sub(r'^\d+x','',x.strip()) for x in ligs.split(',')}-solvents
        if '(' in ligs or not codes or any(not re.fullmatch('[A-Z0-9]{1,3}',l) for l in codes):log['reason']='complex_or_no_eligible_CCD';continue
        if a==h or a in oldp or h in oldp:log['reason']='same_or_historic_deposit';continue
        if a not in entries or h not in entries:log['reason']='obsolete_or_unavailable';continue
        eb=[entries[p] for p in (a,h)]
        if not all(any(x['method']=='X-RAY DIFFRACTION' for x in e['exptl']) and e['rcsb_entry_info']['resolution_combined'] and min(e['rcsb_entry_info']['resolution_combined'])<=2.5 for e in eb):
            log['reason']='method_or_resolution';continue
        pe=[proteins(e) for e in eb]
        if not all(group and all(map(matches_scope,group)) for group in pe):log['reason']='source_or_function';continue
        if sorted(map(chemistry,pe[0]))!=sorted(map(chemistry,pe[1])):log['reason']='unequal_deposited_protein_constructs';continue
        codes&={t['pdbx_entity_nonpoly']['comp_id'] for t in eb[1]['nonpolymer_entities'] or []}
        if not codes:log['reason']='CCD_missing_in_deposit';continue
        eligible=0;checks=Counter()
        for ca in sorted(set(ac)):
            for ch in sorted(set(hc)):
                chains=[(p,c) for p,c in ((a,ca),(h,ch))]
                tt=[[t for t in grp if c in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']] for grp,(_,c) in zip(pe,chains)]
                if any(len(v)!=1 for v in tt):checks['author_chain_mismatch']+=1;continue
                left,right=[v[0] for v in tt];u,s,k=chemistry(right)
                if chemistry(left)!=(u,s,k) or len(u)!=1 or not 30<=len(s)<=800 or s in oldseq:checks['target_construct_or_seen_sequence']+=1;continue
                if any({v['rcsb_pfam_accession'] for v in t['pfams'] or []}&oldpf for t in (left,right)):checks['historical_Pfam']+=1;continue
                d1,d2=[idx.parent.base.ecod_keys(ecod,p,c) for p,c in chains]
                if not d1 or d1!=d2 or d1&olds:checks['historical_or_unresolved_ECOD']+=1;continue
                if any(overlay(p)[1] for p,_ in chains):checks['historical_or_conflicting_CATH']+=1;continue
                for l in sorted(codes):
                    spec=(a,h,ca,ch,l)
                    if spec in previous:checks['already_registered']+=1;continue
                    sig=idx.source.digest('|'.join(spec));eligible+=1
                    if sig not in selected:selected[sig]=dict(zip(('apo','holo','apo_chain','holo_chain','ligand'),spec),uniprot_id=u[0],physical_sampling_sha256=sig,cohort=NAME,PSCIDs=[])
                    selected[sig]['PSCIDs'].append(psid)
        log.update(reason='registered' if eligible else 'chain_or_family_gate',eligible=eligible,chain_decisions=dict(checks))
    sample=[selected[k] for k in sorted(selected)]
    freeze(EXP/'released_domain_audit.json',json.loads(json.dumps(map_receipts)));freeze(EXP/'source_sample.json',sample)
    write_jsonl(OUT/'author_pairs.jsonl',audit)
    selection=dict(author_records=len(rows),author_pairs=len(pairs),author_categories=dict(Counter(k.split('.')[0] for k in pairs)),
        requested_entries=len(ids),retrieved_entries=len(entries),entry_or_source_reasons=dict(Counter(r['reason'] for r in audit)),
        registered_specs=len(sample),physical_pairs=len({tuple(sorted((r['apo'],r['holo']))) for r in sample}),source_sha256=sha256(archive))
    dump(OUT/'selection.json',selection);print('PSCDB_NOMINATIONS',selection,flush=True)
    with patch.object(family,'mappings',lambda p:overlay(p)[0]),patch.object(idx.parent.motion,'in_scope',matches_scope):
        cpu.family_and_geometry(EXP,OUT,RES,entries,ORIGIN)
    print('PSCDB_MEASURED',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
