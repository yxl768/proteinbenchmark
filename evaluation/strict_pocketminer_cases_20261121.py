"""Reassess the experimental test-pair table in the PocketMiner paper with the frozen assay."""
from collections import Counter
import re
from unittest.mock import patch

from Bio import SeqIO
from openpyxl import load_workbook
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from conformation_grounding.release_domain_reaudit import official_chain_mapper
from evaluation import strict_ahoj_enzyme_species_20261121 as enzymes
from evaluation import strict_reaudit_evidence_20261121 as previous
from evaluation.pocket_family_blind_20261115 import freeze

NAME='strict_pocketminer_cases_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
ORIGIN='PocketMiner paper, Supplementary Data 1, observed paired experimental structures in the novel cryptic pocket test set'
BOOK=RES/'41467_2023_36699_MOESM3_ESM.xlsx'
ARTICLE='https://doi.org/10.1038/s41467-023-36699-3'


def run():
    assert sha256(BOOK)==load(BOOK.with_suffix('.xlsx.source.json'))['sha256']=='bc8683a820719ae0ab2e22306baaa0b41a2bd623202549f4e4ef7851f1b3e710'
    book=load_workbook(BOOK,read_only=True,data_only=True)
    tables=[]
    for tab in ('validation_and_test_sets','validation_and_test_sets (2)'):
        sheet=book[tab]
        assert sheet['B4'].value=='Novel cryptic pocket set' and sheet['B42'].value.startswith('Cryptosite')
        tables.append([(n,r[2],r[4],r[6],r[7],r[8]) for n,r in enumerate(sheet.iter_rows(min_row=4,max_row=41,values_only=True),4)])
    assert tables[0]==tables[1] and len({(r[1],r[3]) for r in tables[0]})==38
    cpu=enzymes.ahoj.pl.census;idx=cpu.idx;green=enzymes.ahoj.plants
    tax=set(map(int,load(enzymes.EXP/'source_taxa.json')['taxa']))|idx.parent.motion.TAXA|set(green.crop.CROPS)|set(map(int,load(green.EXP/'source_taxa_and_entries.json')['taxa']))
    sources=[ROOT/'experiments'/n/'source_sample.json' for n in (*previous.COHORTS,*previous.FORMAL_RECOVERIES) if n!=NAME]
    old=load(ROOT/'review/remaining_units_20261120/latest_verified.json')['strict_pockets']
    cpu.register(EXP,ORIGIN,dict(publication=ARTICLE,workbook=sha256(BOOK),sheet='validation_and_test_sets',range='C4:I41',replicate_sheet='validation_and_test_sets (2)',
        previous_selected={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},old_geometry=old['inputs_sha256'],implementation=sha256(__file__),
        scope='All 38 author-nominated experimental pairs. Restrict raw structural processing to annotated ordinary metabolic, nutrient-binding or cellular proteins of specified benign species. Use the reported chains, single CCD and explicit residue number if specified. Multiple different ligand species or composite sites are not defined single-ligand cases. Check full chemical constructs, held-out sequence/Pfam/ECOD/CATH, and original strict atomic accessibility and volume criteria. No model predictions from the paper used as labels.',taxa=sorted(tax)))
    known={enzymes.ahoj.sibling.earlier.unit(r) for p in sources for r in load(p)}
    for f,h in old['inputs_sha256'].items():
        if f.endswith('.jsonl') and not f.endswith('/measurements.jsonl'):
            assert sha256(ROOT/f)==h
            known.update(enzymes.ahoj.sibling.earlier.unit(r['candidate']) for r in read_jsonl(ROOT/f) if 'candidate' in r)
    reg=load(EXP/'exclusion_registry.json')
    oldseq={str(s.seq) for s in SeqIO.parse(EXP/'excluded_sequences.fasta','fasta')}
    oldecod=set(map(tuple,load(EXP/'excluded_ECOD_H.json')))
    ids={p.upper() for _,a,_,b,_,_ in tables[0] for p in (a,b)}
    entries=cpu.entry_metadata(RES/'metadata',ids)
    ecod=official_chain_mapper(ids)
    solvents=idx.source.BUFFERS|idx.parent.motion.continuous.SOLVENT_CODES
    def allowed(t):
        name=t['rcsb_polymer_entity']['pdbx_description'] or ''
        org={v['ncbi_taxonomy_id'] for v in t['rcsb_entity_source_organism'] or []}
        return bool(org and org<=tax and re.search(enzymes.ANNOTATION,name,re.I) and not re.search(green.EXCLUDE,name,re.I))
    def chem(t):
        return (tuple(sorted(t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])),
                idx.parent.base.bank.sequence(t),''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split()))
    audit=[];selected=[];numbered={}
    for n,a,ca,h,ch,l in tables[0]:
        a,h=a.upper(),h.upper()
        row=dict(source_row=n,apo=a,holo=h,apo_chain=ca,holo_chain=ch,author_ligand=l);audit.append(row)
        m=re.fullmatch(r'(?:\d+x)?([A-Z0-9]{1,3})(?::(\d+))?',str(l))
        if not m or m[1] in solvents:row['reason']='compound_or_buffer_ligand';continue
        lig=m[1]
        if a==h or {a,h}&set(reg['PDB']) or (a,h,ca,ch,lig) in known:row['reason']='prior_deposit_or_geometry';continue
        if a not in entries or h not in entries:row['reason']='source_unavailable';continue
        es=[entries[p] for p in (a,h)]
        if not all(any(v['method']=='X-RAY DIFFRACTION' for v in e['exptl']) and e['rcsb_entry_info']['resolution_combined'] and min(e['rcsb_entry_info']['resolution_combined'])<=2.5 for e in es):
            row['reason']='method_or_resolution';continue
        proteins=[[t for t in e['polymer_entities'] or [] if t['entity_poly']['rcsb_entity_polymer_type']=='Protein'] for e in es]
        if not all(group and all(map(allowed,group)) for group in proteins):row['reason']='source_or_function';continue
        if sorted(map(chem,proteins[0]))!=sorted(map(chem,proteins[1])):row['reason']='unequal_deposited_constructs';continue
        core=[[t for t in group if c in t['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']] for group,c in zip(proteins,(ca,ch))]
        if any(len(ts)!=1 for ts in core):row['reason']='author_chain_unresolved';continue
        lft,rgt=[ts[0] for ts in core]
        u,seq,key=chem(rgt)
        if chem(lft)!=(u,seq,key) or len(u)!=1 or seq in oldseq:row['reason']='target_chemistry_or_seen_sequence';continue
        if any({v['rcsb_pfam_accession'] for v in t['pfams'] or []}&set(reg['Pfam']) for t in (lft,rgt)):row['reason']='historical_Pfam';continue
        da,db=[idx.parent.base.ecod_keys(ecod,p,c) for p,c in ((a,ca),(h,ch))]
        if not da or da!=db or da&oldecod:row['reason']='historical_or_unresolved_ECOD';continue
        spec=(a,h,ca,ch,lig)
        if m[2]:numbered[spec]=int(m[2])
        selected.append(dict(zip(('apo','holo','apo_chain','holo_chain','ligand'),spec),uniprot_id=u[0],cohort=NAME,
            physical_sampling_sha256=idx.source.digest('|'.join(spec))))
        row['reason']='registered'
    freeze(EXP/'source_sample.json',sorted(selected,key=lambda r:r['physical_sampling_sha256']))
    write_jsonl(OUT/'source_rows.jsonl',audit)
    stats=dict(author_pairs=len(audit),PDB_entries=len(ids),retrieved_metadata=len(entries),selected_specs=len(selected),
        reasons=dict(Counter(r['reason'] for r in audit)),workbook_sha256=sha256(BOOK))
    dump(OUT/'selection.json',stats);print('POCKETMINER_CASES',stats,flush=True)
    def published(r,site):
        spec=tuple(r[k] for k in ('apo','holo','apo_chain','holo_chain','ligand'))
        return spec not in numbered or (site['auth_chain']==r['holo_chain'] and int(site['auth_seq_id'])==numbered[spec])
    with patch.object(idx.parent.motion,'in_scope',allowed):
        cpu.family_and_geometry(EXP,OUT,RES,entries,ORIGIN,published)
    print('POCKETMINER_MEASURED',load(OUT/'summary.json'),flush=True)


if __name__=='__main__':run()
