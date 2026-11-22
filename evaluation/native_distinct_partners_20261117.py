"""Check fresh deposits for exact pairs of proteins with distinct UniProt accessions."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
import json
import gemmi
import numpy as np
from scipy.spatial.distance import cdist

from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from conformation_grounding import release_task_recompute as geo
from evaluation.cryptobank_pocket_screen_20261117 import metadata,sequence
from evaluation.md_reaudit_pockets_20261114 import TAXA,fetch
from evaluation.native_family_expansion_20261115 import complete_state,digest
from evaluation.native_heterocomplexes_20261110 import make_pair
from evaluation.pocket_family_blind_20261115 import freeze

EXP=ROOT/'experiments/native_distinct_partners_20261117'
OUT=ROOT/'review/native_distinct_partners_20261117'
RAW=ROOT/'resources/native_distinct_partners_20261117/structures'

def metadata_groups(entries):
    groups=defaultdict(list)
    for pdb,entry in entries.items():
        entities=entry['polymer_entities'] or []
        partners=defaultdict(set)
        for e in entities:
            seq=sequence(e)
            taxa={v['ncbi_taxonomy_id'] for v in e.get('rcsb_entity_source_organism') or []}
            accessions=e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
            if e['entity_poly']['rcsb_entity_polymer_type']!='Protein' or len(seq)<20 or not all([taxa,taxa<=TAXA,accessions]):
                break
            partners[seq].update(accessions)
        else:
            if len(partners)==2 and set.isdisjoint(*partners.values()) and sum(map(len,partners))<=2046:
                groups[tuple(sorted(partners))].append(pdb)
    return groups

def main():
    entries,hashes=metadata()
    groups=metadata_groups(entries)
    prior_manifests=[ROOT/'review/native_family_expansion_20261115/screen.jsonl',ROOT/'review/native_pool_extension_20261117/screen.jsonl',ROOT/'review/remaining_tasks_20261110/heteromers/candidates.jsonl',ROOT/'review/native_heteromer_recombine_20261117/pair_audit.jsonl']
    known=set()
    for p,(k1,k2) in zip(prior_manifests,[('apo','holo'),('apo','holo'),('reference','other'),('A','B')],strict=True):
        known.update(tuple(sorted((r[k1],r[k2]))) for r in read_jsonl(p))
    panel=ROOT/'review/native_pool_extension_20261117/native_family_sequences.fasta'
    from Bio import SeqIO
    oldseq={str(r.seq) for r in SeqIO.parse(str(panel),'fasta')}
    pool=[]
    for sequences,ids in groups.items():
        if oldseq.intersection(sequences):continue
        for a,b in combinations(sorted(ids),2):
            if (a,b) not in known:pool.append(dict(A=a,B=b,partner_sequences=list(sequences)))
    pool.sort(key=lambda r:(r['A'],r['B']))
    freeze(EXP/'protocol.json',dict(metadata_sha256=hashes,exclusions={p.relative_to(ROOT).as_posix():sha256(p) for p in prior_manifests},
        native_panel_sha256=sha256(panel),selection='All unused distinct-PDB pairs from the whole archived RCSB metadata corpus with identical full sequences of two protein types, disjoint nonempty UniProt accessions, all entities in pre-existing taxa and length >=20. Exclude prior native-panel exact partner sequences. Download previously absent coordinates. All pairs assessed including failures.',
        native='Original deposited biological assembly 1 and matched complete stoichiometry. All unique canonical backbone N/CA/C/O at occupancy one and <=2046 total residues. Contact threshold 8 A with frozen margin of 1 A across unlike chain types, at least one natural gained/lost contact. Independent parser and independent family verification required for new QA.',
        model_data_used_for_selection=False,script_sha256=sha256(__file__)))
    freeze(EXP/'candidate_pairs.json',pool)
    signatures={r[k]:set(r['partner_sequences']) for r in pool for k in ('A','B')}
    rawindex={}
    for folder in [ROOT/'resources',ROOT/'structures']:
        for p in sorted(folder.rglob('*.cif')):
            if p.stem.upper() in signatures:rawindex.setdefault(p.stem.upper(),p)
    def source(pdb):
        try:
            p=rawindex.get(pdb)
            if p is None:
                p=RAW/(pdb+'.cif')
                fetch('https://files.rcsb.org/download/'+pdb+'.cif',p)
            return pdb,p,None
        except Exception as exc:return pdb,None,type(exc).__name__+':'+str(exc)
    states={};audits={}
    with ThreadPoolExecutor(max_workers=4) as work:
        for pdb,path,err in work.map(source,sorted(signatures)):
            if err:
                audits[pdb]=dict(passed=False,reason='retrieval_error',detail=err);continue
            row=dict(path=path.relative_to(ROOT).as_posix(),sha256=sha256(path));audits[pdb]=row
            try:
                st=gemmi.read_structure(str(path))
                assert st.info['_entry.id'].upper()==pdb,'entry_id_differs'
                assert all(set(e.full_sequence)<=set(geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                state=complete_state(path)
                assert {c['sequence'] for c in state['chains']}==signatures[pdb],'assembly_does_not_contain_both_exact_sequences'
                states[pdb]=state;row.update(passed=True,chains=len(state['chains']),residues=sum(len(c['sequence']) for c in state['chains']))
            except (AssertionError,KeyError,ValueError,RuntimeError) as exc:row.update(passed=False,reason=str(exc))
    dump(OUT/'state_audit.json',audits)
    geo.read_cif=lru_cache(maxsize=2)(geo.read_cif)
    rows=[];cases=[]
    for r in pool:
        a,b=r['A'],r['B'];row=dict(A=a,B=b);rows.append(row)
        if a not in states or b not in states:row['reason']='ineligible_state';continue
        pair=[states[a],states[b]]
        if Counter(c['sequence'] for c in pair[0]['chains'])!=Counter(c['sequence'] for c in pair[1]['chains']):row['reason']='stoichiometry_differs';continue
        seqx,seqy=r['partner_sequences'];matrices=[]
        for st in pair:
            def arrays(seq):return [np.asarray([c['ca'][i+1] for i in range(len(seq))]) for c in st['chains'] if c['sequence']==seq]
            matrices.append(np.minimum.reduce([cdist(x,y) for x in arrays(seqx) for y in arrays(seqy)]))
        v,w=matrices;g=int(np.sum((v>=9)&(w<=7)));l=int(np.sum((v<=7)&(w>=9)));row.update(gained=g,lost=l)
        if g+l==0:row['reason']='no_contact_change_at_frozen_margin';continue
        case=make_pair({'name':'distinct_partners_'+digest(seqx+'|'+seqy)[:12],'reference':a},b,*pair)
        row['reason']='eligible_geometry';row['questions']=len(case['questions']);cases.append(case)
    write_jsonl(OUT/'eligible_cases.jsonl',cases);write_jsonl(OUT/'pair_audit.jsonl',rows)
    summary=dict(complete=len(rows)==len(pool),source_entries=len(entries),candidate_pairs=len(pool),input_entries=len(signatures),downloaded_ids=sorted(set(signatures)-set(rawindex)),
        qualified_states=len(states),eligible_geometry_pairs=len(cases),state_reasons=dict(Counter(r.get('reason','pass') for r in audits.values())),pair_reasons=dict(Counter(r['reason'] for r in rows)),model_calls=0)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
