"""Test complete heteromers from new species and near-complete archive annotations."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import re

import gemmi
from conformation_grounding.io import ROOT, dump, load, read_jsonl, sha256, write_jsonl
from evaluation import native_plinder_constructs_20261121 as previous
from evaluation import strict_catalog_families_20261121 as catalog
from evaluation.strict_crop_constructs_20261121 import CROPS
from evaluation.strict_lab_metabolism_20261120 import EXCLUDE
from evaluation.pocket_family_blind_20261115 import freeze


NAME='native_model_partner_pairs_20261121'
EXP,OUT,RES=(ROOT/folder/NAME for folder in ('experiments','review','resources'))
pl,native=previous.plinder,previous.native


def run():
    oldplan=load(previous.EXP/'protocol.json')
    taxa=set(oldplan['taxa'])|set(load(catalog.EXP/'source_taxa.json'))|set(CROPS)
    oldpairs=set()
    files={**oldplan['previous_exposure'],(previous.EXP/'candidate_pairs.json').relative_to(ROOT).as_posix():sha256(previous.EXP/'candidate_pairs.json')}
    for p,digest in files.items():
        assert sha256(ROOT/p)==digest
        records=read_jsonl(ROOT/p) if p.endswith('jsonl') else load(ROOT/p)
        for r in records:
            if not isinstance(r,dict):continue
            for keys in (('A','B'),('apo','holo')):
                if all(isinstance(r.get(k),str) and len(r[k])==4 for k in keys):oldpairs.add(tuple(sorted(r[k].upper() for k in keys)))
    oldpf=set(load(ROOT/'experiments/native_model_organism_assemblies_20261120/protocol.json')['previous_native_Pfam'])
    freeze(EXP/'protocol.json',dict(code_sha256=sha256(__file__),prior_protocol_sha256=sha256(previous.EXP/'protocol.json'),
        input_tables={n:sha256(pl.src.get_table(n)) for n in (pl.METADATA,pl.CHAINS)},known_pairs_sha256=files,taxa=sorted(taxa),
        native_geometry_sha256=sha256(ROOT/'evaluation/native_heterocomplexes_20261110.py'),
        complete_assembly_sha256=sha256(ROOT/'evaluation/native_family_expansion_20261115.py'),prior_Pfam=sorted(oldpf),
        selection='Exact chemical and canonical constructs for both distinct annotated, model-organism protein partners at <=2.5 A. Admit source annotations with at most five percent unobserved residues per partner to raw-file audit. Require a fully and unambiguously modeled backbone in every chain of the complete biological assembly, at most 2046 residues, unchanged 7/9 Angstrom cutoff, identical partners and stoichiometry in both deposits. Up to four deposits per distinct construct, ranked by number of source-unmodeled residues, then resolution and hash, all unstudied pair combinations. Older families and previously nominated pairs excluded. New positives undergo independent domain, geometry and diffraction review before model evaluation.'))
    meta={}
    for r in pl.batches(pl.METADATA,['entry_pdb_id','entry_source_taxonomy_ids','entry_resolution','entry_determination_method']):
        t=set(r['entry_source_taxonomy_ids'] or []);v=r['entry_resolution']
        if t and t<=taxa and v and 0<v<=2.5 and r['entry_determination_method']=='X-RAY DIFFRACTION':meta[r['entry_pdb_id'].upper()]=v
    entries=defaultdict(lambda:defaultdict(dict));excluded=set()
    cols=['entry_pdb_id','chain_entity_id','chain_receptor_type','chain_sequence','chain_sequence_noncanonical','chain_uniprot_ids','chain_num_unresolved_residues']
    for r in pl.batches(pl.CHAINS,cols):
        p=r['entry_pdb_id'].upper()
        if p not in meta:continue
        seq=r['chain_sequence'];chem=r['chain_sequence_noncanonical'];uids=r['chain_uniprot_ids'] or [];n=r['chain_num_unresolved_residues']
        if r['chain_receptor_type']!='protein' or not seq or not chem or not 20<=len(seq)<=2026 or len(uids)!=1:
            excluded.add(p);continue
        during=entries[p][r['chain_entity_id']];key=(uids[0],seq,chem)
        during[key]=min(during.get(key,len(seq)),len(seq) if n is None or n<0 else n)
    groups=defaultdict(dict)
    for p,entities in entries.items():
        if p in excluded or len(entities)!=2 or any(len(v)!=1 for v in entities.values()):continue
        items=sorted(next(iter(v.items())) for v in entities.values());(a,na),(b,nb)=items
        if a[0]==b[0] or a[1]==b[1] or len(a[1])+len(b[1])>2046 or na*20>len(a[1]) or nb*20>len(b[1]):continue
        groups[a,b][p]=na+nb
    repeat={k:v for k,v in groups.items() if len(v)>1}
    ids={p for m in repeat.values() for p in m};rawmeta=pl.census.entry_metadata(RES/'metadata',ids);pairs=[];exc=Counter()
    for key,m in sorted(repeat.items()):
        candidates=[]
        for p,n in m.items():
            proteins=rawmeta[p]['polymer_entities'] or []
            if len(proteins)!=2 or any(e['entity_poly']['rcsb_entity_polymer_type']!='Protein' for e in proteins):
                exc['polymer_types']+=1;continue
            pf=[{a['rcsb_pfam_accession'] for a in e.get('pfams') or []} for e in proteins]
            if any(not v or v&oldpf for v in pf):exc['known_or_unannotated_partner']+=1;continue
            if any(re.search(EXCLUDE+'|acetylcholinesterase',e['rcsb_polymer_entity']['pdbx_description'] or '',re.I) for e in proteins):
                exc['outside_source_scope']+=1;continue
            t=[{o['ncbi_taxonomy_id'] for o in e['rcsb_entity_source_organism'] or []} for e in proteins]
            if any(not s or not s<=taxa for s in t):exc['outside_source_scope']+=1;continue
            actual=tuple(sorted((e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'][0],pl.idx.parent.base.bank.sequence(e),
                ''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split())) for e in proteins if len(e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])==1))
            if actual!=key:exc['construct_mismatch']+=1;continue
            candidates.append((n,meta[p],native.digest(p),p))
        accepted=[r[3] for r in sorted(candidates)[:4]]
        for a,b in combinations(sorted(accepted),2):
            if (a,b) not in oldpairs:pairs.append(dict(A=a,B=b,group='native_'+'_'.join(x[0] for x in key),sequence_sha=[native.digest(x[1]) for x in key]))
    freeze(EXP/'candidate_pairs.json',pairs)
    pdbs=sorted({r[k] for r in pairs for k in ('A','B')});states={};records=[]
    dump(OUT/'selection.json',dict(source_entries=len(meta),repeated_constructs=len(repeat),metadata_entries=len(ids),
        registered_pairs=len(pairs),registered_structures=len(pdbs),metadata_exclusions=dict(exc)))
    print('NATIVE_REGISTERED',load(OUT/'selection.json'),flush=True)
    def fetch(pdb):
        for folder in (native.base.original.RAW,native.parent.RES/'structures',previous.RES/'structures',RES/'structures'):
            path=folder/(pdb+'.cif')
            if path.is_file():return pdb,path
        native.fetch('https://files.rcsb.org/download/'+pdb+'.cif',path)
        return pdb,path
    with ThreadPoolExecutor(max_workers=4) as pool:
        for p,path in pool.map(fetch,pdbs):
            r=dict(pdb=p,filename=path.relative_to(ROOT).as_posix(),sha256=sha256(path),passed=False);records.append(r)
            try:
                st=gemmi.read_structure(str(path));assert st.info['_entry.id'].upper()==p
                assert all(set(e.full_sequence)<=set(native.geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                states[p]=native.complete_state(path);r['passed']=True
            except (ValueError,AssertionError,KeyError,RuntimeError) as exc:r['reason']=str(exc)
    write_jsonl(OUT/'states.jsonl',records);checked=[];passing=defaultdict(list)
    for r in pairs:
        a,b=r['A'],r['B'];e=dict(r,passed=False);checked.append(e)
        if a not in states or b not in states:e['reason']='state_gate';continue
        try:
            c=native.make_pair(dict(reference=a,name=r['group']),b,states[a],states[b]);passing[r['group']].append(c);e['passed']=True
        except (ValueError,AssertionError,KeyError,RuntimeError) as exc:e['reason']=str(exc)
    write_jsonl(OUT/'pairs.jsonl',checked)
    chosen=[min(all_cases,key=lambda c:native.digest(c['pair_id'])) for _,all_cases in sorted(passing.items())]
    write_jsonl(OUT/'pending_family_cases.jsonl',chosen)
    result=dict(registered_pairs=len(pairs),raw_structures=len(pdbs),complete_native_structures=len(states),
        changed_geometry_pairs=sum(map(len,passing.values())),pending_family_groups=sorted(passing),
        state_reasons=dict(Counter(r.get('reason','passed') for r in records)),pair_reasons=dict(Counter(r.get('reason','passed') for r in checked)))
    dump(OUT/'summary.json',result);print('NATIVE_RESULTS',result,flush=True)


if __name__=='__main__':run()
