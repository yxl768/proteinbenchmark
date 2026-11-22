"""Find complete native heteromers in the deposited chain index and rerun original geometry."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import re

import gemmi
from conformation_grounding.io import ROOT,dump,load,read_jsonl,sha256,write_jsonl
from evaluation import native_complete_deposits_20261120 as native
from evaluation import strict_plinder_20261121 as plinder
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_plinder_constructs_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))


def run():
    previous=ROOT/'experiments/native_model_organism_assemblies_20261120/protocol.json'
    old_pf=set(load(previous)['previous_native_Pfam'])
    known={};paths={}
    def history(p,rows):
        paths[p.relative_to(ROOT).as_posix()]=sha256(p)
        for r in rows:
            if not isinstance(r,dict):continue
            for a,b in [('A','B'),('apo','holo')]:
                if all(isinstance(r.get(k),str) and len(r[k])==4 for k in (a,b)):
                    known[tuple(sorted([r[a].upper(),r[b].upper()]))]=True
    for p in sorted((ROOT/'experiments').glob('native*/candidate_pairs.json')):
        if p.parent!=EXP:history(p,load(p))
    for name,f in [('native_cdk2_exact_partners_20261117','pair_audit'),('native_heteromer_recombine_20261117','pair_audit'),
                   ('native_distinct_partners_20261117','pair_audit'),('native_pool_extension_20261117','screen'),('native_family_expansion_20261115','screen')]:
        p=ROOT/'review'/name/(f+'.jsonl');history(p,read_jsonl(p))
    taxa=plinder.idx.parent.motion.original.TAXA|{559292,6239,3055,4577,83333,511145,224308}
    freeze(EXP/'protocol.json',dict(source_release='PLINDER-2026-09',source_sha256={n:sha256(plinder.src.get_table(n)) for n in (plinder.METADATA,plinder.CHAINS)},
        previous_exposure=paths,prior_native_families_sha256=sha256(previous),taxa=sorted(taxa),
        selection='Exact pair of distinct protein constructs, natural model organisms, experimental X-ray <=2.5 A. Each partner has at least one fully modeled source-chain copy. Re-evaluate every chain in the official biological assembly with the original native backbone, sequence, occupancy and input limits. Take up to 12 deposits per construct, sorted by resolution then digest, all distinct new PDB pairs, existing native Pfam excluded. Light source-chain quality enrichment is independent of pair geometry.',
        original_geometry_sha256=sha256(ROOT/'evaluation/native_heterocomplexes_20261110.py'),native_state_sha256=sha256(ROOT/'evaluation/native_family_expansion_20261115.py'),source_code_sha256=sha256(__file__)))
    meta={}
    for r in plinder.batches(plinder.METADATA,['entry_pdb_id','entry_source_taxonomy_ids','entry_resolution','entry_determination_method']):
        tax=set(r['entry_source_taxonomy_ids'] or [])
        if tax and tax<=taxa and r['entry_determination_method']=='X-RAY DIFFRACTION' and r['entry_resolution'] and 0<r['entry_resolution']<=2.5:
            meta[r['entry_pdb_id'].upper()]=r['entry_resolution']
    signatures=defaultdict(lambda:defaultdict(set));complete=defaultdict(set);outside=set()
    for c in plinder.batches(plinder.CHAINS,['entry_pdb_id','chain_entity_id','chain_receptor_type','chain_sequence','chain_sequence_noncanonical','chain_uniprot_ids','chain_num_unresolved_residues']):
        p=c['entry_pdb_id'].upper()
        if p not in meta:continue
        seq=c['chain_sequence'];chem=c['chain_sequence_noncanonical'];u=c['chain_uniprot_ids'] or []
        if c['chain_receptor_type']!='protein' or len(u)!=1 or not seq or not chem or len(seq)<20:
            outside.add(p);continue
        entity=c['chain_entity_id'];signatures[p][entity].add((u[0],seq,chem))
        if c['chain_num_unresolved_residues']==0:complete[p].add(entity)
    by_key=defaultdict(list)
    for p,entities in signatures.items():
        if p in outside or len(entities)!=2 or set(entities)!=complete[p] or not all(len(v)==1 for v in entities.values()):continue
        parts=tuple(sorted(next(iter(s)) for s in entities.values()))
        if parts[0][0]==parts[1][0] or parts[0][1]==parts[1][1] or sum(len(x[1]) for x in parts)>2046:continue
        by_key[parts].append(p)
    repeat={k:v for k,v in by_key.items() if len(v)>1}
    ids={p for v in repeat.values() for p in v}
    entries=plinder.census.entry_metadata(RES/'metadata',ids)
    print('PLINDER_HETEROMERS',len(meta),len(repeat),len(ids),flush=True)
    pairs=[];excluded=Counter()
    for parts,members in sorted(repeat.items()):
        valid=[]
        for p in members:
            ents=entries[p]['polymer_entities'] or []
            if len(ents)!=2 or any(e['entity_poly']['rcsb_entity_polymer_type']!='Protein' for e in ents):excluded['deposited_partner_count_or_type']+=1;continue
            annotations=[{v['rcsb_pfam_accession'] for v in e.get('pfams') or []} for e in ents]
            if any(not pf or pf&old_pf for pf in annotations):excluded['previous_native_family_or_unannotated_partner']+=1;continue
            if not all({x['ncbi_taxonomy_id'] for x in e['rcsb_entity_source_organism'] or []} and {x['ncbi_taxonomy_id'] for x in e['rcsb_entity_source_organism'] or []}<=taxa and
                       not re.search(r'toxin|virulence|viral |virus|acetylcholinesterase',e['rcsb_polymer_entity']['pdbx_description'] or '',re.I) for e in ents):continue
            exact=tuple(sorted((e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'][0],plinder.idx.parent.base.bank.sequence(e),''.join(e['entity_poly']['pdbx_seq_one_letter_code'].split()))
                               for e in ents if len(e['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or [])==1))
            if exact!=parts:excluded['source_construct_disagreement']+=1;continue
            valid.append(p)
        ordered=sorted(valid,key=lambda p:(meta[p],native.digest(p)))
        for a,b in combinations(sorted(ordered[:12]),2):
            if (a,b) not in known:pairs.append(dict(A=a,B=b,group='native_'+'_'.join(x[0] for x in parts),sequences=[native.digest(x[1]) for x in parts]))
    freeze(EXP/'candidate_pairs.json',pairs)
    selected=sorted({r[k] for r in pairs for k in ('A','B')});states={};audit=[]
    def fetch(p):
        for dir in (native.base.original.RAW,native.parent.RES/'structures',RES/'structures'):
            path=dir/(p+'.cif')
            if path.is_file():return p,path
        native.fetch('https://files.rcsb.org/download/'+p+'.cif',path);return p,path
    with ThreadPoolExecutor(max_workers=4) as workers:
        for p,path in workers.map(fetch,selected):
            row=dict(pdb=p,path=path.relative_to(ROOT).as_posix(),sha256=sha256(path),passed=False);audit.append(row)
            try:
                st=gemmi.read_structure(str(path));assert st.info['_entry.id'].upper()==p
                assert all(set(e.full_sequence)<=set(native.geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                states[p]=native.complete_state(path);row['passed']=True
            except (ValueError,AssertionError,KeyError,RuntimeError) as err:row['reason']=str(err)
    write_jsonl(OUT/'states.jsonl',audit)
    log=[];passing=defaultdict(list)
    for r in pairs:
        a,b=r['A'],r['B'];row=dict(r,passed=False);log.append(row)
        if a not in states or b not in states:row['reason']='state_gate';continue
        try:
            c=native.make_pair(dict(reference=a,name=r['group']),b,states[a],states[b])
            row.update(passed=True,questions=len(c['questions']));passing[r['group']].append(c)
        except (ValueError,AssertionError,RuntimeError,KeyError) as exc:row['reason']=str(exc)
    write_jsonl(OUT/'pairs.jsonl',log)
    chosen=[min(options,key=lambda c:native.digest(c['pair_id'])) for _,options in sorted(passing.items())]
    write_jsonl(OUT/'pending_family_cases.jsonl',chosen)
    summary=dict(eligible_source_entries=len(meta),repeated_source_constructs=len(repeat),metadata_entries=len(ids),excluded_entries=dict(excluded),
        new_physical_pairs=len(pairs),raw_structures=len(selected),native_complete_structures=len(states),geometry_positive_pairs=sum(map(len,passing.values())),
        candidate_groups=list(sorted(passing)),pair_reasons=dict(Counter(r.get('reason','passed') for r in log)),state_reasons=dict(Counter(r.get('reason','passed') for r in audit)))
    dump(OUT/'summary.json',summary);print('FINAL',summary,flush=True)


if __name__=='__main__':run()
