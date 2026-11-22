"""Screen exact, fully observed green-plant and edible Spirulina assemblies for interface changes."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import re

import gemmi
from conformation_grounding.io import ROOT,dump,fetch,load,sha256,write_jsonl
from evaluation import native_model_partner_pairs_20261121 as prior
from evaluation import strict_green_metabolism_20261121 as green
from evaluation.pocket_family_blind_20261115 import freeze

NAME='native_photosynthetic_assemblies_20261121'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
PIGMENTS=r'phycocyanin|phycoerythrin|phycobiliprotein'
OTHER=r'photosystem|photosynthe|light.harvesting|plastocyanin|ferredoxin|reductase|ribulose|rubisco|carbonic anhydrase|thioredoxin|storage protein|seed storage|glutelin|legumin|globulin|glycinin|vicilin|carotenoid|chlorophyll|phytochrome'


def run():
    pl,native=prior.pl,prior.native
    green_taxa=green.EXP/'source_taxa_and_entries.json'
    ancestors=green.RES/'RCSB_polymer_entities.json'
    known=load(prior.EXP/'protocol.json')
    prev=[prior.EXP/'candidate_pairs.json',prior.previous.EXP/'candidate_pairs.json']
    previous_pairs={tuple(sorted((r['A'],r['B']))) for f in prev for r in load(f)}
    oldpf=set(known['prior_Pfam'])
    yeast=ROOT/'review/native_stable_diffraction_20261120/family_audit.jsonl'
    from conformation_grounding.io import read_jsonl
    oldpf.update(k for r in read_jsonl(yeast) if r.get('accepted') for ch in r['checks'] for k in ch['Pfam'])
    freeze(EXP/'protocol.json',dict(code=sha256(EXP/'implementation_registered.py'),sources={p.relative_to(ROOT).as_posix():sha256(p) for p in [green_taxa,ancestors,yeast,*prev]},
        raw_methods={p:sha256(ROOT/'evaluation'/p) for p in ('native_family_expansion_20261115.py','native_heterocomplexes_20261110.py')},
        archive={n:sha256(pl.src.get_table(n)) for n in (pl.METADATA,pl.CHAINS)},
        prior_native_Pfam=sorted(oldpf),pigment_reference='https://www.rcsb.org/structure/1GH0',
        selection='Plant-derived photosynthetic, electron-transfer and storage proteins from the RCSB Viridiplantae lineage list, plus native light-harvesting phycobiliproteins of Limnospira platensis, taxonomy 118562. Homogeneous source tissues; no toxins or pathogen-associated proteins. Use only X-ray entries at <=2.5 A, both deposited protein sequences completely modeled in the PLINDER chain table and identical canonical/chemical constructs of both partners. Take all unseen combinations of the first eight distinct PDB entries per exact construct, by resolution and fixed hash. Check every backbone atom in every copy in the full biological assembly, the original native 2046-residue limit, equal stoichiometry and canonical chemistry. Retain first SHA-ordered eligible physical pair per interaction group; no model outputs used in selection. Distinct diffraction, family isolation and input audit precede any new native model questions.'))
    green_entities={r['identifier'].upper() for r in load(ancestors)['result_set']}
    green_pdb={e.split('_')[0] for e in green_entities}
    taxa=set(map(int,load(green_taxa)['taxa']))|set(green.crop.CROPS)|{3702,4530}
    meta={};kind={}
    for r in pl.batches(pl.METADATA,['entry_pdb_id','entry_source_taxonomy_ids','entry_resolution','entry_determination_method']):
        p=r['entry_pdb_id'].upper();t=set(r['entry_source_taxonomy_ids'] or []);v=r['entry_resolution']
        if not t or not v or not 0<v<=2.5 or r['entry_determination_method']!='X-RAY DIFFRACTION':continue
        if p in green_pdb and t<=taxa:kind[p]='plant'
        elif t=={118562}:kind[p]='edible_photopigment'
        else:continue
        meta[p]=v
    freeze(EXP/'archive_identity_amendment.json',dict(original=sha256(EXP/'implementation_registered.py'),active=sha256(__file__),
        scope='Before pair registration, treat inconsistent accession or sequence declarations on two copies of the same archived polymer entity as unresolved. Exclude the entire structure and retain a source witness. The coordinates and model request counts were both zero when this was corrected.'))
    entities=defaultdict(dict);rejected=set();ambiguous=[]
    cols=['entry_pdb_id','chain_entity_id','chain_receptor_type','chain_sequence','chain_sequence_noncanonical','chain_uniprot_ids','chain_num_unresolved_residues']
    for r in pl.batches(pl.CHAINS,cols):
        p=r['entry_pdb_id'].upper()
        if p not in meta:continue
        seq=r['chain_sequence'];chem=r['chain_sequence_noncanonical'];uids=r['chain_uniprot_ids'] or [];eid=str(r['chain_entity_id'])
        if (r['chain_receptor_type']!='protein' or not seq or not chem or not 20<=len(seq)<=2026 or len(uids)!=1 or r['chain_num_unresolved_residues']!=0
                or (kind[p]=='plant' and p+'_'+eid not in green_entities)):
            rejected.add(p);continue
        k=(uids[0],seq,chem)
        if eid in entities[p] and entities[p][eid]!=k:
            ambiguous.append(dict(pdb=p,entity=eid,first=[native.digest(v) for v in entities[p][eid]],current=[native.digest(v) for v in k]))
            rejected.add(p);continue
        entities[p][eid]=k
    write_jsonl(OUT/'ambiguous_archive_entities.jsonl',ambiguous)
    paired=defaultdict(list)
    for p,chains in entities.items():
        if p in rejected or len(chains)!=2:continue
        keys=tuple(sorted(chains.values()))
        if len({k[0] for k in keys})==2 and len({k[1] for k in keys})==2 and sum(len(k[1]) for k in keys)<=2046:paired[keys].append(p)
    repeat={k:v for k,v in paired.items() if len(v)>1}
    requested={p for g in repeat.values() for p in g}
    official=pl.census.entry_metadata(RES/'metadata',requested);assert set(official)==requested
    rows=[];scope=Counter()
    for keys,deposits in sorted(repeat.items()):
        keep=[]
        for p in deposits:
            proteins=official[p]['polymer_entities'] or []
            if len(proteins)!=2 or any(t['entity_poly']['rcsb_entity_polymer_type']!='Protein' for t in proteins):scope['polymer_types']+=1;continue
            names=[t['rcsb_polymer_entity']['pdbx_description'] or '' for t in proteins]
            include=PIGMENTS if kind[p]=='edible_photopigment' else PIGMENTS+'|'+OTHER
            if any(not re.search(include,n,re.I) or re.search(green.EXCLUDE,n,re.I) for n in names):scope['source_description']+=1;continue
            pf=[{v['rcsb_pfam_accession'] for v in t['pfams'] or []} for t in proteins]
            if any(not v or v&oldpf for v in pf):scope['previous_or_unassigned_Pfam']+=1;continue
            def identity(t):
                u=t['rcsb_polymer_entity_container_identifiers']['uniprot_ids'] or []
                return (u[0] if len(u)==1 else '',pl.idx.parent.base.bank.sequence(t),''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split()))
            if tuple(sorted(map(identity,proteins)))!=keys:scope['chemical_construct_mismatch']+=1;continue
            keep.append(p)
        for a,b in combinations(sorted(sorted(keep,key=lambda p:(meta[p],native.digest(p)))[:8]),2):
            if (a,b) in previous_pairs:continue
            rows.append(dict(A=a,B=b,system='native_'+'_'.join(k[0] for k in keys),sequence_sha=[native.digest(k[1]) for k in keys]))
    freeze(EXP/'candidate_pairs.json',rows)
    needed=sorted({r[k] for r in rows for k in ('A','B')});states={};files={}
    selection=dict(source_structures=len(meta),repeated_complete_archive_constructs=len(repeat),entry_metadata=len(requested),
        retained_pairs=len(rows),retained_structures=len(needed),scope_exclusions=dict(scope))
    dump(OUT/'selection.json',selection);print('PHOTOSYNTHETIC_NATIVE_SELECTION',selection,flush=True)
    with ThreadPoolExecutor(max_workers=3) as workers:
        for p,path in zip(needed,workers.map(lambda p:fetch('https://files.rcsb.org/download/'+p+'.cif',RES/'structures'/(p+'.cif')),needed)):
            st=gemmi.read_structure(str(path));assert st.info['_entry.id'].upper()==p
            rec=dict(pdb=p,sha256=sha256(path),path=path.relative_to(ROOT).as_posix(),passed=False);files[p]=rec
            try:
                assert all(set(e.full_sequence)<=set(native.geo.SIDE) for e in st.entities if e.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                states[p]=native.complete_state(path);rec['passed']=True
            except (ValueError,AssertionError,KeyError,RuntimeError) as exc:rec['reason']=str(exc)
    write_jsonl(OUT/'states.jsonl',list(files.values()))
    audits=[];qualified=defaultdict(list)
    for r in rows:
        a,b=r['A'],r['B'];audit=dict(r,changed=False);audits.append(audit)
        if a not in states or b not in states:audit['reason']='native_input_ineligible';continue
        try:case=native.make_pair(dict(reference=a,name=r['system']),b,states[a],states[b])
        except (AssertionError,ValueError,KeyError,RuntimeError) as exc:audit['reason']=str(exc);continue
        qualified[r['system']].append(case);audit['changed']=True
    chosen=[min(v,key=lambda s:native.digest(s['pair_id'])) for v in qualified.values()]
    write_jsonl(OUT/'pair_audit.jsonl',audits);write_jsonl(OUT/'pending_family_cases.jsonl',chosen)
    result=dict(selection=selection,native_valid_states=len(states),changed_pairs=sum(r['changed'] for r in audits),pending_families=len(chosen),
        state_decisions=dict(Counter(r.get('reason','passed') for r in files.values())),pair_decisions=dict(Counter(r.get('reason','changed') for r in audits)),
        model_responses=0,source_sha256=sha256(EXP/'protocol.json'))
    dump(OUT/'summary.json',result);print('PHOTOSYNTHETIC_NATIVE',result,flush=True)


if __name__=='__main__':run()
