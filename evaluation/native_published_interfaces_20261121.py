"""Re-evaluate Hamp and Rost's experimentally nominated alternative heteromer interfaces."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from io import BytesIO
import re
import sys
from zipfile import ZipFile

import gemmi
from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT,dump,fetch,load,read_jsonl,sha256,write_jsonl
from evaluation import native_assembly_partners_20261121 as base
from evaluation import strict_ahoj_enzyme_species_20261121 as enzymes
from evaluation.pocket_family_blind_20261115 import freeze

SOURCE='https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3410849/supplementaryFiles?includeInlineImage=no'
ARTICLE='https://doi.org/10.1371/journal.pcbi.1002623'
ORIGINAL='native_published_interfaces_20261121'
TAXA=set(base.BASE_TAXA)|{9823,9796,7227,6239,3702,4577,118562}
EXTRA_NAMES=('Acetivibrio thermocellus','Clostridium thermocellum','Azotobacter vinelandii','Paracoccus denitrificans',
             'Methylobacterium extorquens','Methylorubrum extorquens','Spinacia oleracea','Gallus gallus')
ALLOWED=(base.NAMES+r'|ferredoxin|rubredoxin|electron.transfer|cytochrome|dockerin|cohesin|cellulosom|nitrogenase|methylamine|'
         r'transducin|ubiquitin|ubiquityl|NEDD8|trafficking|actin|tubulin|kinesin|dynein|spectrin|profilin|cofilin|'
         r'cyclic.amp|cAMP|calcium|GTPase|GTP.binding|GDP.dissociation|phospho|14.3.3|gelsolin|tropomyosin|'
         r'glutathione|ribonuclease inhibitor|transferase|aldolase|carboxylase|transketolase|transaldolase|'
         r'phycocyanin|allophycocyanin|methyltransferase|elongation factor|translation initiation factor|ubiquinone|'
         r'syntaxin|SNAP.25|synapto|Ras.related|Ras GTPase|Ras.associat|ferritin|chaperon|cyclophilin|chaperone|'
         r'heat.shock|ribosomal protein|importin|exportin|coenzyme|nucleoside|nucleotide|polar flagellin|'
         r'glucagon|insulin|somatotropin|growth hormone|peptidyl.prolyl|troponin|coenzyme|light chain')


def run(divergence):
    assert divergence in ('SameSeq','SameProt')
    name=ORIGINAL if divergence=='SameSeq' else 'native_published_sameprot_20261121'
    exp,out,res=(ROOT/d/name for d in ('experiments','review','resources'))
    archive=fetch(SOURCE,ROOT/'resources'/ORIGINAL/'pmc_supplements.zip','21b31e4c852c371af1c4b6a19298b2ee1d1ea6d726ea6d415b30ad7e921b98ac')
    scope=enzymes.EXP/'source_taxa.json'
    taxa=TAXA|set(map(int,load(scope)['taxa']))|set(map(int,load(base.photo.green.EXP/'source_taxa_and_entries.json')['taxa']))
    parent=load(base.EXP/'protocol.json')
    sources=dict(parent['previously_screened'])
    sources[(base.EXP/'candidate_pairs.json').relative_to(ROOT).as_posix()]=sha256(base.EXP/'candidate_pairs.json')
    if divergence=='SameProt':
        first=ROOT/'experiments'/ORIGINAL/'candidate_pairs.json'
        sources[first.relative_to(ROOT).as_posix()]=sha256(first)
    previous=set()
    for file,h in sources.items():
        path=ROOT/file;assert sha256(path)==h
        for r in (load(path) if path.suffix=='.json' else read_jsonl(path)):
            if isinstance(r,list):
                assert len(r)==2 and all(isinstance(p,str) and len(p)==4 for p in r);previous.add(tuple(sorted(s.upper() for s in r)));continue
            for i,j in (('A','B'),('apo','holo'),('reference','other')):
                if all(isinstance(r.get(k),str) and len(r[k])==4 for k in (i,j)):previous.add(tuple(sorted((r[i].upper(),r[j].upper()))))
    freeze(exp/'protocol.json',dict(source=ARTICLE,archive_sha256=sha256(archive),divergence=divergence,code_sha256=sha256(__file__),
        scope_sha256=sha256(scope),approved_taxa=sorted(taxa),additional_source_names=list(EXTRA_NAMES),
        required_function=ALLOWED,exclude=base.photo.green.EXCLUDE,previous_pairs=sources,previous_Pfam=parent['old_families'],
        criteria='Use every author-nominated comparison in this divergence stratum with distinct PDB and biological assembly 1 in both states. Include only ordinary regulatory, metabolic and cellular proteins of the approved species. Independently check exactly two protein entities with distinct UniProt accessions, original partner author chains, matching complete deposited canonical and chemical sequences, <=2.5 A X-ray data, <=2046 total residues across assembly, unique occupancy-one N/CA/C/O, family isolation, and original copy-invariant 7/9 A interface changes. Check distinct deposited diffraction and both partner domains before admitting an independent system. Keep every raw pair and every exclusion; no choice uses model performance.'))
    with ZipFile(archive) as z:
        inner=z.read('pcbi.1002623.s001.zip')
    assert hashlib.sha256(inner).hexdigest()=='b05af45da3d37632508f7fcbd884ab012913599212e2e0acff5f1683160bc6bc'
    with ZipFile(BytesIO(inner)) as z:
        data=z.read('hamp_rost_PCOMPBIOL-D-11-01618R2_som2.txt')
    assert hashlib.sha256(data).hexdigest()=='1743d577fd9339612b24d7b8ee50d2c9b24f637546b2fa2fb4187a3ec24176a7'
    authors=defaultdict(list);counts=Counter()
    for ln in data.decode('ascii').splitlines():
        if not ln or ln.startswith('#'):continue
        c=ln.split('\t');assert len(c)==14
        counts[c[13]]+=1
        if c[13]!=divergence or c[1]!='1' or c[5]!='1' or c[0]==c[4]:continue
        a,b=c[0],c[4];left=[x[3:] for x in c[2:4]];right=[x[3:] for x in c[6:8]]
        if b<a:a,b,left,right=b,a,right,left
        if (a,b) not in previous:authors[a,b].append(dict(A=left,B=right,face=float(c[11]),Lrms=float(c[12])))
    ids={p for pair in authors for p in pair};assert sum(counts.values())==207869
    print('PUBLISHED_INTERFACE_GATE',dict(counts),len(authors),len(ids),flush=True)
    # Fetch only metadata until source organisms and partner roles have been checked.
    entries=base.census.entry_metadata(ROOT/'resources'/ORIGINAL/'metadata',ids)
    er={};parts={};chains={};reasons={}
    for p in ids:
        entry=entries.get(p)
        if not entry:reasons[p]='obsolete_or_unavailable';continue
        ent=entry['polymer_entities'] or [];ds=entry['rcsb_entry_info']['resolution_combined'] or []
        if not ds or min(ds)>2.5 or not any(x['method']=='X-RAY DIFFRACTION' for x in entry['exptl']):
            reasons[p]='method_or_resolution';continue
        if len(ent)!=2 or any(x['entity_poly']['rcsb_entity_polymer_type']!='Protein' for x in ent):
            reasons[p]='additional_or_missing_polymer';continue
        keys=[];chain={}
        for t in ent:
            org=t['rcsb_entity_source_organism'] or [];desc=t['rcsb_polymer_entity']['pdbx_description'] or ''
            if not org or any(x['ncbi_taxonomy_id'] not in taxa and not any(re.match(re.escape(s)+r'\b',x['ncbi_scientific_name'] or '',re.I) for s in EXTRA_NAMES) for x in org):
                reasons[p]='source_taxon';break
            if not re.search(ALLOWED,desc,re.I) or re.search(base.photo.green.EXCLUDE,desc,re.I):
                reasons[p]='source_function';break
            ac=t['rcsb_polymer_entity_container_identifiers'];u=ac['uniprot_ids'] or []
            pf={k['rcsb_pfam_accession'] for k in t['pfams'] or []}
            if not pf or pf&set(parent['old_families']) or len(u)!=1:
                reasons[p]='previous_or_unresolved_partner';break
            seq=base.census.idx.parent.base.bank.sequence(t)
            if not 20<=len(seq)<=2026:reasons[p]='partner_length';break
            k=(u[0],seq,''.join(t['entity_poly']['pdbx_seq_one_letter_code'].split()))
            keys.append(k);chain.update({c:u[0] for c in ac['auth_asym_ids']})
        if len(keys)!=2:continue
        if keys[0][0]==keys[1][0] or keys[0][1]==keys[1][1] or sum(len(k[1]) for k in keys)>2046:
            reasons[p]='identical_partner_or_length';continue
        parts[p]=tuple(sorted(keys));chains[p]=chain;er[p]=min(ds)
    write_jsonl(out/'entry_audit.jsonl',[dict(pdb=p,reason=reasons.get(p,'eligible'),resolution=er.get(p)) for p in sorted(ids)])
    rows=[];audit=[]
    for (a,b),records in sorted(authors.items()):
        log=dict(A=a,B=b,published_comparisons=len(records));audit.append(log)
        if a not in parts or b not in parts:log['reason']='source_or_entry';continue
        if parts[a]!=parts[b]:log['reason']='unequal_full_experimental_construct';continue
        uid={k[0] for k in parts[a]}
        matched=[r for r in records if {chains[a].get(c) for c in r['A']}=={chains[b].get(c) for c in r['B']}==uid]
        if not matched:log['reason']='author_chain_identity';continue
        log['reason']='registered';rows.append(dict(A=a,B=b,system='native_'+'_'.join(sorted(uid)),sequence_sha256=[base.native.digest(k[1]) for k in parts[a]],
            source_comparisons=len(matched),min_author_face_similarity=min(r['face'] for r in matched)))
    write_jsonl(out/'source_pairs.jsonl',audit);freeze(exp/'candidate_pairs.json',rows)
    needed=sorted({r[k] for r in rows for k in ('A','B')});states={};state_audit=[]
    print('PUBLISHED_INTERFACE_RAW',len(rows),len(needed),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for pdb,path in zip(needed,pool.map(lambda p:fetch('https://files.rcsb.org/download/'+p+'.cif',ROOT/'resources'/ORIGINAL/'structures'/(p+'.cif')),needed)):
            st=gemmi.read_structure(str(path));assert st.info['_entry.id'].upper()==pdb
            row=dict(pdb=pdb,file=path.relative_to(ROOT).as_posix(),sha256=sha256(path),passed=False);state_audit.append(row)
            try:
                assert all(set(t.full_sequence)<=set(geo.SIDE) for t in st.entities if t.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                val=base.native.complete_state(path)
                assert len({c['sequence'] for c in val['chains']})==2,'assembly_missing_partner'
                states[pdb]=val;row['passed']=True
            except (ValueError,AssertionError,KeyError,RuntimeError) as exc:row['reason']=str(exc)
    write_jsonl(out/'states.jsonl',state_audit)
    cases=[];pair_log=[];geo.read_cif=lru_cache(maxsize=4)(geo.read_cif)
    for r in rows:
        a,b=r['A'],r['B'];log=dict(r,changed=False);pair_log.append(log)
        if a not in states or b not in states:log['reason']='native_state_ineligible';continue
        try:case=base.native.make_pair(dict(reference=a,name=r['system']),b,states[a],states[b])
        except (ValueError,AssertionError,RuntimeError,KeyError) as exc:log['reason']=str(exc);continue
        log['changed']=True;cases.append(case)
    write_jsonl(out/'pending_family_cases.jsonl',cases);write_jsonl(out/'pair_audit.jsonl',pair_log)
    summary=dict(all_author_rows=sum(counts.values()),stratum_rows=counts[divergence],previously_unexamined_assembly1_pairs=len(authors),
        annotated_entries=len(entries),missing_or_obsolete=sorted(ids-set(entries)),known_entry_decisions=dict(Counter(reasons.values())),
        registered_pairs=len(rows),raw_structures=len(needed),complete_states=len(states),changed_pairs=len(cases),candidate_families=len({c['group'] for c in cases}),
        state_decisions=dict(Counter(r.get('reason','passed') for r in state_audit)),pair_decisions=dict(Counter(r.get('reason','changed') for r in pair_log)),model_outputs=0)
    dump(out/'summary.json',summary);print('PUBLISHED_INTERFACE_RESULT',summary,flush=True)


if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'SameSeq')
