"""Find food and mammalian digestive complexes with complete two-state native backbones."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import combinations
import re
from unittest.mock import patch

import gemmi
from conformation_grounding import release_task_recompute as geometry
from conformation_grounding.io import ROOT, dump, fetch, load, read_jsonl, sha256, write_jsonl
from evaluation import native_assembly_partners_20261121 as base
from evaluation.native_cellular_partners_20261122 import key
from evaluation.pocket_family_blind_20261115 import freeze


NAME='native_digestive_partners_20261122'
EXP,OUT,RES=(ROOT/d/NAME for d in ('experiments','review','resources'))
TAXA={9606,9913,9823,10090,10116,9986,9031,9103,8839,9796,3847,3885,4113,4513,4565,4528,4577,3702,3864,4097,4081}
TERMS=('colipase','carboxypeptidase','ovomucoid','lactalbumin','amylase inhibitor','trypsin inhibitor','chymotrypsin inhibitor','Bowman Birk')
PROTEINS=re.compile(r'lipase|carboxypeptidase|ovomucoid|lactalbumin|galactosyltransferase|amylase|trypsin|chymotrypsin|bowman.birk|subtilisin|pancreatic.{0,18}inhibitor|serine.{0,12}protease inhibitor',re.I)


def run():
    with patch.object(base,'NAME',NAME):
        prior,previous=base.evaluated_pairs()
    historical=load(base.EXP/'protocol.json')['old_families']
    idh_source=ROOT/'review/native_rearranged_evidence_20261121/pair_evidence.jsonl'
    idh,=[r for r in read_jsonl(idh_source) if r['family_clear'] and r['diffraction']['decision']=='distinct']
    old=set(historical)|{sf for s in idh['checks'].values() for c in s.values() for sf in c['Pfam']}
    freeze(EXP/'protocol.json',dict(implementation=sha256(__file__),taxa=sorted(TAXA),terms=list(TERMS),annotation=PROTEINS.pattern,
        old_Pfam=sorted(old),additional_exposure=sha256(idh_source),prior={p.relative_to(ROOT).as_posix():sha256(p) for p in prior},
        selection='Query the named food and mammalian digestive and carbohydrate-processing partners in the specified source taxa; verify both natural partner identities before processing coordinates. Use both distinct canonical deposited protein sequences and chemical constructs, X-ray resolution <=2.5 A, biological assembly 1 and all native N/CA/C/O atoms with unique full occupancy, using the prior full assembly model contract. Include every new exact-construct pair in the source census without truncating at a fixed number of pairs. A 7/9 A cross-chain gain or loss must agree between independent distance implementations; a positive requires an additional diffraction and both-partner family audit.'))
    with patch.multiple(base,EXP=EXP,RES=RES):
        entities=base.search('digestive_food',sorted(TAXA),TERMS)
    ids={s.split('_')[0] for s in entities}
    entries=base.census.entry_metadata(RES/'metadata',ids)
    assert set(entries)==ids
    groups=defaultdict(list); audits=[]
    for pdb,e in sorted(entries.items()):
        r=dict(pdb=pdb);audits.append(r)
        ts=e['polymer_entities'] or []
        if len(ts)!=2 or any(t['entity_poly']['rcsb_entity_polymer_type']!='Protein' for t in ts):r['reason']='partner_type';continue
        if any(not (o:={v['ncbi_taxonomy_id'] for v in t['rcsb_entity_source_organism'] or []}) or not o<=TAXA for t in ts):r['reason']='partner_source';continue
        names=[t['rcsb_polymer_entity']['pdbx_description'] or '' for t in ts]
        if not all(PROTEINS.search(s) for s in names) or any(re.search(base.photo.green.EXCLUDE,s,re.I) for s in names):r['reason']='partner_function';continue
        pf=[{v['rcsb_pfam_accession'] for v in t['pfams'] or []} for t in ts]
        if not all(pf) or any(v&old for v in pf):r['reason']='historical_or_missing_Pfam';continue
        k=tuple(sorted(map(key,ts)))
        if not all(len(v[0])==1 and len(v[1])>=20 for v in k) or sum(len(v[1]) for v in k)>2046 or k[0][0]==k[1][0] or k[0][1]==k[1][1]:r['reason']='partner_accession_or_length';continue
        res=e['rcsb_entry_info']['resolution_combined'] or []
        assert res and min(res)<=2.5 and any(v['method']=='X-RAY DIFFRACTION' for v in e['exptl'])
        r.update(reason='eligible_metadata',partners=[v[0][0] for v in k],Pfam=[sorted(f) for f in pf]);groups[k].append(pdb)
    write_jsonl(OUT/'entry_audit.jsonl',audits)
    pairs=[dict(A=a,B=b,system='native_'+'_'.join(v[0][0] for v in k)) for k,m in sorted(groups.items()) for a,b in combinations(sorted(m),2) if (a,b) not in previous]
    freeze(EXP/'candidate_pairs.json',pairs)
    needed=sorted({p for r in pairs for p in (r['A'],r['B'])});states={};state_rows=[]
    print('DIGESTIVE_CANDIDATES',len(ids),len(pairs),len(needed),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        files=pool.map(lambda p:fetch('https://files.rcsb.org/download/'+p+'.cif',RES/'structures'/(p+'.cif')),needed)
        for pdb,path in zip(needed,files):
            r=dict(pdb=pdb,path=path.relative_to(ROOT).as_posix(),sha256=sha256(path),passed=False);state_rows.append(r)
            try:
                st=gemmi.read_structure(str(path));assert st.info['_entry.id'].upper()==pdb
                assert all(set(t.full_sequence)<=set(geometry.SIDE) for t in st.entities if t.entity_type==gemmi.EntityType.Polymer),'noncanonical_polymer'
                obj=base.native.complete_state(path)
                assert len({c['sequence'] for c in obj['chains']})==2,'missing_assembly_partner'
                states[pdb]=obj;r['passed']=True
            except (KeyError,ValueError,RuntimeError,AssertionError) as error:r['reason']=str(error)
    write_jsonl(OUT/'states.jsonl',state_rows)
    rows=[];cases=[]
    with patch.object(geometry,'read_cif',lru_cache(maxsize=4)(geometry.read_cif)):
        for r in pairs:
            a,b=r['A'],r['B'];v=dict(r,changed=False);rows.append(v)
            if a not in states or b not in states:v['reason']='ineligible_full_native_state';continue
            try:
                candidate=base.native.make_pair(dict(name=r['system'],reference=a),b,states[a],states[b]);cases.append(candidate)
                v.update(changed=True,questions=len(candidate['questions']))
            except (KeyError,ValueError,RuntimeError,AssertionError) as error:v['reason']=str(error)
    write_jsonl(OUT/'pair_audit.jsonl',rows);write_jsonl(OUT/'pending_family_cases.jsonl',cases)
    report=dict(entries=len(ids),partners_in_scope=sum(r['reason']=='eligible_metadata' for r in audits),
        new_pairs=len(pairs),systems=len({r['system'] for r in pairs}),raw_structures=len(needed),complete_states=len(states),
        two_full_states=sum(r['A'] in states and r['B'] in states for r in pairs),new_rearrangements=len(cases),
        entry_reasons=dict(Counter(r['reason'] for r in audits)),state_reasons=dict(Counter(r.get('reason','passed') for r in state_rows)),
        pair_reasons=dict(Counter(r.get('reason','changed') for r in rows)),rows_sha256=sha256(OUT/'pair_audit.jsonl'))
    dump(OUT/'summary.json',report);print('DIGESTIVE_COMPLETE',report,flush=True)


if __name__=='__main__':run()
