"""Recombine deposited structures by whole heteromer composition, not annotated apo/holo pairs."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations
import json,re
import gemmi
import numpy as np
from scipy.spatial.distance import cdist
from conformation_grounding.io import ROOT,load,dump,read_jsonl,write_jsonl,sha256
from conformation_grounding import release_task_recompute as geo
from evaluation.native_family_expansion_20261115 import complete_state,digest
from evaluation.pocket_family_blind_20261115 import freeze
from evaluation import md_reaudit_pockets_20261114 as src
from evaluation.native_heterocomplexes_20261110 import make_pair

EXP=ROOT/'experiments/native_heteromer_recombine_20261117'
OUT=ROOT/'review/native_heteromer_recombine_20261117'

def main():
    entries={};files={}
    for p in sorted((src.RES/'metadata').glob('*.json')):
        if p.name.endswith('.source.json'):continue
        entries.update({e['rcsb_id']:e for e in load(p)['data']['entries'] if e});files[p.relative_to(ROOT).as_posix()]=sha256(p)
    paths={}
    for root in (ROOT/'resources',ROOT/'structures'):
        for p in sorted(root.rglob('*.cif')):
            name=p.stem.upper()
            if name in entries and re.fullmatch('[0-9][A-Z0-9]{3}',name):paths.setdefault(name,p)
    old=set()
    for rel in ['review/native_family_expansion_20261115/screen.jsonl','review/native_pool_extension_20261117/screen.jsonl']:
        for r in read_jsonl(ROOT/rel):old.add(tuple(sorted((r['apo'],r['holo']))))
    for r in read_jsonl(ROOT/'review/remaining_tasks_20261110/heteromers/candidates.jsonl'):old.add(tuple(sorted((r['reference'],r['other']))))
    prior=[ROOT/'review/native_family_expansion_20261115/selected_cases_pending_family_audit.jsonl',ROOT/'review/remaining_tasks_20261110/heteromers/selected_cases.jsonl',ROOT/'review/native_pool_extension_20261117/eligible_cases.jsonl']
    oldseq={c['sequence'] for p in prior for r in read_jsonl(p) for st in r['states'].values() for c in st['chains']}
    meta=[]
    for pdb,p in sorted(paths.items()):
        ents=entries[pdb]['polymer_entities'] or []
        if not ents or any(e['entity_poly']['rcsb_entity_polymer_type']!='Protein' for e in ents):continue
        ss=[''.join(e['entity_poly']['pdbx_seq_one_letter_code_can'].split()) for e in ents]
        taxes=[{t['ncbi_taxonomy_id'] for t in e.get('rcsb_entity_source_organism') or []} for e in ents]
        if len(set(ss))!=2 or min(map(len,ss))<20 or not all(tx and tx<=src.TAXA for tx in taxes):continue
        meta.append(dict(pdb=pdb,path=p.relative_to(ROOT).as_posix(),sha256=sha256(p),sequences=sorted(set(ss)),prior_native_exact_partner=bool(set(ss)&oldseq)))
    groups=defaultdict(list)
    for r in meta:groups[tuple(r['sequences'])].append(r['pdb'])
    pairs=sorted({tuple(sorted(c)) for vals in groups.values() for c in combinations(vals,2)}-old)
    freeze(EXP/'protocol.json',dict(selection='All unused unordered pairs sharing exactly two distinct complete experimental protein entity sequences in the frozen RCSB metadata and local raw mmCIF intersection. Every entity must have known source in the existing TAXA allowlist and >=20 residues. Exclude pairs already screened and exact native-panel partner sequence overlaps before geometry. No ligand annotations required for an interface question. Scope restricted to this archive, not all PDB.',
        geometry='Biological assembly 1, <=12 chains, <=2046 residues, all unique occupancy-one N/CA/C/O, no omitted polymer/partner. Same two sequences and copy counts in both states. Inter-type minimum CA contact <8 A with 1 A margin. No imputation. All surviving pairs assessed, no output selection.',
        family_gate='An eligible geometric example must separately pass CATH/Pfam and homology verification before receiving an independent native-family QA claim.',
        taxonomy=sorted(src.TAXA),metadata_sha256=files,parent_eligibility_sha256=sha256(ROOT/'evaluation/native_family_expansion_20261115.py'),script_sha256=sha256(__file__)))
    freeze(EXP/'entry_pool.json',meta);freeze(EXP/'candidate_pairs.json',[list(p) for p in pairs])
    ix={r['pdb']:r for r in meta};states={};rows=[];cases=[]
    for a,b in pairs:
        if ix[a]['prior_native_exact_partner'] or ix[b]['prior_native_exact_partner']:continue
        for pdb in (a,b):
            if pdb in states:continue
            try:
                p=ROOT/ix[pdb]['path'];st=gemmi.read_structure(str(p));assert st.info['_entry.id'].upper()==pdb,'entry_id_mismatch'
                ents=[e for e in st.entities if e.entity_type==gemmi.EntityType.Polymer]
                assert all(set(e.full_sequence)<=set(geo.SIDE) for e in ents),'noncanonical_polymer'
                v=complete_state(p);ss={c['sequence'] for c in v['chains']}
                assert ss==set(ix[pdb]['sequences']),'assembly_does_not_contain_both_partner_types'
                states[pdb]=v
            except (RuntimeError,KeyError,ValueError,AssertionError) as e:states[pdb]={'reason':str(e)}
    geo.read_cif=lru_cache(maxsize=2)(geo.read_cif)
    for a,b in pairs:
        row=dict(A=a,B=b);rows.append(row)
        if ix[a]['prior_native_exact_partner'] or ix[b]['prior_native_exact_partner']:row['reason']='exact_partner_in_prior_native_panel';continue
        if any('reason' in states[x] for x in (a,b)):row['reason']='ineligible_state';row['details']={x:states[x]['reason'] for x in (a,b) if 'reason' in states[x]};continue
        st=[states[a],states[b]]
        if Counter(c['sequence'] for c in st[0]['chains'])!=Counter(c['sequence'] for c in st[1]['chains']):row['reason']='stoichiometry_differs';continue
        x,y=ix[a]['sequences'];mat=[]
        for s in st:
            def coords(c):return np.asarray([c['ca'][i+1] for i in range(len(c['sequence']))])
            mat.append(np.minimum.reduce([cdist(coords(i),coords(j)) for i in s['chains'] for j in s['chains'] if i['sequence']==x and j['sequence']==y]))
        v,w=mat;g=int(np.sum((v>=9)&(w<=7)));l=int(np.sum((w>=9)&(v<=7)));row.update(gained=g,lost=l)
        if not g+l:row['reason']='no_contact_change_at_frozen_margin';continue
        try:
            case=make_pair({'name':'native_recombine_'+digest(x+'|'+y)[:12],'reference':a},b,*st);cases.append(case);row.update(reason='geometry_qualified_pending_family_audit',questions=len(case['questions']))
        except (RuntimeError,ValueError,AssertionError,KeyError) as e:row.update(reason='independent_geometry_not_verified',detail=str(e))
    write_jsonl(OUT/'pair_audit.jsonl',rows);write_jsonl(OUT/'eligible_cases.jsonl',cases)
    dump(OUT/'state_audit.json',{k: {'passed':True,'chains':len(v['chains'])} if 'chains' in v else v for k,v in states.items()})
    summary=dict(complete=True,metadata_entries=len(entries),cached_deposits=len(paths),taxon_and_composition_matching_entries=len(meta),candidate_compositions=len(groups),unused_pairs=len(pairs),full_state_checks=len(states),full_states_pass=sum('chains' in s for s in states.values()),geometry_qualified_pairs=len(cases),reasons=dict(Counter(r['reason'] for r in rows)),state_reasons=dict(Counter(s.get('reason','pass') for s in states.values())),model_calls=0)
    dump(OUT/'summary.json',summary);print(json.dumps(summary))
if __name__=='__main__':main()
