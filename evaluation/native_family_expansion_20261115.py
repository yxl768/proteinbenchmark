"""Frozen native assembly screen in the benign-source APObind candidate snapshot."""
import copy
import hashlib
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial.distance import cdist

from conformation_grounding.io import ROOT, dump, load, sha256, write_jsonl
from evaluation.native_heterocomplexes_20261110 import state, make_pair

EXP=ROOT/'experiments/native_family_expansion_20261115'
OUT=ROOT/'review/native_family_expansion_20261115'
RAW=ROOT/'resources/remaining_tasks_20261110/pockets'


def digest(s):return hashlib.sha256(s.encode()).hexdigest()


def freeze(path,value):
    if path.exists():assert load(path)==value,str(path)
    else:dump(path,value)


def complete_state(path):
    st=gemmi.read_structure(str(path))
    # Reject nucleic acids, modified chains and omitted short protein partners.
    polymer=[e for e in st.entities if e.entity_type==gemmi.EntityType.Polymer]
    assert all(e.polymer_type==gemmi.PolymerType.PeptideL and len(e.full_sequence)>=20 for e in polymer),'noncanonical_or_short_polymer_partner'
    r=state(path,max_chains=12,require_heteromer=False)
    n=sum(len(c['sequence']) for c in r['chains'])
    assert n+2<=2048,'default_length_limit'
    assert all(len(c['backbone'])==len(c['sequence']) for c in r['chains']),'incomplete_or_ambiguous_backbone'
    assert len({c['sequence'] for c in r['chains']})<=2,'more_than_two_sequence_types'
    return r


def homomer_pair(spec,a,b):
    sequence=a['chains'][0]['sequence'];n=len(sequence)
    assert len(a['chains'])==len(b['chains']) and all(c['sequence']==sequence for s in (a,b) for c in s['chains']),'complete_partner_sequences_or_stoichiometry_differ'
    # Copies are exchangeable: each query is minimized over ordered DISTINCT chains.
    arrays={}
    for side,st in [('A',a),('B',b)]:
        coords=[np.array([c['ca'][i] for i in range(1,n+1)]) for c in st['chains']]
        arrays[side]=np.minimum.reduce([cdist(x,y) for i,x in enumerate(coords) for j,y in enumerate(coords) if i!=j])
    da,db=arrays['A'],arrays['B'];pid='native_'+spec['uniprot_id']+'/'+spec['apo']+'_'+spec['holo'];qs=[]
    upper=np.triu(np.ones((n,n),bool))
    for label,mask in [('gained',(da>=9)&(db<=7)),('lost',(da<=7)&(db>=9)),('retained',(da<=7)&(db<=7)),('absent',(da>=9)&(db>=9)&(np.minimum(da,db)<=15))]:
        for i,j in sorted(np.argwhere(mask&upper),key=lambda ij:digest(pid+'|'+str(ij.tolist())))[:3]:
            positions=[int(i+1),int(j+1)];atoms={}
            for side,st in [('A',a),('B',b)]:
                atoms[side]={'C'+str(k+1):{str(p):c['ca'][p] for p in positions} for k,c in enumerate(st['chains'])}
            qs.append(dict(question_id='NH'+digest(pid+'|'+str(positions))[:14],task='homointerface',pair_id=pid,
                group='native_'+spec['uniprot_id'],pool='external_diagnostic',positions=positions,atoms=atoms,
                distances={'A':float(da[i,j]),'B':float(db[i,j])},change=label,sequences={'X':sequence},
                query_definition='Minimum CA distance between the two specified residue positions over all ordered pairs of DISTINCT chain copies. Same-chain pairs are forbidden; copy naming cannot affect the answer.'))
    assert any(q['change'] in ('gained','lost') for q in qs),'no_contact_change_at_frozen_margin'
    return dict(pair_id=pid,group='native_'+spec['uniprot_id'],states={'A':a,'B':b},questions=qs)


def main():
    sources=[ROOT/'experiments/md_reaudit_20261114/apobind/candidates.json',ROOT/'experiments/md_reaudit_20261114/apobind_expansion/candidates.json']
    rows=[r for path in sources for r in load(path)]
    unique={}
    for r in rows:
        key=tuple(sorted((r['apo'],r['holo'])))
        if key not in unique:unique[key]=r
    specs=sorted(unique.values(),key=lambda r:digest(r['apo']+'|'+r['holo']))
    protocol=dict(date='2026-11-15',source_sha256={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
        candidate_pairs=len(specs),selection='All distinct pairs in the pre-existing natural-source taxonomy whitelist snapshot; no model outputs used.',
        eligibility='Exact full chemical composition and biological assembly 1, 2..12 complete protein chains, every N/CA/C/O unique occupancy1, no short omitted or nonprotein polymer partner, <=2046 total residues, unchanged native fusion contract.',
        geometry='CA contact8A, fixed1A margin, require at least one gained/lost query. Up to3 SHA-ordered questions per class; never choose using model answers. Homo-oligomers minimize across distinct copies only.',
        family_selection='One SHA-selected eligible pair per Pfam set; missing Pfam annotation remains unresolved. Family independence requires separate domain and sequence audit before QA.',
        scope='Adaptive external native diagnostic expansion; not a family-blind generalization estimate. Existing strict pocket labels unaffected.',script_sha256=sha256(__file__))
    if (EXP/'protocol.json').exists():
        original=load(EXP/'protocol.json')
        assert {k:v for k,v in original.items() if k!='script_sha256'}=={k:v for k,v in protocol.items() if k!='script_sha256'}
        if original['script_sha256']!=protocol['script_sha256']:
            freeze(EXP/'metadata_null_amendment.json',dict(original_script_sha256=original['script_sha256'],script_sha256=protocol['script_sha256'],
                reason='Treat null Pfam annotations as unresolved, preserving eligibility, geometry and selection thresholds. First execution failed at summary grouping before model requests.',scientific_protocol_unchanged=True))
    else:freeze(EXP/'protocol.json',protocol)
    freeze(EXP/'candidates.json',specs)
    cache={};audit=[];eligible=[]
    for index,spec in enumerate(specs):
        row={k:spec.get(k) for k in ('apo','holo','uniprot_id','source_pfams','source_taxonomy_ids','title')}
        audit.append(row)
        try:
            for pdb in (spec['apo'],spec['holo']):
                if pdb not in cache:
                    try:cache[pdb]=complete_state(RAW/(pdb+'.cif'))
                    except (AssertionError,ValueError,RuntimeError,KeyError,FileNotFoundError) as e:cache[pdb]=str(e)
                assert isinstance(cache[pdb],dict),pdb+':'+cache[pdb] if isinstance(cache[pdb],str) else pdb
            a,b=[cache[p] for p in (spec['apo'],spec['holo'])]
            assert Counter(c['sequence'] for c in a['chains'])==Counter(c['sequence'] for c in b['chains']),'complete_partner_sequences_or_stoichiometry_differ'
            if len({c['sequence'] for c in a['chains']})==1:
                case=homomer_pair(spec,a,b)
            else:
                case=make_pair(dict(name='native_'+spec['uniprot_id'],reference=spec['apo']),spec['holo'],a,b)
            case['source_metadata']=row.copy();eligible.append(case)
            row.update(status='eligible',questions=len(case['questions']),chains=len(a['chains']),residues=sum(len(c['sequence']) for c in a['chains']))
        except (AssertionError,ValueError,KeyError,RuntimeError) as e:row.update(status='excluded',reason=str(e))
        if (index+1)%50==0:print('SCREENED',index+1,'/',len(specs),'ELIGIBLE',len(eligible),flush=True)
    by_family=defaultdict(list)
    for c in eligible:
        family=tuple(sorted(x['rcsb_pfam_accession'] for x in (c['source_metadata'].get('source_pfams') or [])))
        if family:by_family[family].append(c)
    selected=[min(cc,key=lambda c:digest(c['pair_id'])) for family,cc in sorted(by_family.items())]
    write_jsonl(OUT/'screen.jsonl',audit);write_jsonl(OUT/'eligible_cases.jsonl',eligible);write_jsonl(OUT/'selected_cases_pending_family_audit.jsonl',selected)
    summary=dict(screened=len(specs),eligible_pairs=len(eligible),provisional_pfam_groups=len(selected),
        selected=[dict(pair_id=c['pair_id'],pfams=c['source_metadata']['source_pfams'],questions=len(c['questions']),task=c['questions'][0]['task']) for c in selected],
        reasons=dict(Counter(r.get('reason',r['status']).split(':')[-1] for r in audit)),model_generations=0,family_independence_confirmed=False)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
