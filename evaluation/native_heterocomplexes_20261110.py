"""Exact-composition natural heteromer panel; copy-permutation invariant interface queries."""
import json
import math
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from urllib.parse import urlencode

import gemmi
import numpy as np
from scipy.spatial.distance import cdist

from conformation_grounding import release_task_recompute as geo
from conformation_grounding.io import ROOT,dump,load,fetch,sha256,write_jsonl
from evaluation.remaining_task_screen_20261110 import digest,EXP,OUT

RAW=ROOT/'resources/remaining_tasks_20261110/heteromers'
FAMILIES=[dict(name='human_hemoglobin',reference='1HHO',named=['2HHB']),
          dict(name='T_maritima_IGPS',reference='1GPW',named=[]),
          dict(name='tryptophan_synthase',reference='1BKS',named=['1A50'])]

def protein_entities(st):
    return [e for e in st.entities if e.entity_type==gemmi.EntityType.Polymer
            and len(e.full_sequence)>=20 and set(e.full_sequence)<=set(geo.SIDE)]

def sequence(e):return ''.join(gemmi.find_tabulated_residue(v).one_letter_code for v in e.full_sequence)

def retrieve(pdb):return fetch('https://files.rcsb.org/download/'+pdb+'.cif',RAW/(pdb+'.cif'))

def state(path,max_chains=6,assembly_id='1',require_heteromer=True):
    st=gemmi.read_structure(str(path));geo.require(len(st)==1,'multiple_models')
    ents=protein_entities(st);seqs={lab:sequence(e) for e in ents for lab in e.subchains}
    assembly,=[a for a in st.assemblies if a.name==assembly_id]
    copies=[(label,op) for g in assembly.generators for label in g.subchains if label in seqs for op in g.operators]
    geo.require(2<=len(copies)<=max_chains and (len({seqs[c] for c,_ in copies})==2 or not require_heteromer),'not_two_partner_types_2to'+str(max_chains)+'chains')
    chains=[]
    for label,op in copies:
        records=defaultdict(list)
        for chain in st[0]:
            for r in chain:
                if r.subchain==label and r.label_seq is not None:records[r.label_seq].append(r)
        ca={};bb={}
        for pos,rr in records.items():
            if len(rr)!=1:continue
            r=rr[0]
            if not 1<=pos<=len(seqs[label]) or gemmi.find_tabulated_residue(r.name).one_letter_code!=seqs[label][pos-1]:continue
            atoms={}
            for name in ('N','CA','C','O'):
                aa=[a for a in r if a.name==name]
                if len(aa)!=1 or aa[0].altloc!='\0' or abs(aa[0].occ-1)>1e-5:continue
                v=op.transform.apply(aa[0].pos);atoms[name]=[v.x,v.y,v.z]
            if 'CA' in atoms:ca[pos]=atoms['CA']
            if len(atoms)==4:bb[pos]=atoms
        chains.append(dict(label_chain=label,operation_id=op.name,sequence=seqs[label],sequence_sha256=digest(seqs[label]),ca=ca,backbone=bb))
    chains.sort(key=lambda c:(c['sequence_sha256'],c['label_chain'],c['operation_id']))
    return dict(source_path=path.relative_to(ROOT).as_posix(),sha256=sha256(path),assembly_id=assembly_id,chains=chains)

def discover(f):
    ref=retrieve(f['reference']);st=gemmi.read_structure(str(ref));entries=[];queries=[]
    for e in protein_entities(st):
        seq=sequence(e)
        payload=dict(query=dict(type='terminal',service='sequence',parameters=dict(evalue_cutoff=.1,identity_cutoff=1.,sequence_type='protein',value=seq)),return_type='polymer_entity',request_options=dict(return_all_hits=True))
        p=RAW/(digest(seq)[:16]+'_search.json')
        fetch('https://search.rcsb.org/rcsbsearch/v2/query?'+urlencode({'json':json.dumps(payload)}),p)
        response=load(p) if p.stat().st_size else {}
        entries.append({r['identifier'].split('_')[0] for r in response.get('result_set',[])})
        queries.append(dict(sequence_sha256=digest(seq),path=p.relative_to(ROOT).as_posix(),sha256=sha256(p)))
    shared=set.intersection(*entries)-{f['reference']}
    return dict(**f,queries=queries,candidates=sorted(set(f['named'])|set(sorted(shared,key=digest)[:12])))

def make_pair(f,pdb,a,b):
    composition=lambda x:Counter(c['sequence'] for c in x['chains'])
    geo.require(composition(a)==composition(b),'complete_partner_sequences_or_stoichiometry_differ')
    seqs=sorted(composition(a),key=digest)
    groups={s:[[c for c in st['chains'] if c['sequence']==seq] for seq in seqs] for s,st in [('A',a),('B',b)]}
    common=[sorted(set.intersection(*[set(c['ca']) for ss in groups.values() for c in ss[k]])) for k in (0,1)]
    geo.require(all(len(p)>=.8*len(seqs[k]) for k,p in enumerate(common)),'common_CA_below_80percent')
    arrays={}
    for side,cc in groups.items():
        arrays[side]=np.minimum.reduce([cdist(np.array([x['ca'][i] for i in common[0]]),np.array([y['ca'][j] for j in common[1]])) for x,y in product(*cc)])
    da,db=arrays['A'],arrays['B'];pid=f['name']+'/'+f['reference']+'_'+pdb;qs=[]
    for label,mask in [('gained',(da>=9)&(db<=7)),('lost',(da<=7)&(db>=9)),('retained',(da<=7)&(db<=7)),('absent',(da>=9)&(db>=9)&(np.minimum(da,db)<=15))]:
        ijs=np.argwhere(mask)
        for i,j in sorted(ijs,key=lambda v:digest(pid+'|'+str(common[0][v[0]])+'|'+str(common[1][v[1]])))[:3]:
            pos=[common[0][i],common[1][j]];atoms={};ds={};copies={}
            for side,st in [('A',a),('B',b)]:
                doc=geo.read_cif(ROOT/st['source_path']);xyz=[]
                for k,cc in enumerate(groups[side]):
                    xyz.append([geo.transformed(doc,c,geo.atom(doc,c['label_chain'],pos[k],'CA')['xyz'],st['assembly_id']) for c in cc])
                d=min(math.dist(x,y) for x,y in product(*xyz));geo.require(abs(d-arrays[side][i,j])<1e-8,'independent_CIF_distance_mismatch')
                shift=np.mean([x for xx in xyz for x in xx],axis=0)
                atoms[side]={key:{str(pos[k]):np.round(np.asarray(x)-shift,4).tolist()} for k,xx in enumerate(xyz) for c,x in enumerate(xx) for key in [f'{"X" if k==0 else "Y"}{c+1}']}
                ds[side]=d;copies[side]=[len(g) for g in groups[side]]
            qs.append(dict(question_id='HX'+digest(pid+'|'+str(pos))[:14],task='heterointerface',pair_id=pid,group=f['name'],pool='external_diagnostic',positions=pos,atoms=atoms,distances=ds,change=label,sequences=dict(zip(('X','Y'),seqs)),query_definition='Minimum CA distance across all X copies and all Y copies; X and Y are different full sequences.',chain_copies=copies))
    geo.require(any(q['change'] in ('gained','lost') for q in qs),'no_contact_change_at_frozen_margin')
    return dict(pair_id=pid,group=f['name'],states={'A':a,'B':b},questions=qs)

def main():
    protocol=dict(families=FAMILIES,source='Exact RCSB sequence-search intersection over all reference protein entities; first 12 shared deposits by SHA ordering plus named literature comparators. Freeze source snapshot before geometry.',assembly='Deposited biological assembly 1, two different protein types and 2-6 chains; all complete chemical sequences and stoichiometry identical between states; >=80% CA observed in every copy. Full native chains retained.',questions='Minimum distance over all unlike-type chain copies, never swap unlike residue indices. Contact 8 A with 1 A margin. Three SHA-selected questions per class, one SHA-selected eligible pair per family; all exclusions retained. External diagnostic, not a new homology-blind generalization estimate.',native='Native multi-chain ProteinMPNN encoding and chain controls; must not equate an encoder probe with an end-to-end pretrained multichain LLM.')
    p=EXP/'heteromer_protocol.json'
    if p.exists():assert load(p)==protocol
    else:dump(p,protocol)
    snap=EXP/'heteromer_sources.json'
    if snap.exists():sources=load(snap)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:sources=list(pool.map(discover,FAMILIES))
        dump(snap,sources)
    ids=sorted({x for f in sources for x in [f['reference'],*f['candidates']]})
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(retrieve,ids))
    cache={};rows=[];cases=[];chosen=[]
    for f in sources:
        available=[]
        for pdb in f['candidates']:
            row=dict(family=f['name'],reference=f['reference'],other=pdb);rows.append(row)
            try:
                for x in (f['reference'],pdb):
                    if x not in cache:
                        try:cache[x]=state(RAW/(x+'.cif'))
                        except ValueError as e:cache[x]=str(e)
                    geo.require(isinstance(cache[x],dict),str(cache[x]))
                case=make_pair(f,pdb,cache[f['reference']],cache[pdb]);available.append(case);cases.append(case)
                row.update(status='eligible',questions=len(case['questions']))
            except (ValueError,KeyError) as e:row.update(status='excluded',reason=str(e))
        if available:chosen.append(min(available,key=lambda c:digest(c['pair_id'])))
        print('HETEROMER',f['name'],len(available),flush=True)
    directory=OUT/'heteromers'
    write_jsonl(directory/'candidates.jsonl',rows);write_jsonl(directory/'eligible_cases.jsonl',cases);write_jsonl(directory/'selected_cases.jsonl',chosen)
    questions=[q for c in chosen for q in c['questions']];write_jsonl(directory/'questions_private.jsonl',questions)
    summary=dict(candidates=len(rows),eligible_pairs=len(cases),selected_pairs=len(chosen),families=[c['group'] for c in chosen],questions=len(questions),labels=dict(Counter(q['change'] for q in questions)),reasons=dict(Counter(r.get('reason',r['status']) for r in rows)))
    dump(directory/'summary.json',summary);print(summary,flush=True)

if __name__=='__main__':main()
