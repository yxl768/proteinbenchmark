"""Offline public-task verifier. Run: python tasks/recompute.py --root tasks.

Dependencies: Python>=3.10, Biopython, Gemmi and NumPy. No network, model call,
historical checkout or author-local path is used. Raw CIFs are read anew.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import gemmi
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

# A read-only replay must not add generated files to the frozen public package.
sys.dont_write_bytecode=True

SIDE=dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),
 ['CB','CB CG CD NE CZ NH1 NH2','CB CG OD1 ND2','CB CG OD1 OD2','CB SG','CB CG CD OE1 NE2','CB CG CD OE1 OE2','',
  'CB CG ND1 CD2 CE1 NE2','CB CG1 CG2 CD1','CB CG CD1 CD2','CB CG CD CE NZ','CB CG SD CE','CB CG CD1 CD2 CE1 CE2 CZ',
  'CB CG CD','CB OG','CB OG1 CG2','CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2','CB CG CD1 CD2 CE1 CE2 CZ OH','CB CG1 CG2']))

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)

def reject_nonfinite(value):raise ValueError('nonfinite_json_number:'+value)

def finite_float(value):
    number=float(value)
    if not math.isfinite(number):reject_nonfinite(value)
    return number

def strict_json(text):return json.loads(text,parse_constant=reject_nonfinite,parse_float=finite_float)
def read_jsonl(path):return [strict_json(x) for x in Path(path).read_text(encoding='utf8').splitlines() if x.strip()]

def unique_rows(rows,keys,context):
    identities=[tuple(row[key] for key in keys) for row in rows]
    require(len(set(identities))==len(identities),'duplicate_'+context+'_identity')
    return rows

def safe_path(root,relative):
    p=(root/relative).resolve();require(p.is_relative_to(root.resolve()),'path_outside_task_package');return p

def check_state_identity(doc,state):
    entries=doc.get('_entry.id',[])
    require(len(entries)==1 and entries[0].upper()==state['pdb_id'].upper(),'raw_entry_pdb_id_mismatch')
    for chain in state.get('chains',[state]):
        authors={auth for label,auth in zip(doc['_atom_site.label_asym_id'],doc['_atom_site.auth_asym_id']) if label==chain['label_chain']}
        require(authors=={chain['auth_chain']},'raw_label_auth_chain_mismatch')

def read_cif(path):
    doc=MMCIF2Dict(str(path));block=gemmi.cif.read_file(str(path)).sole_block()
    names=['id','label_asym_id','auth_asym_id','label_seq_id','auth_seq_id','pdbx_PDB_ins_code','label_atom_id','label_comp_id','label_alt_id','occupancy','pdbx_PDB_model_num','Cartn_x','Cartn_y','Cartn_z']
    bio=list(zip(*(doc['_atom_site.'+x] for x in names)))
    # Gemmi's raw CIF table retains quotes around ligand atom names such as
    # "O5'"; Biopython returns decoded strings. Preserve missing-value tokens.
    other=[[gemmi.cif.as_string(x) if x.startswith(('"',"'")) else x for x in r] for r in block.find('_atom_site.',names)]
    require(len(bio)==len(other),'independent_raw_atom_count')
    chains={}; maxerr=0.
    for row,check in zip(bio,other):
        require(list(row[:11])==check[:11],'independent_raw_atom_mapping')
        xyz=[float(x) for x in row[11:]];z=[float(x) for x in check[11:]]
        require(all(math.isfinite(x) for x in xyz),'nonfinite_coordinate')
        maxerr=max(maxerr,math.dist(xyz,z))
        identifier,label,auth,pos,author,ins,atom,mon,alt,occ,model=row[:11]
        if model!='1' or not pos.isdigit():continue
        item={'atom_site_id':identifier,'auth_chain':auth,'auth_seq_id':author,'insertion_code':ins,
              'residue_name':mon,'altloc':alt,'occupancy':float(occ),'xyz':xyz}
        chains.setdefault(label,{}).setdefault(int(pos),{}).setdefault(atom,[]).append(item)
    require(maxerr<1e-10,'independent_raw_coordinate_mismatch')
    entities={}
    for entity,pos,mon in zip(doc['_entity_poly_seq.entity_id'],doc['_entity_poly_seq.num'],doc['_entity_poly_seq.mon_id']):
        require(mon in SIDE,'noncanonical_sequence');require(int(pos) not in entities.setdefault(entity,{}),'microheterogeneous_sequence')
        entities[entity][int(pos)]=mon
    seq={label:[entities[entity][p] for p in sorted(entities[entity])] for label,entity in zip(doc['_struct_asym.id'],doc['_struct_asym.entity_id']) if entity in entities}
    return {'doc':doc,'chains':chains,'sequences':seq,'parser_error':maxerr}

def atom(struct,label,pos,name):
    rows=struct['chains'].get(label,{}).get(pos,{}).get(name,[])
    require(len(rows)==1,'missing_or_ambiguous_query_atom')
    r=rows[0];require(r['altloc'] in ('.','?') and abs(r['occupancy']-1)<1e-6,'query_atom_altloc_or_occupancy')
    require(r['residue_name']==struct['sequences'][label][pos-1],'query_atom_sequence_mismatch')
    return r

def author_groups(struct,chain,definition):
    result=[]
    for group in definition['groups']:
        positions=[]
        for author in group:
            hits=[]
            for pos,atoms in struct['chains'].get(chain,{}).items():
                if any(a['auth_seq_id']==str(author) and a['insertion_code'] in ('.','?','') for a in atoms.get('CA',[])):
                    hits.append(pos)
            require(len(hits)==1,'missing_or_ambiguous_author_CA:'+str(author))
            row=atom(struct,chain,hits[0],'CA')
            require(row['residue_name']==definition['expected'][str(author)],'literature_residue_identity_mismatch')
            positions.append(hits[0])
        result.append(positions)
    return result

def transformed(struct,chain,xyz,assembly):
    op=chain.get('operation_id')
    if op is None:return xyz
    doc=struct['doc'];found=False
    for aid,expr,labels in zip(doc['_pdbx_struct_assembly_gen.assembly_id'],doc['_pdbx_struct_assembly_gen.oper_expression'],doc['_pdbx_struct_assembly_gen.asym_id_list']):
        # Current public task corpus uses single operators1/2, not products.
        if aid!=assembly or chain['label_chain'] not in labels.split(','):continue
        expr=expr.strip('()');ops=[]
        for token in expr.split(','):
            if re.fullmatch(r'\d+-\d+',token):
                a,b=map(int,token.split('-'));ops.extend(str(x) for x in range(a,b+1))
            else:ops.append(token)
        found|=op in ops
    require(found,'operator_not_in_declared_biological_assembly')
    idx=doc['_pdbx_struct_oper_list.id'].index(op)
    return [sum(float(doc[f'_pdbx_struct_oper_list.matrix[{i+1}][{j+1}]'][idx])*xyz[j] for j in range(3))+float(doc[f'_pdbx_struct_oper_list.vector[{i+1}]'][idx]) for i in range(3)]

def residue_xyz(struct,chain,pos,metric,assembly):
    if metric=='CA':names=['CA']
    else:
        seq=struct['sequences'][chain['label_chain']];names=('N CA C O '+SIDE[seq[pos-1]]).split()
        if pos==len(seq):names.append('OXT')
        observed=struct['chains'][chain['label_chain']].get(pos,{})
        require(not(set(observed)-set(names)-{'H','D'}),'unexpected_residue_atoms')
    return [transformed(struct,chain,atom(struct,chain['label_chain'],pos,n)['xyz'],assembly) for n in names]

def contact_label(a,b,metric):
    cutoff,lo,hi,far=(8.,7.5,8.5,16.) if metric=='CA' else(4.5,4.,5.,10.)
    require(all(math.isfinite(x) and x>=0 for x in (a,b)),'invalid_distance')
    require(all(x<=lo or x>=hi for x in (a,b)),'threshold_buffer')
    value=('retained' if b<cutoff else 'lost') if a<cutoff else ('gained' if b<cutoff else 'absent')
    require(value in ('gained','lost') or(abs(b-a)<=.5 and max(a,b)<=far),'outside_stable_control_policy')
    return value

def distance_for(q,state,struct):
    chains=state['chains']
    if q['task']=='distance':
        groups=author_groups(struct,chains[0]['label_chain'],q['definition'])
        means=[]
        for group in groups:
            points=[atom(struct,chains[0]['label_chain'],p,'CA')['xyz'] for p in group]
            means.append([math.fsum(x[k] for x in points)/len(points) for k in range(3)])
        return math.dist(*means)
    i,j=q['positions'];a,b=chains;assembly=state['assembly_id']
    values=[]
    for u,v in [(i,j),(j,i)]:
        left=residue_xyz(struct,a,u,q['metric'],assembly);right=residue_xyz(struct,b,v,q['metric'],assembly)
        values.append(min(math.dist(x,y) for x in left for y in right))
    return min(values)

def compare_numeric(actual,expected,tolerance=1e-6):
    if isinstance(expected,dict):
        require(set(expected).issubset(actual),'missing_numeric_evidence_field')
        for k,v in expected.items():
            compare_numeric(actual[k],v,tolerance)
    elif isinstance(expected,list):
        require(len(actual)==len(expected),'list_size_mismatch')
        for x,y in zip(actual,expected):compare_numeric(x,y,tolerance)
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
        require(math.isclose(actual,expected,abs_tol=tolerance,rel_tol=1e-10),'numeric_recomputation_mismatch')
    else:require(actual==expected,'categorical_recomputation_mismatch')

def run(root,pocket=True):
    root=Path(root).resolve();lock=strict_json((root/'manifest.sha256.json').read_text(encoding='utf8'))
    for rel,h in lock.items():require(digest(safe_path(root,rel))==h,'package_hash_mismatch:'+rel)
    pair_rows=unique_rows(read_jsonl(root/'pairs.jsonl'),('pair_id',),'pair')
    questions=read_jsonl(root/'questions.jsonl');quarantine=read_jsonl(root/'distance_quarantine.jsonl')
    unique_rows(questions+quarantine,('question_id',),'question')
    pairs={r['pair_id']:r for r in pair_rows};cache={}
    for pair in pairs.values():
        seqs=[]
        for state in pair['states'].values():
            path=safe_path(root,state['path']);require(digest(path)==state['sha256'],'raw_hash_mismatch')
            if state['path'] not in cache:cache[state['path']]=read_cif(path)
            struct=cache[state['path']];check_state_identity(struct['doc'],state)
            for chain in state['chains']:
                seq=struct['sequences'][chain['label_chain']];require(seq==chain['chemical_sequence'],'complete_sequence_changed');seqs.append(seq)
        if pair.get('sequence_identical_required',True):require(all(x==seqs[0] for x in seqs),'full_pair_sequence_mismatch')
    checks=[]
    for q in questions:
        pair=pairs[q['pair_id']];distances={s:distance_for(q,state,cache[state['path']]) for s,state in pair['states'].items()}
        require(all(math.isfinite(distances[s]) and math.isfinite(q['distances_angstrom'][s]) for s in ('A','B')),'nonfinite_question_distance')
        if q['task']=='distance':
            delta=distances['B']-distances['A'];label='stable' if abs(delta)<=.5 else('increased' if delta>.5 else'decreased')
        else:label=contact_label(distances['A'],distances['B'],q['metric'])
        error=max(abs(distances[s]-q['distances_angstrom'][s]) for s in ('A','B'))
        require(error<1e-4 and label==q['label'],'question_recomputation_failed:'+q['question_id'])
        checks.append({'question_id':q['question_id'],'max_error_angstrom':error,'passed':True})
    rejected=0
    for q in quarantine:
        pair=pairs[q['pair_id']];seqs=[cache[s['path']]['sequences'][s['chains'][0]['label_chain']] for s in pair['states'].values()]
        if seqs[0]!=seqs[1]:reason='complete_deposited_chemical_sequence_mismatch'
        else:
            reason=None
            try:
                for s in pair['states'].values():distance_for(q,s,cache[s['path']])
            except ValueError as e:reason=str(e)
        require(reason is not None and any(reason==r or reason.split(':')[0] in r for r in q['reasons']),'quarantine_not_reproduced')
        rejected+=1
    pocket_count=0;raw_paths=set(cache)
    if pocket:
        spec=importlib.util.spec_from_file_location('public_pocket_numeric',root/'pocket_numeric.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        candidate_rows=unique_rows(read_jsonl(root/'pocket_candidates.jsonl'),('pair_id',),'pocket_pair')
        pocket_rows=unique_rows(read_jsonl(root/'pocket_quarantine.jsonl'),('pair_id','protocol_id'),'pocket_protocol')
        candidates={r['pair_id']:r for r in candidate_rows};inventory={};identity_docs={path:struct['doc'] for path,struct in cache.items()}
        for q in pocket_rows:
            c=candidates[q['pair_id']]
            if q['pair_id'] not in inventory:
                for state in c['states'].values():
                    path=safe_path(root,state['path']);require(digest(path)==state['sha256'],'raw_hash_mismatch')
                    if state['path'] not in identity_docs:identity_docs[state['path']]=MMCIF2Dict(str(path))
                    check_state_identity(identity_docs[state['path']],state)
                inventory[q['pair_id']]={s:mod.read_atoms(safe_path(root,v['path']),v['label_chain'],c['sequence_length']) for s,v in c['states'].items()}
                raw_paths.update(v['path'] for v in c['states'].values())
            ref,align,rad,probe=q['protocol_id'].split('/')
            actual=mod.measurement(inventory[q['pair_id']],c['site_positions'],ref,align,float(rad[1:]),float(probe[1:]))
            for key in ('numeric_status','status','label','reason_codes','grid','paired_MC','coordinate_proxy_decision'):
                if key in q:require(key in actual,'missing_recomputed_field:'+key);compare_numeric(actual[key],q[key])
            require(actual['status']=='quarantine','pocket_incorrectly_promoted');pocket_count+=1
    return {'passed':True,'questions_recomputed':len(checks),'distance_quarantines_reproduced':rejected,
        'pocket_protocols_recomputed':pocket_count,'pocket_included_in_verification':pocket,
        'raw_CIF_files_read':len(raw_paths),'maximum_label_distance_error_angstrom':max([r['max_error_angstrom'] for r in checks]+[0]),
        'network_calls':0,'model_calls':0,'human_approvals':0}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).parent);p.add_argument('--skip-pocket',action='store_true');p.add_argument('--report',type=Path)
    a=p.parse_args();result=run(a.root,not a.skip_pocket)
    if a.report:a.report.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,indent=2))
