"""Frozen development-only assembly-aware local CA contact feasibility audit."""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import gemmi
import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from .geometry import CANONICAL, column, read_chain
from .io import ROOT, dump, load, read_jsonl, write_jsonl, sha256, stamp, fetch
from .probe_controls import validate_split

OUT = ROOT/'experiments/week1_interface_followup_20261023'
SOURCE = ROOT/'data_manifest/upstream/promise_protein-induced.csv'
PROTOCOL = {
 'version':'local_interchain_CA_contacts_dev_v1',
 'scope':'Development feasibility only. Not buried surface area, heavy-atom interface, affinity, or expert biological approval.',
 'selection':'All 118 pinned protein-induced source rows plus original 30 pilot pairs; exclude frozen test-candidate PDBs before download and exact sequences before coordinate feature extraction.',
 'identity':'Complete canonical chemical sequence, no modification/covalent adduct/interchain disulfide; identical target and partner sequences, stoichiometry and per-chain disulfide topology.',
 'assembly':'Explicit source assembly IDs only; Gemmi AddNumber expansion checked against raw CIF operation matrices and independently calculated transformed coordinates.',
 'partner_mapping':'Unique complete-sequence mapping after removing specified target; a homodimer has one remaining partner and is unambiguous. Repeated equivalent remaining partners are excluded.',
 'local_completeness':'Only queried CA needs complete occupancy 1, no altloc or duplicate; common target and partner CA positions >=90% of full sequences in each state. No whole-chain side-chain completeness requirement.',
 'contact_cutoff_angstrom':8.0, 'clear_contact_max_angstrom':7.5, 'clear_noncontact_min_angstrom':8.5,
 'stable_delta_max_angstrom':0.5, 'max_control_distance_angstrom':16.0,
 'query_selection':'All clear gained/lost residue pairs, all retained/absent with delta<=0.5 and max distance<=16; deterministic lexicographic first 3 each per partner for review export. Full counts retained; no model outcomes used.',
 'independent_check':'Every exported distance uses NumPy on Gemmi expansion and math.dist on raw-coordinate matrix transform; tolerance 1e-4 A; proper rigid transforms only.',
 'admission':'candidate development geometry only; no formal test admission or biological interface approval',
 'frozen_at_utc':None,
}

def checked(condition, message):
    if not condition: raise ValueError(message)

def source_rows():
    checked(sha256(SOURCE)==load(SOURCE.with_suffix('.csv.source.json'))['sha256'],'source hash changed')
    with SOURCE.open(encoding='utf-8') as stream: return list(csv.DictReader(stream))

def guards():
    split=validate_split()
    return ({p.upper() for r in split if r['split']=='test_candidate' for p in r['pdb_ids']},
            {r['sequence_group_id'] for r in split if r['split']=='test_candidate'})

def prepare():
    checked(not (OUT/'protocol.json').exists(),'Protocol already frozen; do not overwrite')
    protected,_=guards(); rows=source_rows(); OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(PROTOCOL); protocol['frozen_at_utc']=stamp(); dump(OUT/'protocol.json',protocol)
    needed=sorted({r[k].upper() for r in rows if not ({r['pdb_a'].upper(),r['pdb_b'].upper()}&protected) for k in ('pdb_a','pdb_b')})
    queue=[]
    for pdb in needed:
        old=ROOT/'structures/raw'/f'{pdb}.cif'
        if old.exists() and old.with_suffix('.cif.source.json').exists():
            checked(sha256(old)==load(old.with_suffix('.cif.source.json'))['sha256'],'old raw hash changed')
            path=old
        else: path=OUT/'source_cache'/f'{pdb}.cif'
        queue.append({'pdb':pdb,'path':path.relative_to(ROOT).as_posix(),'url':f'https://files.rcsb.org/download/{pdb}.cif','already_cached':path.exists()})
    dump(OUT/'download_queue.json',queue)
    dump(OUT/'protocol.lock.json',{'protocol_sha256':sha256(OUT/'protocol.json'),'source_sha256':sha256(SOURCE),'queue_sha256':sha256(OUT/'download_queue.json')})
    print({'queued':len(queue),'download_missing':sum(not r['already_cached'] for r in queue)})

def download():
    lock=load(OUT/'protocol.lock.json'); checked(sha256(OUT/'download_queue.json')==lock['queue_sha256'],'queue changed')
    def one(row):
        try:
            fetch(row['url'],ROOT/row['path']); return {'pdb':row['pdb'],'status':'available','sha256':sha256(ROOT/row['path'])}
        except Exception as error: return {'pdb':row['pdb'],'status':'failed','error':str(error)}
    results=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for f in as_completed([pool.submit(one,r) for r in load(OUT/'download_queue.json')]):
            results.append(f.result()); print(len(results),results[-1]['pdb'],results[-1]['status'],flush=True)
    dump(OUT/'download_results.json',sorted(results,key=lambda r:r['pdb']))

def chemical_metadata(doc, auth):
    """Entity metadata only: used for holdout checks before read_chain geometry."""
    n=len(column(doc,'_atom_site.id'))
    labels={l for a,l,p in zip(column(doc,'_atom_site.auth_asym_id',n),column(doc,'_atom_site.label_asym_id',n),column(doc,'_atom_site.label_seq_id',n)) if a==auth and p.isdigit()}
    checked(len(labels)==1,'polymer_label_not_unique'); label=next(iter(labels))
    entities=dict(zip(column(doc,'_struct_asym.id'),column(doc,'_struct_asym.entity_id'))); entity=entities[label]
    residues={}
    for e,p,m in zip(column(doc,'_entity_poly_seq.entity_id'),column(doc,'_entity_poly_seq.num'),column(doc,'_entity_poly_seq.mon_id')):
        if e==entity: residues.setdefault(int(p),set()).add(m)
    checked(residues and sorted(residues)==list(range(1,max(residues)+1)),'incomplete_polymer_sequence_metadata')
    checked(all(len(m)==1 and next(iter(m)) in CANONICAL for m in residues.values()),'noncanonical_modified_or_microheterogeneous_polymer')
    sequence=''.join(CANONICAL[next(iter(residues[p]))] for p in sorted(residues))
    return {'label_chain':label,'sequence':sequence,'sequence_sha256':hashlib.sha256(sequence.encode()).hexdigest()}

def resolve_origin(doc, copy_name):
    auth=set(column(doc,'_atom_site.auth_asym_id'))
    choices=[a for a in auth if re.fullmatch(re.escape(a)+r'\d+',copy_name)]
    checked(len(choices)==1,'assembly_origin_ambiguous'); return choices[0]

def expand_expression(expression):
    groups=re.findall(r'\(([^)]+)\)',expression) or [expression]
    output=[]
    for group in groups:
        options=[]
        for item in group.split(','):
            if re.fullmatch(r'\d+-\d+',item):
                a,b=map(int,item.split('-')); options.extend(map(str,range(a,b+1)))
            else: options.append(item)
        output.append(options)
    return list(itertools.product(*output))

def raw_transforms(doc, assembly, label):
    ids=column(doc,'_pdbx_struct_oper_list.id'); transforms={}
    for n,ident in enumerate(ids):
        matrix=np.array([[float(column(doc,f'_pdbx_struct_oper_list.matrix[{i}][{j}]')[n]) for j in (1,2,3)] for i in (1,2,3)])
        vector=np.array([float(column(doc,f'_pdbx_struct_oper_list.vector[{i}]')[n]) for i in (1,2,3)])
        transforms[ident]=(matrix,vector)
    output=[]
    for a,expression,labels in zip(column(doc,'_pdbx_struct_assembly_gen.assembly_id'),column(doc,'_pdbx_struct_assembly_gen.oper_expression'),column(doc,'_pdbx_struct_assembly_gen.asym_id_list')):
        if a!=str(assembly) or label not in labels.split(','): continue
        for combination in expand_expression(expression):
            mat=np.eye(3); vec=np.zeros(3)
            for op in combination:
                om,ov=transforms[op]; vec=mat@ov+vec; mat=mat@om
            checked(np.max(np.abs(mat.T@mat-np.eye(3)))<1e-4 and abs(np.linalg.det(mat)-1)<1e-4,'nonproper_assembly_transform')
            if not any(np.max(np.abs(mat-m))<1e-9 and np.max(np.abs(vec-v))<1e-9 for _,m,v in output): output.append(('*'.join(combination),mat,vec))
    checked(output,'no_explicit_assembly_operation'); return output

def assembly_inventory(path, reference, protected_sequences):
    doc=MMCIF2Dict(str(path)); structure=gemmi.read_structure(str(path))
    origin=resolve_origin(doc,reference['chain']); targetmeta=chemical_metadata(doc,origin)
    checked(targetmeta['sequence_sha256'] not in protected_sequences,'protected_target_sequence_no_geometry')
    # Metadata checks for every protein polymer precede coordinate feature construction.
    atomauth=column(doc,'_atom_site.auth_asym_id'); atomlabel=column(doc,'_atom_site.label_asym_id')
    atompos=column(doc,'_atom_site.label_seq_id'); meta={}
    for auth in sorted({a for a,p in zip(atomauth,atompos) if p.isdigit()}):
        try: m=chemical_metadata(doc,auth)
        except ValueError: continue
        checked(m['sequence_sha256'] not in protected_sequences,'protected_assembly_sequence_no_geometry'); meta[auth]=m
    structure.transform_to_assembly(str(reference['assembly']),gemmi.HowToNameCopiedChain.AddNumber)
    chains={}; unknown=[]
    for chain in structure[0]:
        if not any(r.entity_type==gemmi.EntityType.Polymer for r in chain): continue
        auth=resolve_origin(doc,chain.name)
        if auth not in meta: unknown.append(chain.name); continue
        parsed=read_chain(path,{'kind':'auth','chain':auth}); coords={}; independent={}
        # Partial occupancy is explicitly excluded even if the older CA parser retained it.
        usable={p for p,m in parsed['mapping'].items() if abs(m['occupancy']-1)<1e-6}
        reverse={(m['auth_seq_id'],'' if m['insertion_code'] in ('.','?') else m['insertion_code']):p for p,m in parsed['mapping'].items() if p in usable}
        for residue in chain:
            pos=reverse.get((str(residue.seqid.num),residue.seqid.icode.strip()))
            if pos is None: continue
            atoms=[a for a in residue if a.name=='CA']; checked(len(atoms)==1,'expanded_CA_not_unique')
            coords[pos]=np.array([atoms[0].pos.x,atoms[0].pos.y,atoms[0].pos.z])
        checked(set(coords)==usable,'assembly_CA_mapping_incomplete')
        ops=raw_transforms(doc,reference['assembly'],parsed['metadata']['label_chain']); matches=[]
        for ident,mat,vec in ops:
            transformed={p:mat@np.array(parsed['independent'][p])+vec for p in usable}
            if all(np.max(np.abs(coords[p]-transformed[p]))<1e-4 for p in usable): matches.append((ident,mat,vec,transformed))
        checked(len(matches)==1,'assembly_operation_mapping_ambiguous_or_disagrees')
        ident,mat,vec,independent=matches[0]
        chains[chain.name]={'origin_auth_chain':auth,'sequence':parsed['sequence'],'sequence_sha256':hashlib.sha256(parsed['sequence'].encode()).hexdigest(),
          'chemical_sequence':parsed['chemical_sequence'],'topology':parsed['metadata']['disulfide_topology'],
          'coords':coords,'independent':independent,'mapping':{p:parsed['mapping'][p] for p in usable},
          'operation':{'id':ident,'matrix':mat.tolist(),'vector':vec.tolist()},'label_chain':parsed['metadata']['label_chain']}
    checked(not unknown,'assembly_has_unsupported_polymer:'+','.join(unknown))
    checked(reference['chain'] in chains,'target_absent_in_biological_assembly')
    return chains

def match_partners(a,b,target_a,target_b):
    checked(a[target_a]['sequence']==b[target_b]['sequence'],'full_target_sequence_mismatch')
    checked(a[target_a]['topology']==b[target_b]['topology'],'target_disulfide_topology_mismatch')
    left={k:v for k,v in a.items() if k!=target_a}; right={k:v for k,v in b.items() if k!=target_b}
    checked(Counter(x['sequence'] for x in left.values())==Counter(x['sequence'] for x in right.values()),'partner_sequence_or_stoichiometry_mismatch')
    checked(left,'no_protein_partner_in_both_assemblies')
    checked(all(n==1 for n in Counter(x['sequence'] for x in left.values()).values()),'equivalent_partner_mapping_ambiguous')
    result=[]
    for ka,va in sorted(left.items()):
        kb=next(k for k,v in right.items() if v['sequence']==va['sequence'])
        checked(va['topology']==right[kb]['topology'],'partner_disulfide_topology_mismatch'); result.append((ka,kb))
    return result

def contact_questions(targets,partners):
    positions=sorted(set(targets[0]['coords'])&set(targets[1]['coords'])); other=sorted(set(partners[0]['coords'])&set(partners[1]['coords']))
    checked(len(positions)/len(targets[0]['sequence'])>=.9,'insufficient_common_target_CA_coverage')
    checked(len(other)/len(partners[0]['sequence'])>=.9,'insufficient_common_partner_CA_coverage')
    counts=Counter(); selected=[]; verified=0.; pt=[np.stack([s['coords'][q] for q in other]) for s in partners]
    for p in positions:
        distance=[np.linalg.norm(pt[n]-targets[n]['coords'][p],axis=1) for n in (0,1)]
        for index,q in enumerate(other):
            da,db=float(distance[0][index]),float(distance[1][index])
            if not all(d<=7.5 or d>=8.5 for d in (da,db)): continue
            label={(True,True):'retained',(False,False):'absent',(False,True):'gained',(True,False):'lost'}[(da<8,db<8)]
            if label in ('retained','absent') and (abs(da-db)>.5 or max(da,db)>16): continue
            counts[label]+=1
            if counts[label]>3: continue
            independent=[math.dist(targets[n]['independent'][p],partners[n]['independent'][q]) for n in (0,1)]
            error=max(abs(da-independent[0]),abs(db-independent[1])); checked(error<1e-4,'independent_distance_disagreement'); verified=max(verified,error)
            selected.append({'target_position':p,'partner_position':q,'distance_A_angstrom':da,'distance_B_angstrom':db,'label':label,'independent_max_error_angstrom':error})
    return {'counts':dict(counts),'questions':selected,'common_target_positions':positions,'common_partner_positions':other,'independent_max_error_angstrom':verified}

def serial_chain(chain):
    return {k:({str(p):v.tolist() for p,v in value.items()} if k in ('coords','independent') else value) for k,value in chain.items()}

def screen_record(row,paths,protected_ids,protected_sequences):
    result={'candidate_id':row['candidate_id'],'source':row['source'],'source_row':row,'states':{}}
    if {row['pdb_a'].upper(),row['pdb_b'].upper()}&protected_ids:
        result['status']='quarantined_protected_PDB_no_geometry'; return result
    if not row.get('asm_a') or not row.get('asm_b'):
        result['status']='excluded_no_explicit_both_assembly_references'; return result
    try:
        prepared={}
        # Sequence-only early identity/holdout check before any geometry for either state.
        for s in ('a','b'):
            pdb=row['pdb_'+s].upper(); path=paths.get(pdb,ROOT/'structures/raw'/f'{pdb}.cif')
            checked(path.exists(),'source_file_unavailable:'+pdb)
            checked(sha256(path)==load(path.with_suffix('.cif.source.json'))['sha256'],'raw_source_hash_changed')
            doc=MMCIF2Dict(str(path)); origin=resolve_origin(doc,row['chain_'+s]); meta=chemical_metadata(doc,origin)
            checked(meta['sequence_sha256'] not in protected_sequences,'protected_target_sequence_no_geometry')
            prepared[s]=(path,meta)
            result['states'][s.upper()]={'pdb':pdb,'raw_path':path.relative_to(ROOT).as_posix(),'raw_sha256':sha256(path),'target_metadata':meta}
        checked(prepared['a'][1]['sequence']==prepared['b'][1]['sequence'],'full_target_sequence_mismatch')
        assemblies={s:assembly_inventory(prepared[s][0],{'assembly':row['asm_'+s],'chain':row['chain_'+s]},protected_sequences) for s in ('a','b')}
        for s in ('a','b'):
            result['states'][s.upper()]['assembly_id']=row['asm_'+s]
            result['states'][s.upper()]['composition']={k:{'sequence_sha256':v['sequence_sha256'],'length':len(v['sequence']),'usable_CA':len(v['coords']),'origin_auth_chain':v['origin_auth_chain'],'operation':v['operation']} for k,v in assemblies[s].items()}
        partners=match_partners(assemblies['a'],assemblies['b'],row['chain_a'],row['chain_b']); comparisons=[]
        for pa,pb in partners:
            targets=[assemblies[s][row['chain_'+s]] for s in ('a','b')]; pair=[assemblies['a'][pa],assemblies['b'][pb]]
            item={'partner_A':pa,'partner_B':pb,'sequence_sha256':pair[0]['sequence_sha256']}
            try: item.update(contact_questions(targets,pair)); item['status']='local_geometry_verified'
            except ValueError as error: item['status']='excluded'; item['reason']=str(error)
            comparisons.append(item)
        result['partners']=comparisons
        changed=[x for x in comparisons if x.get('counts',{}).get('gained',0)+x.get('counts',{}).get('lost',0)>0]
        result['status']='candidate_local_CA_interface_change_review_pending' if changed else 'no_clear_local_CA_change_or_insufficient_coverage'
        # Keep independent coordinates even for stable pairs, to permit an auditable control.
        dump(OUT/'assemblies'/f"{row['candidate_id']}.json",{s:{k:serial_chain(v) for k,v in value.items()} for s,value in assemblies.items()})
    except Exception as error:
        result['status']='excluded'; result['reason']=str(error); result['error_type']=type(error).__name__
    return result

def run():
    checked(not (OUT/'results.lock.json').exists(),'Immutable completed run exists')
    lock=load(OUT/'protocol.lock.json'); checked(sha256(OUT/'protocol.json')==lock['protocol_sha256'],'protocol changed')
    protected,sequences=guards(); paths={r['pdb']:ROOT/r['path'] for r in load(OUT/'download_queue.json')}
    rows=[dict(r,candidate_id=f'protein_induced_{n:03d}',source='ProMiSE protein-induced') for n,r in enumerate(source_rows(),1)]
    for entry in read_jsonl(ROOT/'data_manifest/pilot_manifest.jsonl'):
        row={'candidate_id':entry['pair_id'],'source':'original pilot'}
        for s in ('a','b'):
            ref=entry['metadata_'+s.upper()]['reference']; row['pdb_'+s]=Path(entry['raw_'+s.upper()]).stem
            row['asm_'+s]=ref.get('assembly'); row['chain_'+s]=ref['chain']
        rows.append(row)
    audit=[]
    for n,row in enumerate(rows,1):
        result=screen_record(row,paths,protected,sequences); audit.append(result)
        write_jsonl(OUT/'candidate_audit.jsonl',audit); print(n,result['candidate_id'],result['status'],result.get('reason',''),flush=True)
    summary={'created_at_utc':stamp(),'protocol_sha256':lock['protocol_sha256'],'source_sha256':sha256(SOURCE),'source_rows':118,'original_pilot_rows':30,
      'status_counts':dict(Counter(r['status'] for r in audit)),'exclusion_reasons':dict(Counter(r.get('reason','') for r in audit if r['status']=='excluded')),
      'source_status_counts':{s:dict(Counter(r['status'] for r in audit if r['source']==s)) for s in ('ProMiSE protein-induced','original pilot')},
      'local_change_candidate_pairs':sum(r['status']=='candidate_local_CA_interface_change_review_pending' for r in audit),
      'changed_questions':sum(sum(q['label'] in ('gained','lost') for q in p.get('questions',[])) for r in audit for p in r.get('partners',[])),
      'all_exported_questions':sum(len(p.get('questions',[])) for r in audit for p in r.get('partners',[])),
      'independent_max_error_angstrom':max([p.get('independent_max_error_angstrom',0) for r in audit for p in r.get('partners',[])]+[0]),
      'formal_test_scoring_authorized':False,'human_approved_pairs':0,'all_atom_interface_admitted_pairs':0,'GPU_hours':0,'model_API_calls':0,
      'limits':'New local interchain CA distance development candidates only; no buried area or all-atom interface admission. New candidates need family/domain audit and biological review before model runs. Protected PDBs were not downloaded or geometrically inspected.'}
    dump(OUT/'summary.json',summary)
    dump(OUT/'results.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),'files':{p.relative_to(OUT).as_posix():sha256(p) for p in OUT.rglob('*') if p.is_file() and p.name!='results.lock.json'}})
    print(summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=('prepare','download','run')); args=parser.parse_args()
    {'prepare':prepare,'download':download,'run':run}[args.action]()
