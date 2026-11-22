"""Expand the unchanged local-CA protocol to all intrinsic/ligand source rows."""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path
import numpy as np
from . import week1_interface_followup as interface
from .io import ROOT, dump, load, read_jsonl, write_jsonl, sha256, stamp

BASE=interface.OUT
OUT=BASE/'additional_sources'
DIRECTED_QUESTIONS=interface.contact_questions

def homodimer_aware_questions(targets,partners):
    if targets[0]['sequence']!=partners[0]['sequence']:
        result=DIRECTED_QUESTIONS(targets,partners)
        result['metric']='unique_sequence_directed_interchain_CA_distance'
        return result
    common=sorted(set.intersection(*(set(s['coords']) for s in targets+partners)))
    interface.checked(len(common)/len(targets[0]['sequence'])>=.9,'insufficient_symmetric_homodimer_CA_coverage')
    counts=Counter(); questions=[]; worst=0.
    for offset,p in enumerate(common):
        for q in common[offset:]:
            distances=[]; directional=[]; independently=[]
            for n in (0,1):
                values=[float(np.linalg.norm(targets[n]['coords'][p]-partners[n]['coords'][q])),float(np.linalg.norm(targets[n]['coords'][q]-partners[n]['coords'][p]))]
                independent=[math.dist(targets[n]['independent'][p],partners[n]['independent'][q]),math.dist(targets[n]['independent'][q],partners[n]['independent'][p])]
                swap=[float(np.linalg.norm(partners[n]['coords'][p]-targets[n]['coords'][q])),float(np.linalg.norm(partners[n]['coords'][q]-targets[n]['coords'][p]))]
                interface.checked(abs(min(values)-min(swap))<1e-9,'homodimer_chain_swap_invariance_failure')
                distances.append(min(values)); directional.append(values); independently.append(min(independent))
            da,db=distances
            if not all(d<=7.5 or d>=8.5 for d in distances): continue
            label={(True,True):'retained',(False,False):'absent',(False,True):'gained',(True,False):'lost'}[(da<8,db<8)]
            if label in ('retained','absent') and (abs(da-db)>.5 or max(da,db)>16): continue
            counts[label]+=1
            if counts[label]>3: continue
            error=max(abs(a-b) for a,b in zip(distances,independently)); interface.checked(error<1e-4,'independent_distance_disagreement'); worst=max(worst,error)
            questions.append({'target_position':p,'partner_position':q,'unordered_sequence_positions':[p,q],
              'distance_A_angstrom':da,'distance_B_angstrom':db,'label':label,'metric':'homodimer_symmetric_minimum_crosschain_CA_distance',
              'directional_distances_A_angstrom':directional[0],'directional_distances_B_angstrom':directional[1],
              'winning_direction_A':[i for i,d in enumerate(directional[0]) if abs(d-da)<1e-9],
              'winning_direction_B':[i for i,d in enumerate(directional[1]) if abs(d-db)<1e-9],
              'chain_swap_invariant_both_states':True,'independent_max_error_angstrom':error})
    return {'metric':'homodimer_symmetric_minimum_crosschain_CA_distance','counts':dict(counts),'questions':questions,
      'common_target_positions':common,'common_partner_positions':common,'independent_max_error_angstrom':worst,
      'chain_swap_invariance_checked':True,'question_semantics':'For unordered positions {i,j}, does at least one of CA(chain1,i)-CA(chain2,j) and CA(chain1,j)-CA(chain2,i) contact? This is not a uniquely identified directed chain pair.'}

def amend():
    interface.checked(not(OUT/'candidate_audit.jsonl').exists(),'Cannot change protocol after geometric screening')
    interface.checked(not(OUT/'symmetry_amendment.json').exists(),'Symmetry protocol already frozen')
    dump(OUT/'symmetry_amendment.json',{'frozen_at_utc':stamp(),'reason':'Same-sequence homodimer target/partner identities cannot be uniquely inferred across states; directed target swap can fabricate a gained/lost pair.',
      'override':'For homodimer use unordered sequence positions i<=j and minimum of the two symmetric cross-chain CA distances in each state. Export both component distances and winning directions. Every candidate checks chain-swap invariance. Unique-sequence heteromers retain directed metric.',
      'coverage':'Common CA positions across both chains and both states >=90% of full sequence, occupancy1/noaltloc inherited.',
      'same_complex':'Same PDB, assembly and unordered chain pair in both states is a same-complex control, never an independent changed structure pair.',
      'thresholds':'Unchanged 8 A cutoff, clear <=7.5 or >=8.5, stable delta<=0.5 A, max control distance16 A.',
      'limits':'Symmetric local CA contact task only; no directed biological chain correspondence, all-atom/BSA or affinity claim.'})
    dump(OUT/'symmetry_amendment.lock.json',{'sha256':sha256(OUT/'symmetry_amendment.json')})
    print('Frozen chain-swap-invariant homodimer amendment before any expansion geometry')

def prepare():
    interface.checked(not (OUT/'protocol.lock.json').exists(),'Expansion already frozen')
    protected,_=interface.guards(); rows=[]; source_hashes={}
    for kind in ('intrinsic','ligand-induced'):
        path=ROOT/'data_manifest/upstream'/f'promise_{kind}.csv'
        interface.checked(sha256(path)==load(path.with_suffix('.csv.source.json'))['sha256'],'source changed')
        source_hashes[path.relative_to(ROOT).as_posix()]=sha256(path)
        with path.open(encoding='utf-8') as stream:
            rows.extend(dict(r,candidate_id=f'{kind}_{n:03d}',source=f'ProMiSE {kind}') for n,r in enumerate(csv.DictReader(stream),1))
    OUT.mkdir(parents=True); write_jsonl(OUT/'source_rows.jsonl',rows)
    selection={'frozen_at_utc':stamp(),'rule':'ALL 109 intrinsic and 350 ligand-induced source rows, no outcome selection. Quarantine protected PDBs before downloads. Unchanged local-CA geometry protocol. Source manifest order.',
      'parent_protocol_sha256':sha256(BASE/'protocol.json'),'source_hashes':source_hashes,'total_rows':len(rows),'protected_PDB_rows':sum(bool({r['pdb_a'].upper(),r['pdb_b'].upper()}&protected) for r in rows)}
    dump(OUT/'selection.json',selection)
    ids=sorted({r[k].upper() for r in rows if not({r['pdb_a'].upper(),r['pdb_b'].upper()}&protected) for k in ('pdb_a','pdb_b')})
    queue=[]
    for pdb in ids:
        candidates=[ROOT/'structures/raw'/f'{pdb}.cif',BASE/'source_cache'/f'{pdb}.cif']
        path=next((p for p in candidates if p.exists() and p.with_suffix('.cif.source.json').exists()),OUT/'source_cache'/f'{pdb}.cif')
        if path.exists(): interface.checked(sha256(path)==load(path.with_suffix('.cif.source.json'))['sha256'],'cache changed')
        queue.append({'pdb':pdb,'url':f'https://files.rcsb.org/download/{pdb}.cif','path':path.relative_to(ROOT).as_posix(),'already_cached':path.exists()})
    dump(OUT/'download_queue.json',queue)
    dump(OUT/'protocol.lock.json',{'queue_sha256':sha256(OUT/'download_queue.json'),'selection_sha256':sha256(OUT/'selection.json'),'rows_sha256':sha256(OUT/'source_rows.jsonl'),'parent_protocol_sha256':sha256(BASE/'protocol.json')})
    print({'source_rows':len(rows),'quarantined_rows':selection['protected_PDB_rows'],'download_missing':sum(not q['already_cached'] for q in queue)})

def run():
    interface.checked(not(OUT/'results.lock.json').exists(),'Completed expansion immutable')
    lock=load(OUT/'protocol.lock.json')
    for name,key in [('selection.json','selection_sha256'),('source_rows.jsonl','rows_sha256'),('download_queue.json','queue_sha256')]: interface.checked(sha256(OUT/name)==lock[key],'frozen expansion changed')
    interface.checked(sha256(BASE/'protocol.json')==lock['parent_protocol_sha256'],'geometry protocol changed')
    interface.checked(sha256(OUT/'symmetry_amendment.json')==load(OUT/'symmetry_amendment.lock.json')['sha256'],'symmetry protocol changed')
    protected,sequences=interface.guards(); paths={r['pdb']:ROOT/r['path'] for r in load(OUT/'download_queue.json')}; audit=[]
    interface.OUT=OUT
    interface.contact_questions=homodimer_aware_questions
    for n,row in enumerate(read_jsonl(OUT/'source_rows.jsonl'),1):
        result=interface.screen_record(row,paths,protected,sequences); audit.append(result); write_jsonl(OUT/'candidate_audit.jsonl',audit)
        print(n,result['candidate_id'],result['status'],result.get('reason',''),flush=True)
    summary={'created_at_utc':stamp(),'source_rows':len(audit),'source_status_counts':{s:dict(Counter(r['status'] for r in audit if r['source']==s)) for s in ('ProMiSE intrinsic','ProMiSE ligand-induced')},
      'exclusion_reasons':dict(Counter(r.get('reason','') for r in audit if r['status']=='excluded')),'status_counts':dict(Counter(r['status'] for r in audit)),
      'candidate_local_CA_interface_change_rows':sum(r['status']=='candidate_local_CA_interface_change_review_pending' for r in audit),
      'formal_test_scoring_authorized':False,'human_approved_pairs':0,'all_atom_interface_admitted_pairs':0,'GPU_hours':0,'model_API_calls':0,
      'limits':'Local CA development candidates, awaiting deduplication/export, family/domain audit, and biological review. Not all-atom interfaces or formal test.'}
    dump(OUT/'summary.json',summary)
    dump(OUT/'results.lock.json',{'created_at_utc':stamp(),'script_sha256':sha256(Path(__file__)),'geometry_script_sha256':sha256(Path(interface.__file__)),'files':{p.relative_to(OUT).as_posix():sha256(p) for p in OUT.rglob('*') if p.is_file() and p.name!='results.lock.json'}})
    print(summary)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('action',choices=('prepare','download','amend','run')); args=parser.parse_args()
    if args.action=='download': interface.OUT=OUT; interface.download()
    else: {'prepare':prepare,'amend':amend,'run':run}[args.action]()
