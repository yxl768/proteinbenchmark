"""Ordered parallel execution of unchanged release contact quality rules.

Workers do no downloads or dataset writes. The parent commits in a frozen order,
assigns IDs, deduplicates, and records atomic events before periodic checkpoints.
"""
from __future__ import annotations
import argparse
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import hashlib,json,math,os,shutil,time
from pathlib import Path
import numpy as np
from . import release_contact_expansion as legacy
from .geometry import read_chain,sample_questions,Reject
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp

STATE_FILES={'audit':'data_manifest/audit.jsonl','pairs':'data_manifest/pilot_manifest.jsonl',
 'labels':'labels_private/pilot_labels.jsonl','evidence':'review/independent_evidence.jsonl','controls':'review/deterministic_controls.jsonl'}
PENDING='parallel_pending_pair'

def atomic_json(path,value):
 path=Path(path);temp=path.with_name(path.name+'.part');dump(temp,value);temp.replace(path)

def atomic_jsonl(path,rows):
 path=Path(path);temp=path.with_name(path.name+'.part');write_jsonl(temp,rows);temp.replace(path)

def historical_sequences(direct=True):
 roots=[ROOT,ROOT/'datasets/expanded_v2']
 if direct and (ROOT/'datasets/release_expansion_20261025/data_manifest/pilot_manifest.jsonl').exists():roots.append(ROOT/'datasets/release_expansion_20261025')
 return {r['sequence_group_id'] for root in roots for r in read_jsonl(root/'data_manifest/pilot_manifest.jsonl')}

def freeze_initial_order(dataset,path):
 """For verified new-output launches: raw directory must have been empty."""
 dataset=dataset.resolve();queue=read_jsonl(dataset/'data_manifest/candidates.jsonl')
 initial_cache={p.stem.upper() for root in (ROOT/'structures/raw',ROOT/'datasets/expanded_v2/structures/raw') for p in root.glob('*.cif') if p.with_suffix('.cif.source.json').exists()}
 queue.sort(key=lambda c:not all(c['pdb_'+s] in initial_cache for s in ('A','B')))
 order={r['candidate_id']:i for i,r in enumerate(queue)}
 audit=read_jsonl(dataset/'data_manifest/audit.jsonl')
 indices=[order[r['candidate_id']] for r in audit]
 if indices!=sorted(indices) or len(indices)!=len(set(indices)):raise ValueError('Existing audit is not an ordered unique subsequence')
 result={'schema':'initial_order_v1','basis':'Reconstructed original empty-output start: only ROOT/structures/raw and expanded_v2/structures/raw existed in cache_paths; frozen source rows stable-sorted by cache presence.',
  'source_queue_sha256':sha256(dataset/'data_manifest/candidates.jsonl'),'initial_cache_pdb_ids':sorted(initial_cache),
  'candidate_ids':[r['candidate_id'] for r in queue],'audit_rows_verified':len(audit),'audit_sha256_at_verification':sha256(dataset/'data_manifest/audit.jsonl')}
 if path.exists():
  previous=load(path)
  if previous['candidate_ids']!=result['candidate_ids'] or previous['source_queue_sha256']!=result['source_queue_sha256']:raise ValueError('Frozen order changed')
 else:atomic_json(path,result)
 return result

def analyze_candidate(candidate,paths,config,old_sequences):
 """Same order of scientific checks and same functions as serial expansion."""
 result={'status':'rejected','reached_sequence_check':False}
 try:
  paths=[Path(p) for p in paths]
  chains=[read_chain(p,candidate['reference_'+s]) for p,s in zip(paths,('A','B'))]
  a,b=chains
  if a['chemical_sequence']!=b['chemical_sequence']:raise Reject('full_construct_sequence_mismatch')
  if a['metadata']['disulfide_topology']!=b['metadata']['disulfide_topology']:raise Reject('disulfide_topology_mismatch')
  if any(r['metadata']['n_models']!=1 for r in chains):raise Reject('multimodel_structure')
  length=len(a['sequence']);group=hashlib.sha256(a['sequence'].encode()).hexdigest()
  result.update(reached_sequence_check=True,sequence_group_id=group)
  if group in old_sequences:raise Reject('previously_used_exact_sequence')
  if not config['min_length']<=length<=config['max_length']:raise Reject('length_outside_protocol')
  if len(set(a['coords'])&set(b['coords']))/length<config['min_common_ca_fraction']:raise Reject('insufficient_common_CA')
  swapped=int(candidate['candidate_id'][:8],16)%2==1
  if swapped:chains.reverse();paths.reverse();a,b=chains
  rng=np.random.default_rng(legacy.SEED+int(candidate['candidate_id'][:8],16))
  common,queries,pools=sample_questions(a,b,config,rng)
  evidence,controls=legacy.independently_validate(paths,chains,queries,PENDING)
  result.update(status='accepted',swapped=swapped,paths=[str(p) for p in paths],
   sequence=a['sequence'],sequence_length=length,common=common,queries=queries,pools=pools,
   coordinates_A={str(p):a['coords'][p].tolist() for p in common},coordinates_B={str(p):b['coords'][p].tolist() for p in common},
   mapping={'A':a['mapping'],'B':b['mapping']},metadata_A=a['metadata'],metadata_B=b['metadata'],evidence=evidence,controls=controls)
 except Exception as error:
  result.update(status='rejected' if isinstance(error,(Reject,ValueError,FileNotFoundError)) else 'pipeline_error',
   reason=str(error),exception_type=type(error).__name__)
 return result

def replace_ids(value,pid):
 if isinstance(value,str):return pid+value[len(PENDING):] if value.startswith(PENDING) else value
 if isinstance(value,list):return [replace_ids(x,pid) for x in value]
 if isinstance(value,dict):return {k:replace_ids(v,pid) for k,v in value.items()}
 return value

def acceptance_payload(candidate,result,pid,dataset,artifact_root=None):
 artifact_root=artifact_root or dataset;group=result['sequence_group_id'];paths=[Path(p) for p in result['paths']]
 normalized={'pair_id':pid,'sequence':result['sequence'],'chain':'chain_1','positions':result['common'],
  'coordinates_A':result['coordinates_A'],'coordinates_B':result['coordinates_B']}
 dump(artifact_root/'structures/normalized'/f'{pid}.json',normalized)
 dump(artifact_root/'mapping'/f'{pid}.json',result['mapping'])
 entry={'pair_id':pid,'sequence_group_id':group,'source':candidate['source'],'source_group':candidate['source_group'],'source_candidate':candidate,
  'display_states_swapped':result['swapped'],'sequence_length':result['sequence_length'],'sequence':result['sequence'],'common_ca_count':len(result['common']),
  'chemical_sequence_identical':True,'scope':'intrachain_CA_only','raw_A':paths[0].relative_to(dataset).as_posix(),
  'raw_B':paths[1].relative_to(dataset).as_posix(),'raw_sha256_A':sha256(paths[0]),'raw_sha256_B':sha256(paths[1]),
  'metadata_A':result['metadata_A'],'metadata_B':result['metadata_B'],'question_count':len(result['queries']),'available_label_pools':result['pools'],
  'normalized_sha256':sha256(artifact_root/'structures/normalized'/f'{pid}.json'),'review_scope':'all_questions_independent_geometry_and_endpoint_quality',
  'human_approved':False,'model_exposed':False,'formal_test_authorized':False}
 labels=[{'question_id':f'{pid}_q{i:02d}','pair_id':pid,'sequence_group_id':group,**q,
  'contact_A':q['distance_A_angstrom']<8,'contact_B':q['distance_B_angstrom']<8,
  'delta_distance_angstrom':q['distance_B_angstrom']-q['distance_A_angstrom']} for i,q in enumerate(result['queries'],1)]
 return {'entry':entry,'labels':labels,'evidence':replace_ids(result['evidence'],pid),'controls':replace_ids(result['controls'],pid),
  'normalized':normalized,'mapping':result['mapping']}

def apply_event(state,event):
 state['audit'].append(event['record'])
 payload=event.get('accepted')
 if payload:
  state['pairs'].append(payload['entry'])
  for key in ('labels','evidence','controls'):state[key].extend(payload[key])

def checkpoint(dataset,state):
 for key,relative in STATE_FILES.items():atomic_jsonl(dataset/relative,state[key])
 summary={'created_at_utc':stamp(),'accepted_pairs':len(state['pairs']),'questions':len(state['labels']),
  'quality_qualified_questions':sum(r['quality_qualified'] for r in state['evidence']),
  'audited_candidates':len(state['audit']),'rejections':dict(Counter(r.get('reason') for r in state['audit'] if r['status']=='rejected')),
  'controls_passed':len(state['controls']),'max_independent_error_angstrom':max((r['max_independent_error_angstrom'] for r in state['evidence']),default=0),
  'family_split':'pending_independent_official_domain_audit','model_runs':0,'formal_test_authorized':False}
 atomic_json(dataset/'summary.json',summary)
 return summary

def load_transaction_state(dataset):
 execution=dataset/'parallel_execution';bootstrap=execution/'bootstrap';bootstrap_manifest=execution/'bootstrap.json'
 if not bootstrap_manifest.exists():
  hashes={}
  for key,relative in STATE_FILES.items():
   destination=bootstrap/relative;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(dataset/relative,destination);hashes[relative]=sha256(destination)
  atomic_json(bootstrap_manifest,{'created_at_utc':stamp(),'files':hashes,'protocol_sha256':sha256(dataset/'protocol.json')})
 meta=load(bootstrap_manifest)
 if meta['protocol_sha256']!=sha256(dataset/'protocol.json'):raise ValueError('Original scientific protocol changed')
 for relative,digest in meta['files'].items():
  if sha256(bootstrap/relative)!=digest:raise ValueError('Bootstrap integrity failure')
 state={key:read_jsonl(bootstrap/relative) for key,relative in STATE_FILES.items()}
 events=sorted((execution/'events').glob('event_*.json'))
 if [p.name for p in events]!=[f'event_{i:08d}.json' for i in range(1,len(events)+1)]:raise ValueError('Non-contiguous transaction journal')
 for file in events:
  event=load(file);apply_event(state,event)
  if event.get('accepted'):
   payload=event['accepted'];pid=payload['entry']['pair_id']
   for relative,key in [(f'structures/normalized/{pid}.json','normalized'),(f'mapping/{pid}.json','mapping')]:
    if not (dataset/relative).exists():dump(dataset/relative,payload[key])
   if sha256(dataset/f'structures/normalized/{pid}.json')!=payload['entry']['normalized_sha256']:raise ValueError('Committed normalized artifact changed')
 return state,len(events)

def validate_against(dataset,report,limit):
 dataset=dataset.resolve();report=report.resolve();report.mkdir(parents=True,exist_ok=True)
 candidates={r['candidate_id']:r for r in read_jsonl(dataset/'data_manifest/candidates.jsonl')}
 audit=read_jsonl(dataset/'data_manifest/audit.jsonl');pairs={r['pair_id']:r for r in read_jsonl(dataset/'data_manifest/pilot_manifest.jsonl')}
 labels=read_jsonl(dataset/'labels_private/pilot_labels.jsonl');evidence=read_jsonl(dataset/'review/independent_evidence.jsonl');controls=read_jsonl(dataset/'review/deterministic_controls.jsonl')
 selected=[r for r in audit if r['status']=='accepted'][:limit]
 rejection_samples={}
 for r in audit:
  if r['status']=='rejected':rejection_samples.setdefault(r['reason'],r)
 selected+=list(rejection_samples.values())[:limit]
 old=historical_sequences();config=load(dataset/'protocol.json')['configuration'];results=[]
 reference_seen={};running_seen=set(old);selected_ids={r['candidate_id'] for r in selected}
 for rec in audit:
  if rec['candidate_id'] in selected_ids:reference_seen[rec['candidate_id']]=set(running_seen)
  if rec['status']=='accepted':running_seen.add(pairs[rec['pair_id']]['sequence_group_id'])
 with ProcessPoolExecutor(max_workers=2) as pool:
  futures=[]
  for rec in selected:
   c=candidates[rec['candidate_id']];paths=[str(dataset/'structures/raw'/f'{c["pdb_"+s]}.cif') for s in ('A','B')]
   futures.append((rec,c,pool.submit(analyze_candidate,c,paths,config,reference_seen[rec['candidate_id']])))
  for rec,c,future in futures:
   result=future.result();checks={'status':result['status']==rec['status']}
   if rec['status']=='accepted':
    pid=rec['pair_id'];payload=acceptance_payload(c,result,pid,dataset,report/'artifacts')
    payload=json.loads(json.dumps(payload,ensure_ascii=False,allow_nan=False))
    checks.update(entry=payload['entry']==pairs[pid],labels=payload['labels']==[r for r in labels if r['pair_id']==pid],
     evidence=payload['evidence']==[r for r in evidence if r['pair_id']==pid],
     controls=payload['controls']==[r for r in controls if r['question_id'].startswith(pid+'_')],
     normalized_sha256=sha256(report/'artifacts/structures/normalized'/f'{pid}.json')==sha256(dataset/'structures/normalized'/f'{pid}.json'),
     mapping_sha256=sha256(report/'artifacts/mapping'/f'{pid}.json')==sha256(dataset/'mapping'/f'{pid}.json'))
   else:checks['reason']=result.get('reason')==rec['reason'];checks['exception_type']=result.get('exception_type')==rec.get('exception_type')
   results.append({'candidate_id':c['candidate_id'],'reference_status':rec['status'],'checks':checks,'passed':all(checks.values())})
 summary={'cases':len(results),'passed':all(r['passed'] for r in results),'results':results,'serial_scientific_functions_unchanged':True}
 atomic_json(report/'validation.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)
 if not summary['passed']:raise ValueError('Parallel equivalence validation failed')

def run(dataset,order_path,workers,prefix,target,network):
 dataset=dataset.resolve();execution=dataset/'parallel_execution'
 if not dataset.is_relative_to(ROOT/'datasets'):raise ValueError('Dataset must be under workspace datasets')
 if (dataset/'dataset.lock.json').exists():raise ValueError('Dataset already frozen')
 if not 2<=workers<=4:raise ValueError('Use 2 to 4 independent workers')
 prefix=legacy.pair_prefix(prefix,True);order=load(order_path)
 if sha256(dataset/'data_manifest/candidates.jsonl')!=order['source_queue_sha256']:raise ValueError('Order source changed')
 source={r['candidate_id']:r for r in read_jsonl(dataset/'data_manifest/candidates.jsonl')}
 if len(order['candidate_ids'])!=len(source) or set(order['candidate_ids'])!=set(source):raise ValueError('Order must cover candidate pool exactly once')
 queue=[source[cid] for cid in order['candidate_ids']];protocol=load(dataset/'protocol.json');config=protocol['configuration']
 if target!=protocol['target_new_pairs'] or prefix!=protocol.get('pair_prefix','r4'):raise ValueError('Target/prefix would change frozen scientific execution protocol')
 state,event_count=load_transaction_state(dataset);old=historical_sequences();seen=old|{r['sequence_group_id'] for r in state['pairs']};seen_groups={r['source_group'] for r in state['pairs']}
 final={r['candidate_id']:r for r in state['audit']}
 done={cid for cid,r in final.items() if r['status']!='pipeline_error'}
 if any(r['status']=='pipeline_error' for r in final.values()):raise ValueError('Resolve prior pipeline errors before parallel continuation')
 legacy.OUT=dataset;cache=legacy.cache_paths();initial_cache=set(order['initial_cache_pdb_ids'])
 atomic_json(execution/'execution_plan.json',{'created_at_utc':stamp(),'workers':workers,'target':target,'pair_prefix':prefix,
  'order_path':order_path.resolve().as_posix(),'order_sha256':sha256(order_path),'script_sha256':sha256(Path(__file__)),
  'legacy_scientific_functions_sha256':sha256(Path(legacy.__file__)),'dedup_and_commit':'parent in original fixed order',
  'checkpoint':'atomic per-candidate event followed by periodic snapshots; recovery replays committed events from immutable bootstrap'})
 downloads={};pending=deque();cursor=0;last_checkpoint=time.monotonic();stopping=False;completed=False
 try:
  with ThreadPoolExecutor(max_workers=4) as download_pool,ProcessPoolExecutor(max_workers=workers) as compute_pool,ThreadPoolExecutor(max_workers=workers*2) as dispatch_pool:
   def dispatch(candidate,download_futures):
    paths=[str(f.result()) for f in download_futures]
    return compute_pool.submit(analyze_candidate,candidate,paths,config,old).result()
   def fill():
    nonlocal cursor
    while len(pending)<workers*2 and cursor<len(queue) and not stopping:
     c=queue[cursor];cursor+=1
     if c['candidate_id'] in done or c['source_group'] in seen_groups:continue
     fs=[]
     for s in ('A','B'):
      pdb=c['pdb_'+s]
      if pdb not in downloads:downloads[pdb]=download_pool.submit(legacy.get_structure,pdb,cache,network)
      fs.append(downloads[pdb])
     pending.append((c,dispatch_pool.submit(dispatch,c,fs)))
   fill()
   while pending and len(state['pairs'])<target:
    c,future=pending.popleft()
    if c['source_group'] in seen_groups:
     future.cancel();fill();continue
    record={'candidate_id':c['candidate_id'],'source_group':c['source_group'],'pdb_A':c['pdb_A'],'pdb_B':c['pdb_B'],
     'acquisition_stratum':'cached' if all(c['pdb_'+s] in initial_cache for s in ('A','B')) else 'new_download'}
    try:result=future.result()
    except Exception as error:
     result={'status':'pipeline_error','reason':'parallel_execution_or_download_failure: '+str(error),'exception_type':type(error).__name__}
    if result.get('reached_sequence_check') and result.get('sequence_group_id') in seen:
     result={'status':'rejected','reason':'previously_used_exact_sequence','exception_type':'Reject'}
    event={'record':record}
    if result['status']=='accepted':
     pid=f'{prefix}_pair_{len(state["pairs"])+1:04d}';payload=acceptance_payload(c,result,pid,dataset)
     event['accepted']=payload;record.update(status='accepted',pair_id=pid)
     seen.add(result['sequence_group_id']);seen_groups.add(c['source_group'])
     print('ACCEPT',pid,c['pdb_A'],c['pdb_B'],flush=True)
    else:record.update(status=result['status'],reason=result['reason'],exception_type=result['exception_type'])
    event_count+=1;atomic_json(execution/'events'/f'event_{event_count:08d}.json',event)
    apply_event(state,event);done.add(c['candidate_id'])
    atomic_json(execution/'progress.json',{'audited_candidates':len(state['audit']),'accepted_pairs':len(state['pairs']),'committed_events':event_count,
     'queue_cursor':cursor,'queue_total':len(queue),'workers':workers,'updated_at_utc':stamp()})
    if time.monotonic()-last_checkpoint>60:
     checkpoint(dataset,state);last_checkpoint=time.monotonic()
    if len(state['audit'])%25==0:print('PROGRESS',len(state['audit']),'accepted',len(state['pairs']),flush=True)
    if record['status']=='pipeline_error':
     stopping=True
     for _,f in pending:f.cancel()
     raise RuntimeError('Parallel runtime error is not a scientific rejection: '+str(record))
    fill()
   stopping=True
   for _,f in pending:f.cancel()
  completed=True
 finally:
  summary=checkpoint(dataset,state);print(json.dumps(summary,ensure_ascii=False),flush=True)
  if completed:
   atomic_json(execution/'completion.json',{'completed_at_utc':stamp(),'successful_exit':True,
    'reason':'target_reached' if len(state['pairs'])>=target else 'candidate_pool_exhausted',
    'audited_candidates':len(state['audit']),'accepted_pairs':len(state['pairs']),'committed_events':event_count,
    'checkpoint_sha256':{relative:sha256(dataset/relative) for relative in STATE_FILES.values()}})

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--order',type=Path)
 p.add_argument('--freeze-order',action='store_true');p.add_argument('--validate',action='store_true');p.add_argument('--report',type=Path);p.add_argument('--validation-limit',type=int,default=4)
 p.add_argument('--workers',type=int,default=3);p.add_argument('--target',type=int,default=300);p.add_argument('--pair-prefix',default='r5');p.add_argument('--network',action='store_true')
 a=p.parse_args()
 if a.validate:
  if not a.report:raise ValueError('--report is required')
  validate_against(a.dataset,a.report,a.validation_limit)
 elif a.freeze_order:
  if not a.order:raise ValueError('--order is required')
  result=freeze_initial_order(a.dataset,a.order)
  print(json.dumps({'candidate_ids':len(result['candidate_ids']),'audit_rows_verified':result['audit_rows_verified'],'order_file':str(a.order)}))
 else:
  if not a.order:raise ValueError('--order is required')
  run(a.dataset,a.order,a.workers,a.pair_prefix,a.target,a.network)

if __name__=='__main__':main()
