"""Predeclared independent PDB candidate acquisition, without inherited pair lists.

Search clusters are a sampling frame, never proof of full sequence equality or
conformational change. Every downstream pair requires mmCIF geometry validation.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_OUT=ROOT/'review/release_completion_20261025/direct_candidates/acquisition_v3'
SEARCH='https://search.rcsb.org/rcsbsearch/v2/query'
GRAPHQL='https://data.rcsb.org/graphql'
SEED=20261025
GRAPHQL_QUERY='''query($ids: [String!]!) {
 polymer_entities(entity_ids: $ids) {
  rcsb_id
  entity_poly { pdbx_seq_one_letter_code_can pdbx_seq_one_letter_code rcsb_sample_sequence_length type }
  rcsb_polymer_entity_container_identifiers { entry_id entity_id asym_ids auth_asym_ids }
  polymer_entity_instances { rcsb_polymer_entity_instance_container_identifiers { asym_id auth_asym_id } }
  entry { rcsb_entry_info { resolution_combined } exptl { method } }
 }
}'''

def sha(body):return hashlib.sha256(body).hexdigest()
def stamp():return datetime.now(timezone.utc).isoformat()
def dump(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def read(path):return json.loads(path.read_text(encoding='utf8'))
def jsonl(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
def rank(value):return sha((str(SEED)+'|'+str(value)).encode())
def terminal(attribute,operator,value):
 return {'type':'terminal','service':'text','parameters':{'attribute':attribute,'operator':operator,'value':value}}
def make_query(group_limit=5000):
 return {'query':{'type':'group','logical_operator':'and','nodes':[
  terminal('entity_poly.rcsb_entity_polymer_type','exact_match','Protein'),
  terminal('entity_poly.rcsb_sample_sequence_length','range',{'from':50,'to':1200,'include_lower':True,'include_upper':True}),
  terminal('exptl.method','in',['X-RAY DIFFRACTION','ELECTRON MICROSCOPY']),
  terminal('rcsb_entry_info.resolution_combined','less_or_equal',3.0),
  terminal('rcsb_entry_info.structure_determination_methodology','exact_match','experimental')
 ]},'return_type':'polymer_entity','request_options':{
  'paginate':{'start':0,'rows':group_limit},'results_verbosity':'minimal',
  'group_by':{'aggregation_method':'sequence_identity','similarity_cutoff':100},
  'group_by_return_type':'groups','sort':[{'sort_by':'count','direction':'desc'}]}}

def frozen_request(url,payload,path,network):
 request_body=json.dumps(payload,separators=(',',':'),ensure_ascii=False).encode()
 request_path=path.with_suffix(path.suffix+'.request.json')
 if request_path.exists():
  if read(request_path)!=payload:raise ValueError('Request drift: '+str(path))
 else:dump(request_path,payload)
 source_path=path.with_suffix(path.suffix+'.source.json')
 if path.exists():
  if not source_path.exists() or read(source_path)['sha256']!=sha(path.read_bytes()):
   raise ValueError('Cache integrity failure: '+str(path))
  return read(path)
 if not network:raise FileNotFoundError('No frozen response; use --network: '+str(path))
 started=stamp();attempts=[]
 for attempt in range(3):
  try:
   req=urllib.request.Request(url,data=request_body,headers={'Content-Type':'application/json','User-Agent':'ProteinBenchmark-source-acquisition/1.0'})
   with urllib.request.urlopen(req,timeout=60) as response:body=response.read();resolved=response.url
   parsed=json.loads(body)
   if parsed.get('errors'):raise ValueError('GraphQL error: '+json.dumps(parsed['errors']))
   path.write_bytes(body)
   dump(source_path,{'url':url,'resolved_url':resolved,'method':'POST','request_sha256':sha(request_body),
    'request_file':request_path.name,'request_started_at_utc':started,'retrieved_at_utc':stamp(),
    'sha256':sha(body),'bytes':len(body),'prior_attempts':attempts})
   return parsed
  except (urllib.error.URLError,TimeoutError,ValueError) as error:
   error_body=error.read().decode('utf8','replace') if isinstance(error,urllib.error.HTTPError) else None
   attempts.append({'attempt':attempt+1,'error':str(error),'body':error_body,'at_utc':stamp()})
   dump(path.with_suffix(path.suffix+'.errors.json'),attempts)
   if isinstance(error,urllib.error.HTTPError) and error.code in (400,401,403,404):raise
   if isinstance(error,ValueError):raise
   if attempt==2:raise
   time.sleep(1+attempt)

def extract_groups(body):
 rows=[]
 for group in body.get('group_set',[]):
  members=group.get('result_set',[])
  ids=[m if isinstance(m,str) else m['identifier'] for m in members]
  ids=sorted(set(x.upper() for x in ids),key=rank)
  by_pdb={}
  for identifier in ids:by_pdb.setdefault(identifier.split('_')[0],identifier)
  rows.append({'source_group':str(group['identifier']),'all_entity_ids':ids,
   'distinct_pdb_entities':list(by_pdb.values()),'distinct_pdb_count':len(by_pdb),
   'seed_order':rank(group['identifier'])})
 return sorted(rows,key=lambda r:r['seed_order'])

def source_protein(entity):
 poly=entity.get('entity_poly') or {}
 sequence=''.join((poly.get('pdbx_seq_one_letter_code_can') or '').split()).upper()
 raw_sequence=''.join((poly.get('pdbx_seq_one_letter_code') or '').split()).upper()
 container=entity['rcsb_polymer_entity_container_identifiers']
 chains=[]
 for instance in entity.get('polymer_entity_instances') or []:
  ids=instance.get('rcsb_polymer_entity_instance_container_identifiers') or {}
  if ids.get('asym_id') and ids.get('auth_asym_id'):chains.append({'auth':ids['auth_asym_id'],'label':ids['asym_id']})
 return {'entity_id':entity['rcsb_id'].upper(),'pdb_id':container['entry_id'].upper(),
  'sequence':sequence,'raw_deposited_sequence':raw_sequence,'sequence_sha256':sha(sequence.encode()),
  'sequence_length':len(sequence),'chains':sorted(chains,key=lambda c:(c['auth'],c['label'])),
  'entry_metadata':entity.get('entry') or {}}

def make_candidates(groups,entities,chain_mapper,exposed_keys,protocol_sha):
 rows=[];excluded=[]
 for group in groups:
  proteins=[source_protein(entities[e]) for e in group['selected_entity_ids'] if e in entities]
  seq_groups=defaultdict(list)
  for protein in proteins:
   if not protein['sequence'] or not protein['raw_deposited_sequence'] or not protein['chains']:
    excluded.append({'source_group':group['source_group'],'entity_id':protein['entity_id'],'reason':'missing_sequence_or_chain_mapping'});continue
   if set(protein['sequence'])-set('ACDEFGHIKLMNPQRSTVWY'):
    excluded.append({'source_group':group['source_group'],'entity_id':protein['entity_id'],'reason':'ambiguous_or_nonstandard_canonical_sequence'});continue
   seq_groups[(protein['sequence'],protein['raw_deposited_sequence'])].append(protein)
  produced=0
  for sequence_key,members in sorted(seq_groups.items(),key=lambda kv:sha(kv[0][0].encode())):
   for a,b in itertools.combinations(sorted(members,key=lambda x:rank(x['entity_id'])),2):
    if a['pdb_id']==b['pdb_id']:continue
    ca=a['chains'][0];cb=b['chains'][0]
    ma=chain_mapper.get((a['pdb_id'],ca['auth']),{});mb=chain_mapper.get((b['pdb_id'],cb['auth']),{})
    ka={tuple(x) for x in ma.get('domain_keys',[])};kb={tuple(x) for x in mb.get('domain_keys',[])}
    overlap=bool((ka|kb)&exposed_keys);complete=bool(ka and kb)
    priority=0 if complete and not overlap else 1 if not complete else 2
    row={'source':'PDB_direct','source_group':group['source_group'],
     'pdb_A':a['pdb_id'],'pdb_B':b['pdb_id'],
     'reference_A':{'kind':'auth','chain':ca['auth'],'label_chain':ca['label']},
     'reference_B':{'kind':'auth','chain':cb['auth'],'label_chain':cb['label']},
     'entity_A':a['entity_id'],'entity_B':b['entity_id'],
     'sequence_group_id':a['sequence_sha256'],'sequence_length':a['sequence_length'],
     'canonical_entity_sequence_exact':True,'raw_entity_sequence_exact':True,
     'mmcif_full_sequence_verified':False,'geometry_validated':False,'formal_test_authorized':False,
     'official_ecod_domain_keys_A':sorted(ka),'official_ecod_domain_keys_B':sorted(kb),
     'official_ecod_overlaps_historical_exposed':overlap,'official_ecod_annotation_both_sides':complete,
     'acquisition_priority':priority,'protocol_sha256':protocol_sha,
     'selection_rule':'same full canonical and deposited entity sequence; first deterministic auth/label chain; seeded cross-PDB pairs',
     'downstream_required':['mmCIF full sequence/chemical identity','independent coordinate/geometry QA','changed and stable questions','all-source dependency/family graph split']}
    row['candidate_id']=sha(json.dumps({k:row[k] for k in ['source','source_group','pdb_A','pdb_B','reference_A','reference_B']},sort_keys=True).encode())
    rows.append(row);produced+=1
  if not produced:excluded.append({'source_group':group['source_group'],'reason':'no_exact_full_sequence_cross_PDB_pair_in_sampled_members'})
 by_group=defaultdict(list)
 for row in rows:by_group[(row['acquisition_priority'],row['source_group'])].append(row)
 for group_rows in by_group.values():group_rows.sort(key=lambda r:rank(r['candidate_id']))
 keys=sorted(by_group,key=lambda x:(x[0],rank(x[1])))
 ordered=[by_group[key][level] for level in range(max(map(len,by_group.values()),default=0)) for key in keys if len(by_group[key])>level]
 return ordered,excluded

def replay_acquisition(source,out):
 """Reconstruct candidate selection from frozen responses, entirely offline."""
 source=source.resolve();out=out.resolve()
 if out==source or out.is_relative_to(source):raise ValueError('Replay output must be outside frozen acquisition')
 if out.exists() and any(out.iterdir()):raise ValueError('Replay output must be fresh')
 lock=read(source/'acquisition.lock.json')
 for relative,expected in lock['files'].items():
  file=(source/relative).resolve()
  if not file.is_relative_to(source) or sha(file.read_bytes())!=expected:raise ValueError('Frozen acquisition integrity failure: '+relative)
 frozen=read(source/'protocol.json');protocol=frozen['protocol']
 historical=ROOT/'review/release_completion_20261025/split_reaudit/corrected_members.jsonl'
 domain_table=ROOT/'review/release_completion_20261025/split_reaudit/upstream/ecod.v295.2.domains.txt.gz'
 if sha(historical.read_bytes())!=protocol['historical_exposure_sha256'] or sha(domain_table.read_bytes())!=protocol['official_ecod_table_sha256']:
  raise ValueError('Frozen exposure/domain source drift')
 groups=[json.loads(x) for x in (source/'selected_groups.jsonl').read_text(encoding='utf8').splitlines() if x]
 entities={}
 for file in sorted((source/'metadata').glob('batch_*.json')):
  if file.name.endswith(('.request.json','.source.json','.errors.json')):continue
  for entity in read(file).get('data',{}).get('polymer_entities') or []:
   if entity:entities[entity['rcsb_id'].upper()]=entity
 from .release_domain_reaudit import official_chain_mapper
 mapping=official_chain_mapper({e.split('_')[0] for e in entities})
 exposed={tuple(k) for k in read(source/'domain_priority_input.json')['exposed_keys']}
 rows,excluded=make_candidates(groups,entities,mapping,exposed,sha((source/'protocol.json').read_bytes()))
 out.mkdir(parents=True,exist_ok=True)
 jsonl(out/'candidates.jsonl',rows);jsonl(out/'source_exclusions.jsonl',excluded)
 jsonl(out/'entities_sanitized.jsonl',[source_protein(entities[e]) for e in sorted(entities)])
 matches={name:sha((out/name).read_bytes())==sha((source/name).read_bytes()) for name in ('candidates.jsonl','source_exclusions.jsonl','entities_sanitized.jsonl')}
 dump(out/'replay_summary.json',{'source':source.as_posix(),'network_calls':0,'frozen_files_verified':len(lock['files']),
  'candidate_pairs':len(rows),'byte_equal':matches,'scope':'candidate/exclusion/entity exports reconstructed from locked search selection and entity responses'})
 if not all(matches.values()):raise ValueError('Candidate reconstruction differs from frozen output')
 print(json.dumps({'candidate_pairs':len(rows),'byte_equal':matches,'network_calls':0}))

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT_OUT);p.add_argument('--network',action='store_true')
 p.add_argument('--replay-from',type=Path)
 p.add_argument('--group-limit',type=int,default=5000);p.add_argument('--metadata-groups',type=int,default=2000)
 p.add_argument('--members-per-group',type=int,default=4);p.add_argument('--batch-size',type=int,default=100);p.add_argument('--workers',type=int,default=4)
 args=p.parse_args()
 if args.replay_from:
  if args.network:raise ValueError('Replay is offline only')
  replay_acquisition(args.replay_from,args.out);return
 out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
 if not 2<=args.group_limit<=5000 or not 2<=args.members_per_group<=12:raise ValueError('Out of declared bounds')
 query=make_query(args.group_limit)
 historical=ROOT/'review/release_completion_20261025/split_reaudit/corrected_members.jsonl'
 domain_table=ROOT/'review/release_completion_20261025/split_reaudit/upstream/ecod.v295.2.domains.txt.gz'
 protocol={'schema':'independent_rcsb_acquisition_v1','source':'PDB_direct','seed':SEED,
  'historical_exposure_sha256':sha(historical.read_bytes()),'official_ecod_table_sha256':sha(domain_table.read_bytes()),
  'search_query':query,'metadata_query':GRAPHQL_QUERY,'metadata_group_limit':args.metadata_groups,'members_per_group':args.members_per_group,
  'batch_size':args.batch_size,'sampling_frame':'first requested groups ordered by RCSB group size desc; within returned frame SHA256(seed|group_id) ordering',
  'group_eligibility':'at least two different PDB entries','group_priority':'official ECOD known-unexposed groups first, unknown second, exposed last',
  'member_selection':'SHA256(seed|entity_id), one entity per distinct PDB, first configured count; first lexicographic auth/label chain',
  'pair_eligibility':'canonical and raw full entity sequence exactly equal; no nonstandard canonical amino acids; all pairs among sampled members',
  'scientific_limit':'100% MMseqs cluster is not full-length identity proof; different entries are not proof of conformational change',
  'independence':'No ProMiSE or CryptoBench pair compilation read; historical exposed domain keys used only for conservative family priority',
  'model_results_used_for_selection':False,
  'required_next_stage':'full mmCIF identity/independent geometry QA and conservative global split; no test authorization granted here'}
 pp=out/'protocol.json'
 if pp.exists():
  if read(pp)['protocol']!=protocol:raise ValueError('Frozen protocol differs; use a new directory')
 else:dump(pp,{'frozen_at_utc':stamp(),'protocol':protocol})
 protocol_sha=sha(pp.read_bytes())
 body=frozen_request(SEARCH,query,out/'search_response.json',args.network)
 groups=extract_groups(body);eligible=[r for r in groups if r['distinct_pdb_count']>=2]
 jsonl(out/'all_groups.jsonl',groups)
 from .release_domain_reaudit import official_chain_mapper
 all_pdb={entity.split('_')[0] for r in eligible for entity in r['distinct_pdb_entities'][:args.members_per_group]}
 mapping=official_chain_mapper(all_pdb)
 members=[json.loads(x) for x in historical.read_text(encoding='utf8').splitlines() if x]
 exposed={tuple(k) for r in members if r['partition_exposed'] for k in r['domain_keys']}
 dump(out/'domain_priority_input.json',{'path':historical.relative_to(ROOT).as_posix(),'sha256':sha(historical.read_bytes()),
  'exposed_keys':sorted(exposed),'purpose':'prioritization only, no test authorization; exact global graph remains required'})
 by_pdb=defaultdict(set)
 for (pdb,chain),details in mapping.items():by_pdb[pdb].update(tuple(k) for k in details['domain_keys'])
 for group in eligible:
  selected=group['distinct_pdb_entities'][:args.members_per_group]
  keys=set().union(*(by_pdb[e.split('_')[0]] for e in selected))
  group['priority']=2 if keys&exposed else 0 if keys else 1
  group['selected_entity_ids']=selected
 selected_groups=sorted(eligible,key=lambda r:(r['priority'],r['seed_order']))[:args.metadata_groups]
 jsonl(out/'selected_groups.jsonl',selected_groups)
 ids=list(dict.fromkeys(entity for group in selected_groups for entity in group['selected_entity_ids']))
 batches=[ids[i:i+args.batch_size] for i in range(0,len(ids),args.batch_size)]
 entities={};failed=[]
 def get_batch(pair):
  index,batch=pair
  payload={'query':GRAPHQL_QUERY,'variables':{'ids':batch}}
  return index,frozen_request(GRAPHQL,payload,out/'metadata'/f'batch_{index:04d}.json',args.network)
 with ThreadPoolExecutor(max_workers=args.workers) as pool:
  futures={pool.submit(get_batch,(i,b)):i for i,b in enumerate(batches)}
  for future in as_completed(futures):
   index=futures[future]
   try:
    _,result=future.result()
    for entity in result.get('data',{}).get('polymer_entities') or []:
     if entity is not None:entities[entity['rcsb_id'].upper()]=entity
   except Exception as error:failed.append({'batch':index,'exception':type(error).__name__,'error':str(error)})
   dump(out/'progress.json',{'batches_completed':sum(f.done() for f in futures),'total_batches':len(batches),'entities':len(entities),'failed_batches':failed})
   print(json.dumps({'batch':index,'entities':len(entities),'failed_batches':len(failed)}),flush=True)
 rows,excluded=make_candidates(selected_groups,entities,mapping,exposed,protocol_sha)
 jsonl(out/'candidates.jsonl',rows);jsonl(out/'source_exclusions.jsonl',excluded)
 jsonl(out/'entities_sanitized.jsonl',[source_protein(entities[e]) for e in sorted(entities)])
 summary={'source':'PDB_direct','independent_source_protocol_sha256':protocol_sha,
  'search_groups_returned':len(groups),'groups_with_two_distinct_PDB':len(eligible),'metadata_groups_selected':len(selected_groups),
  'entities_requested':len(ids),'entities_retrieved':len(entities),'failed_batches':failed,
  'candidate_pairs':len(rows),'candidate_groups':len({r['source_group'] for r in rows}),
  'exact_entity_sequence_groups':len({r['sequence_group_id'] for r in rows}),
  'candidate_priority_counts':dict(Counter(r['acquisition_priority'] for r in rows)),
  'strict_geometry_qualified_pairs':0,'formal_test_authorized':False,
  'source_exclusion_reasons':dict(Counter(r['reason'] for r in excluded)),
  'status':'CANDIDATES_REQUIRE_FULL_MMCIF_AND_GEOMETRY_QA','public_uploads':0}
 dump(out/'summary.json',summary)
 lock={p.relative_to(out).as_posix():sha(p.read_bytes()) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('acquisition.lock.json','progress.json')}
 dump(out/'acquisition.lock.json',{'protocol_sha256':protocol_sha,'files':lock})
 print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
