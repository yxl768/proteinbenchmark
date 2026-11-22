"""Run a new, prescreened r6 queue through unchanged parallel science code."""
from __future__ import annotations
import argparse,ast,hashlib,shutil
from pathlib import Path
from . import release_parallel_expansion as parallel
from .io import ROOT,dump,load,read_jsonl,write_jsonl,sha256,stamp,fetch

BASE=ROOT/'review/release_completion_20261025'
DEFAULT_QUEUE=BASE/'direct_candidates/r6_candidates'
DEFAULT_DATASET=ROOT/'datasets/rcsb_release_r6_20261026'
HISTORY_ROOTS=(ROOT,ROOT/'datasets/expanded_v2',ROOT/'datasets/release_expansion_20261025',
               ROOT/'datasets/rcsb_release_20261025',ROOT/'datasets/rcsb_release_v3_20261025')


def contained(base,relative):
    path=(base/relative).resolve()
    if not path.is_relative_to(base.resolve()):raise ValueError('input_path_escape:'+str(relative))
    return path


def pin(inputs,path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT):raise ValueError('input_outside_workspace')
    relative=path.relative_to(ROOT).as_posix();digest=sha256(path)
    if relative in inputs and inputs[relative]!=digest:raise ValueError('input_changed_while_pinning:'+relative)
    inputs[relative]=digest
    return digest


def candidate_inputs(folder,inputs):
    folder=Path(folder).resolve();lock=load(folder/'candidates.lock.json')
    if not {'protocol.json','candidates.jsonl','summary.json'}<=set(lock['files']):
        raise ValueError('candidate_lock_missing_required_inputs')
    pin(inputs,folder/'candidates.lock.json')
    for relative,digest in lock['files'].items():
        path=contained(folder,relative)
        if pin(inputs,path)!=digest:raise ValueError('candidate_input_changed:'+relative)
    queue=read_jsonl(folder/'candidates.jsonl')
    if not queue or len({r['candidate_id'] for r in queue})!=len(queue):raise ValueError('empty_or_duplicate_candidate_queue')
    for row in queue:
        if row['source']!='PDB_direct':raise ValueError('unexpected_candidate_source')
        if len(row['candidate_id'])!=64:raise ValueError('invalid_candidate_id')
        int(row['candidate_id'],16)
        for state in ('A','B'):
            ref=row['reference_'+state]
            if ref['kind']!='auth' or not ref['chain'] or not ref['label_chain']:raise ValueError('incomplete_candidate_chain_reference')
    record=load(folder/'protocol.json');protocol=record.get('protocol',record)
    if protocol['seed']!=parallel.legacy.SEED:raise ValueError('scientific_sampling_seed_changed')
    target=protocol['target_new_pairs']
    if not isinstance(target,int) or isinstance(target,bool) or target<=0:raise ValueError('invalid_frozen_target')
    return queue,protocol


def historical_inputs(roots,inputs):
    sequences=set();sources=[];locks={}
    for root in roots:
        root=Path(root).resolve();manifest=root/'data_manifest/pilot_manifest.jsonl'
        digest=pin(inputs,manifest)
        if (root/'dataset.lock.json').exists():
            pin(inputs,root/'dataset.lock.json');locks[root]=load(root/'dataset.lock.json')['files']
            if locks[root].get('data_manifest/pilot_manifest.jsonl')!=digest:raise ValueError('historical_manifest_changed')
        rows=read_jsonl(manifest)
        for row in rows:
            group=row['sequence_group_id']
            if row.get('sequence') is not None and hashlib.sha256(row['sequence'].encode()).hexdigest()!=group:
                raise ValueError('historical_canonical_sequence_hash_mismatch')
            sequences.add(group)
        sources.append({'path':manifest.relative_to(ROOT).as_posix(),'sha256':digest,'pairs':len(rows)})
    return sequences,sources,locks


def verified_cache(queue,roots,locks,inputs):
    needed={row['pdb_'+state] for row in queue for state in ('A','B')};records={}
    for root in roots:
        root=Path(root).resolve()
        for pdb in sorted(needed-set(records)):
            raw=root/'structures/raw'/f'{pdb}.cif';meta=raw.with_suffix('.cif.source.json')
            if not raw.is_file() or not meta.is_file():continue
            raw=contained(root,raw.relative_to(root));meta=contained(root,meta.relative_to(root))
            raw_sha=pin(inputs,raw);meta_sha=pin(inputs,meta)
            if root in locks:
                for path,digest in ((raw,raw_sha),(meta,meta_sha)):
                    if locks[root].get(path.relative_to(root).as_posix())!=digest:raise ValueError('frozen_cache_source_changed:'+str(path))
            if load(meta)['sha256']!=raw_sha:raise ValueError('cache_source_hash_mismatch:'+pdb)
            records[pdb]={'path':raw.relative_to(ROOT).as_posix(),'sha256':raw_sha,
                'metadata_path':meta.relative_to(ROOT).as_posix(),'metadata_sha256':meta_sha}
    return records


def source_closure():
    pending=['release_r6_driver'];seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        path=ROOT/'conformation_grounding'/f'{name}.py'
        if not path.is_file():raise ValueError('missing_execution_module:'+name)
        seen.add(name)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf8'))):
            if isinstance(node,ast.ImportFrom) and node.level==1:
                pending.extend([node.module.split('.')[0]] if node.module else [alias.name.split('.')[0] for alias in node.names])
    return [ROOT/'conformation_grounding'/f'{name}.py' for name in sorted(seen)]


def initialize(folder=DEFAULT_QUEUE,dataset=DEFAULT_DATASET):
    if not __debug__:raise RuntimeError('r6 requires Python without -O')
    dataset=Path(dataset).resolve();folder=Path(folder).resolve()
    if not dataset.is_relative_to(ROOT/'datasets') or dataset.exists():raise ValueError('use_new_workspace_dataset')
    inputs={};queue,candidate_protocol=candidate_inputs(folder,inputs)
    old,history,locks=historical_inputs(HISTORY_ROOTS,inputs)
    cache=verified_cache(queue,HISTORY_ROOTS,locks,inputs)
    config_path=ROOT/'configs/pilot.json';pin(inputs,config_path);config=load(config_path)
    modules=source_closure()
    for source in modules:pin(inputs,source)
    dataset.mkdir(parents=True);execution=dataset/'parallel_execution'
    target=candidate_protocol['target_new_pairs']
    protocol={'source':'RCSB direct frozen prescreened r6 queue','source_sha256':sha256(folder/'candidates.jsonl'),
        'source_protocol_sha256':sha256(folder/'protocol.json'),'source_lock_sha256':sha256(folder/'candidates.lock.json'),
        'seed':parallel.legacy.SEED,'target_new_pairs':target,'pair_prefix':'r6','configuration':config,
        'candidate_order':'Exact frozen candidates.jsonl row order; never reorder by cache presence',
        'historical_manifests':history,'historical_exact_canonical_sequence_groups':len(old),
        'runtime_deduplication':'Actual canonical sequence SHA256 against old, expanded_v2, r3, r4, r5 and committed r6; parent commits in frozen order',
        'scope':'new geometry-only curation; unchanged analysis and quality rules; no models or reassignment of exposure',
        'license_scope':'PDB direct query and raw PDB CC0; owner new labels CC BY 4.0'}
    dump(dataset/'protocol.json',protocol)
    (dataset/'data_manifest').mkdir(exist_ok=True)
    shutil.copyfile(folder/'candidates.jsonl',dataset/'data_manifest/candidates.jsonl')
    if sha256(dataset/'data_manifest/candidates.jsonl')!=protocol['source_sha256']:raise ValueError('queue_copy_changed')
    for relative in parallel.STATE_FILES.values():write_jsonl(dataset/relative,[])
    dump(execution/'historical_sequences.json',sorted(old));dump(execution/'verified_cache.json',cache)
    dump(execution/'frozen_order.json',{'schema':'prescreened_r6_order_v1','source_queue_sha256':protocol['source_sha256'],
        'candidate_ids':[r['candidate_id'] for r in queue],'initial_cache_pdb_ids':sorted(cache),
        'basis':'Exact prescreened source rows; cache eligibility affects acquisition stratum only'})
    for source in modules:
        target_path=execution/'code_snapshot'/source.relative_to(ROOT);target_path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target_path)
        if sha256(target_path)!=inputs[source.relative_to(ROOT).as_posix()]:raise ValueError('execution_snapshot_copy_changed')
    shutil.copyfile(Path(parallel.__file__),execution/'executed_parallel_expansion.py')
    immutable=[dataset/'protocol.json',dataset/'data_manifest/candidates.jsonl',execution/'historical_sequences.json',
        execution/'verified_cache.json',execution/'frozen_order.json',execution/'executed_parallel_expansion.py']
    immutable.extend(p for p in (execution/'code_snapshot').rglob('*') if p.is_file())
    contract={'created_at_utc':stamp(),'schema':'r6_execution_contract_v1','target_new_pairs':target,'pair_prefix':'r6',
        'inputs':inputs,'files':{p.relative_to(dataset).as_posix():sha256(p) for p in immutable},
        'workers_do_not_download_or_commit':True,'scientific_implementation':'release_parallel_expansion.analyze_candidate unchanged'}
    dump(execution/'execution_contract.json',contract)
    verify_contract(dataset)
    parallel.checkpoint(dataset,{key:[] for key in parallel.STATE_FILES})
    return {'dataset':dataset.relative_to(ROOT).as_posix(),'target':target,'candidates':len(queue),
        'historical_sequences':len(old),'verified_cached_PDBs':len(cache),'contract_sha256':sha256(execution/'execution_contract.json')}


def verify_contract(dataset):
    contract=load(dataset/'parallel_execution/execution_contract.json')
    for relative,digest in contract['inputs'].items():
        if sha256(contained(ROOT,relative))!=digest:raise ValueError('execution_input_changed:'+relative)
    for relative,digest in contract['files'].items():
        if sha256(contained(dataset,relative))!=digest:raise ValueError('execution_contract_file_changed:'+relative)
    return contract


def validate_recovery(dataset,old):
    state,count=parallel.load_transaction_state(dataset)
    queue=read_jsonl(dataset/'data_manifest/candidates.jsonl');order={r['candidate_id']:i for i,r in enumerate(queue)}
    indices=[order[r['candidate_id']] for r in state['audit']]
    if indices!=sorted(set(indices)):raise ValueError('recovered_audit_not_unique_frozen_order')
    pairs=state['pairs'];groups=[p['sequence_group_id'] for p in pairs]
    if len(set(groups))!=len(groups) or set(groups)&set(old):raise ValueError('recovered_sequence_duplication')
    if len({p['source_group'] for p in pairs})!=len(pairs):raise ValueError('recovered_source_group_duplication')
    if [r['pair_id'] for r in state['audit'] if r['status']=='accepted']!=[p['pair_id'] for p in pairs]:raise ValueError('recovered_acceptance_mismatch')
    for i,pair in enumerate(pairs,1):
        if pair['pair_id']!=f'r6_pair_{i:04d}':raise ValueError('recovered_pair_id_order_changed')
        for label in ('A','B'):
            if sha256(contained(dataset,pair['raw_'+label]))!=pair['raw_sha256_'+label]:raise ValueError('committed_raw_changed')
    for path in sorted((dataset/'parallel_execution/events').glob('event_*.json')):
        payload=load(path).get('accepted')
        if payload and load(dataset/'mapping'/f'{payload["entry"]["pair_id"]}.json')!=payload['mapping']:
            raise ValueError('committed_mapping_changed')
    return state,count


def get_structure(dataset,pdb,records,network):
    target=dataset/'structures/raw'/f'{pdb}.cif';metadata=target.with_suffix('.cif.source.json')
    record=records.get(pdb)
    if target.exists() and metadata.exists():
        digest=sha256(target)
        if load(metadata)['sha256']!=digest or record and record['sha256']!=digest:raise ValueError('r6_local_cache_hash_mismatch')
        return target
    if record:
        source=contained(ROOT,record['path']);meta=contained(ROOT,record['metadata_path'])
        if sha256(source)!=record['sha256'] or sha256(meta)!=record['metadata_sha256']:raise ValueError('pinned_cache_changed')
        target.parent.mkdir(parents=True,exist_ok=True)
        for src,dest in ((source,target),(meta,metadata)):
            temporary=dest.with_name(dest.name+'.part');shutil.copyfile(src,temporary);temporary.replace(dest)
        if sha256(target)!=record['sha256'] or sha256(metadata)!=record['metadata_sha256']:raise ValueError('cache_copy_hash_mismatch')
        return target
    if not network:raise FileNotFoundError('not_in_local_cache')
    result=fetch(f'https://files.rcsb.org/download/{pdb}.cif',target)
    if sha256(result)!=load(metadata)['sha256']:raise ValueError('download_hash_mismatch')
    return result


def run(dataset=DEFAULT_DATASET,workers=3,network=False):
    if not __debug__:raise RuntimeError('r6 requires Python without -O')
    dataset=Path(dataset).resolve()
    if not dataset.is_relative_to(ROOT/'datasets') or (dataset/'dataset.lock.json').exists():raise ValueError('invalid_or_frozen_dataset')
    contract=verify_contract(dataset);execution=dataset/'parallel_execution'
    old=set(load(execution/'historical_sequences.json'));cache=load(execution/'verified_cache.json')
    validate_recovery(dataset,old)
    previous=(parallel.historical_sequences,parallel.legacy.cache_paths,parallel.legacy.get_structure,parallel.legacy.OUT)
    try:
        parallel.historical_sequences=lambda direct=True:set(old)
        parallel.legacy.cache_paths=lambda:{pdb:ROOT/record['path'] for pdb,record in cache.items()}
        parallel.legacy.get_structure=lambda pdb,cached,enabled:get_structure(dataset,pdb,cache,enabled)
        parallel.run(dataset,execution/'frozen_order.json',workers,'r6',contract['target_new_pairs'],network)
        verify_contract(dataset);state,count=validate_recovery(dataset,old)
        parallel.atomic_json(execution/'r6_driver_completion.json',{'created_at_utc':stamp(),'passed':True,
            'execution_contract_sha256':sha256(execution/'execution_contract.json'),
            'parallel_completion_sha256':sha256(execution/'completion.json'),'committed_events':count,
            'accepted_pairs':len(state['pairs']),'frozen_candidate_order_preserved':True,
            'r4_r5_historical_exact_sequences_excluded':True,'scientific_rules_unchanged':True,'model_runs':0})
    finally:
        parallel.historical_sequences,parallel.legacy.cache_paths,parallel.legacy.get_structure,parallel.legacy.OUT=previous


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',type=Path,default=DEFAULT_DATASET)
    parser.add_argument('--candidates',type=Path,default=DEFAULT_QUEUE);parser.add_argument('--initialize',action='store_true')
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--network',action='store_true')
    args=parser.parse_args()
    if args.initialize:print(initialize(args.candidates,args.dataset),flush=True)
    else:run(args.dataset,args.workers,args.network)
