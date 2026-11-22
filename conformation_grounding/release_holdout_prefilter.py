"""Fixed r6 metadata-only acquisition and conservative exposure prescreen.

No model scores or geometry outcomes select the new frame. Prescreen success is
not heldout admission; final all-source component construction remains required.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import subprocess
from .io import ROOT, load, dump, read_jsonl, write_jsonl, sha256, stamp
from . import release_rcsb_candidates as source
from .release_domain_reaudit import official_chain_mapper
from .release_joint_split import fasta_records, qualifies_alignment

BASE=ROOT/'review/release_completion_20261025'
ACQ=BASE/'direct_candidates/acquisition_v3'
JOINT=BASE/'joint_split_v2'
BLOCK=BASE/'r6_exposure_blocklist'
DEFAULT=BASE/'direct_candidates/r6_candidates'
OLD_R5=ROOT/'datasets/rcsb_release_v3_20261025'
MMSEQS=ROOT/'resources/mmseqs2/18-8cc5c/mmseqs/bin/mmseqs.exe'
VERSION='8cc5ce367b5638c4306c2d7cfc652dd099a4643f'


def verify_files(directory, lockname):
    for rel,digest in load(directory/lockname)['files'].items():
        path=(directory/rel).resolve()
        if not path.is_relative_to(directory.resolve()) or sha256(path)!=digest:
            raise ValueError('Frozen input mismatch: '+str(path))


def frame_groups(groups, selected):
    used={g['source_group'] for g in selected}
    extra=[]
    for row in groups:
        if row['source_group'] in used or row['distinct_pdb_count']<2:continue
        row=dict(row);row['selected_entity_ids']=row['distinct_pdb_entities'][:4]
        extra.append(row)
    return sorted(extra,key=lambda r:r['seed_order'])


def ensure_protocol(out):
    inputs={str(p.relative_to(ROOT)).replace('\\','/'):sha256(p) for p in (
        ACQ/'acquisition.lock.json',ACQ/'search_response.json',ACQ/'all_groups.jsonl',
        ACQ/'selected_groups.jsonl',ACQ/'entities_sanitized.jsonl',ACQ/'candidates.jsonl',
        JOINT/'joint.lock.json',JOINT/'members.jsonl',JOINT/'all_sequences.fasta',
        BLOCK/'blocklist.lock.json',BLOCK/'blocklist.json',BLOCK/'blocked_sequences.fasta',
        OLD_R5/'dataset.lock.json',OLD_R5/'data_manifest/audit.jsonl',
        BASE/'split_reaudit/upstream/ecod.v295.2.domains.txt.gz',
        BASE/'split_reaudit/upstream/ecod.v295.2.hierarchy.txt.gz')}
    protocol={'schema':'r6_exposure_prescreen_v1','seed':source.SEED,'target_new_pairs':75,
        'input_sha256':inputs,'source_frame_A':'Unassessed acquisition_v3 pairs, excluding all already selected source groups and actual canonical sequences across joint_v2',
        'source_frame_B':'All remaining groups in the same frozen 5000-group RCSB response not selected for acquisition_v3 metadata; first 4 distinct-PDB entities under the original seed rule',
        'entity_rule':'Exact canonical and raw deposited entity sequence; original first lexicographic auth/label chain; full mmCIF chemistry remains mandatory',
        'domain_rule':'Require both exact author chains annotated by official ECOD v295.2-r1; exclude exact same-version blocked keys, same-identifier different-version uncertainty, blocked PDB/source groups; unknown is a recorded reserve exclusion',
        'sequence_block_rule':'Direct MMseqs hit to any sequence of the frozen exposed/development component closure; identity>=0.30 and both coverages>=0.80 OR identity>=0.40 and alignment>=80; evalue<=0.001',
        'heldout_rule':'Existing heldout sequences and domains are never exposure blockers. Shared-domain or MMseqs-related candidates remain eligible but rank after candidates without such known links.',
        'order_rule':'Novel-domain-and-sequence tier first; within each tier SHA256(seed|source_group) round-robin, candidate order SHA256(seed|candidate_id); no cache reordering',
        'MMseqs_version':VERSION,'threads':4,'metadata_batch_size':100,'metadata_workers':4,
        'metadata_query':source.GRAPHQL_QUERY,'geometry_and_quality_rules':'unchanged release_contact_expansion + release_parallel_expansion; changed and stable qualified labels required',
        'stopping_rule':'75 geometry-qualified distinct exact sequences, or complete fixed candidate queue exhaustion; no threshold relaxation',
        'model_results_used':False,'formal_test_authorized':False,
        'limitations':'Prescreen only; indirect bridges introduced by new selected candidates, other domain databases and unknown pretraining exposure still require final joint audit.'}
    p=out/'protocol.json'
    if p.exists():
        if load(p)['protocol']!=protocol:raise ValueError('r6 prescreen input/protocol drift')
    else:
        out.mkdir(parents=True,exist_ok=True);dump(p,{'frozen_at_utc':stamp(),'protocol':protocol})
    return protocol


def acquire(out,network):
    ensure_protocol(out);verify_files(ACQ,'acquisition.lock.json');verify_files(BLOCK,'blocklist.lock.json')
    groups=frame_groups(read_jsonl(ACQ/'all_groups.jsonl'),read_jsonl(ACQ/'selected_groups.jsonl'))
    write_jsonl(out/'extra_groups.jsonl',groups)
    ids=list(dict.fromkeys(e for g in groups for e in g['selected_entity_ids']))
    batches=[ids[i:i+100] for i in range(0,len(ids),100)]
    entities={}
    def get(item):
        i,batch=item
        return source.frozen_request(source.GRAPHQL,{'query':source.GRAPHQL_QUERY,'variables':{'ids':batch}},out/'metadata'/f'batch_{i:04d}.json',network)
    (out/'metadata').mkdir(exist_ok=True)
    failures=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(get,item):item[0] for item in enumerate(batches)}
        for future in as_completed(futures):
            try:
                for entity in future.result().get('data',{}).get('polymer_entities') or []:
                    if entity:entities[entity['rcsb_id'].upper()]=entity
            except Exception as error:failures.append({'batch':futures[future],'type':type(error).__name__,'error':str(error)})
            dump(out/'acquisition_progress.json',{'completed_batches':sum(f.done() for f in futures),'total_batches':len(batches),'entities':len(entities),'failures':failures})
            print('METADATA',sum(f.done() for f in futures),len(batches),'entities',len(entities),'errors',len(failures),flush=True)
    if failures:raise RuntimeError('Metadata acquisition failed; resume exact requests, never treat runtime errors as biological exclusion')
    missing=sorted(set(ids)-set(entities))
    if missing:raise ValueError('Missing entities in successful metadata responses: '+str(missing))
    mapping=official_chain_mapper({e.split('_')[0] for e in ids})
    blocked={tuple(k) for k in load(BLOCK/'blocklist.json')['domain_keys']}
    rows,excluded=source.make_candidates(groups,entities,mapping,blocked,sha256(out/'protocol.json'))
    write_jsonl(out/'extra_candidates.jsonl',rows);write_jsonl(out/'extra_source_exclusions.jsonl',excluded)
    write_jsonl(out/'extra_entities.jsonl',[source.source_protein(entities[e]) for e in sorted(entities)])
    dump(out/'acquisition_summary.json',{'groups':len(groups),'entities':len(entities),'candidate_pairs':len(rows),'unique_sequences':len({r['sequence_group_id'] for r in rows}),'failed_batches':0})
    names=['protocol.json','extra_groups.jsonl','extra_candidates.jsonl','extra_source_exclusions.jsonl','extra_entities.jsonl','acquisition_summary.json']
    names += [p.relative_to(out).as_posix() for p in sorted((out/'metadata').glob('*')) if p.is_file()]
    dump(out/'acquisition.lock.json',{'files':{n:sha256(out/n) for n in names},'code_sha256':sha256(Path(__file__))})


def metadata_decision(row,entities,selected_sequences,selected_groups,audited,block):
    reasons=[];sid=row['sequence_group_id']
    if row['candidate_id'] in audited:reasons.append('already_geometry_audited_in_r5')
    if sid in selected_sequences:reasons.append('actual_exact_sequence_already_selected')
    if 'PDB_direct:'+row['source_group'] in selected_groups:reasons.append('source_group_already_selected')
    if 'PDB_direct:'+row['source_group'] in set(block['source_groups']):reasons.append('exposed_component_source_group')
    if {row['pdb_A'],row['pdb_B']}&set(block['PDB_ids']):reasons.append('exposed_component_PDB')
    a,b=(entities[row['entity_'+s]] for s in ('A','B'))
    if a['sequence']!=b['sequence'] or a['raw_deposited_sequence']!=b['raw_deposited_sequence']:
        raise ValueError('Acquisition full entity sequence inconsistency')
    if hashlib.sha256(a['sequence'].encode()).hexdigest()!=sid:raise ValueError('Entity sequence fingerprint mismatch')
    ka={tuple(k) for k in row['official_ecod_domain_keys_A']};kb={tuple(k) for k in row['official_ecod_domain_keys_B']}
    if not ka or not kb:reasons.append('unknown_official_domain_reserve')
    blocked={tuple(k) for k in block['domain_keys']};allkeys=ka|kb
    if allkeys&blocked:reasons.append('exposed_component_same_version_domain')
    for key in allkeys:
        if any(k[0]==key[0] and k[2]==key[2] and k[1]!=key[1] for k in blocked):
            reasons.append('unresolved_domain_version_exposure');break
    return sorted(set(reasons)),a['sequence'],allkeys


def prepare(out):
    ensure_protocol(out);verify_files(out,'acquisition.lock.json');verify_files(BLOCK,'blocklist.lock.json')
    members=read_jsonl(JOINT/'members.jsonl');block=load(BLOCK/'blocklist.json')
    selected_sequences={s for r in members for s in r['sequence_group_ids']}
    selected_groups={s for r in members for s in r['source_groups']}
    heldout_keys={tuple(k) for r in members if r['recommended_partition']=='heldout_candidate_not_authorized' for k in r['domain_keys']}
    audited={r['candidate_id'] for r in read_jsonl(OLD_R5/'data_manifest/audit.jsonl')}
    entities={r['entity_id']:r for p in (ACQ/'entities_sanitized.jsonl',out/'extra_entities.jsonl') for r in read_jsonl(p)}
    rows=read_jsonl(ACQ/'candidates.jsonl')+read_jsonl(out/'extra_candidates.jsonl')
    if len(rows)!=len({r['candidate_id'] for r in rows}):raise ValueError('Source frames overlap candidate IDs')
    decisions=[];eligible=[];seqs={}
    for row in rows:
        reasons,seq,keys=metadata_decision(row,entities,selected_sequences,selected_groups,audited,block)
        rec={'candidate_id':row['candidate_id'],'source_group':row['source_group'],'sequence_group_id':row['sequence_group_id'],
            'reasons':reasons,'status':'excluded_metadata' if reasons else 'pending_sequence_prescreen',
            'shares_domain_with_current_heldout':bool(keys&heldout_keys)}
        decisions.append(rec)
        if not reasons:eligible.append(row);seqs[row['sequence_group_id']]=seq
    write_jsonl(out/'metadata_decisions.jsonl',decisions);write_jsonl(out/'metadata_eligible.jsonl',eligible)
    historical=fasta_records(JOINT/'all_sequences.fasta');targets={**historical,**seqs}
    for name,records in [('queries.fasta',seqs),('targets.fasta',targets)]:
        (out/name).write_text(''.join(f'>{key}\n{seq}\n' for key,seq in sorted(records.items())),encoding='ascii')
    dump(out/'prepare_summary.json',{'metadata_rows':len(rows),'eligible_pairs':len(eligible),'unique_query_sequences':len(seqs),
        'target_sequences_including_self_controls':len(targets),'excluded_reason_counts':dict(Counter(x for r in decisions for x in r['reasons']))})
    names=('metadata_decisions.jsonl','metadata_eligible.jsonl','queries.fasta','targets.fasta','prepare_summary.json')
    dump(out/'prepare.lock.json',{'files':{n:sha256(out/n) for n in names},'code_sha256':sha256(Path(__file__))})


def align(out):
    ensure_protocol(out);verify_files(out,'prepare.lock.json')
    if (out/'alignment.lock.json').exists():raise ValueError('Alignment already frozen')
    version=subprocess.check_output([str(MMSEQS),'version'],text=True).strip()
    if version!=VERSION:raise ValueError('MMseqs binary version mismatch')
    cmd=[str(MMSEQS),'easy-search',str(out/'queries.fasta'),str(out/'targets.fasta'),str(out/'alignment.tsv'),str(out/'mmseqs_work'),
        '--min-seq-id','0.3','-s','7.5','-e','0.001','-c','0','--max-seqs','100000','--threads','4',
        '--format-output','query,target,pident,alnlen,qcov,tcov,qlen,tlen,evalue']
    with (out/'mmseqs.log').open('w',encoding='utf8') as log:subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
    dump(out/'alignment.json',{'command':cmd,'version':version,'binary_sha256':sha256(MMSEQS),'model_calls':0})
    dump(out/'alignment.lock.json',{'files':{n:sha256(out/n) for n in ('alignment.tsv','mmseqs.log','alignment.json')},'code_sha256':sha256(Path(__file__))})


def rank_candidates(rows,priorities):
    groups=defaultdict(list)
    for row in rows:groups[(priorities[row['candidate_id']],row['source_group'])].append(row)
    for sub in groups.values():sub.sort(key=lambda r:source.rank(r['candidate_id']))
    result=[]
    for tier in sorted({key[0] for key in groups}):
        keys=sorted([key for key in groups if key[0]==tier],key=lambda key:source.rank(key[1]))
        result.extend(groups[key][level] for level in range(max((len(groups[k]) for k in keys),default=0)) for key in keys if level<len(groups[key]))
    return result


def finalize(out):
    ensure_protocol(out);verify_files(out,'prepare.lock.json');verify_files(out,'alignment.lock.json')
    block=load(BLOCK/'blocklist.json');blocked=set(block['sequence_sha256'])
    heldout={s for r in read_jsonl(JOINT/'members.jsonl') if r['recommended_partition']=='heldout_candidate_not_authorized' for s in r['sequence_group_ids']}
    hits=[];blocked_queries=set();heldout_related=set();self_hits=set()
    for line in (out/'alignment.tsv').read_text().splitlines():
        a,b,pid,length,qcov,tcov,qlen,tlen,evalue=line.split('\t')
        if a==b:self_hits.add(a);continue
        pid=float(pid)/100;length=int(length);qcov=float(qcov);tcov=float(tcov);evalue=float(evalue)
        if evalue>.001 or not qualifies_alignment(pid,length,qcov,tcov):continue
        if b in blocked:blocked_queries.add(a)
        if b in heldout:heldout_related.add(a)
        if b in blocked or b in heldout:
            hits.append({'query':a,'target':b,'identity':pid,'alignment_length':length,'qcov':qcov,'tcov':tcov,'evalue':evalue,
                'exposure_blocker':b in blocked,'heldout_similarity_priority_only':b in heldout})
    expected=set(fasta_records(out/'queries.fasta'))
    if not expected<=self_hits:raise ValueError('Missing MMseqs self-positive controls')
    decisions=read_jsonl(out/'metadata_decisions.jsonl');by_id={r['candidate_id']:r for r in decisions}
    rows=[];priorities={}
    for row in read_jsonl(out/'metadata_eligible.jsonl'):
        rec=by_id[row['candidate_id']];sid=row['sequence_group_id']
        if sid in blocked_queries:rec['status']='excluded_sequence';rec['reasons'].append('MMseqs_exposed_component_hit');continue
        rec['status']='eligible_for_full_geometry';rec['shares_sequence_homology_with_current_heldout']=sid in heldout_related
        tier=int(rec['shares_domain_with_current_heldout'] or sid in heldout_related)
        rec['queue_priority_tier']=tier;priorities[row['candidate_id']]=tier;rows.append(row)
    rows=rank_candidates(rows,priorities)
    write_jsonl(out/'candidates.jsonl',rows);write_jsonl(out/'selection_decisions.jsonl',decisions);write_jsonl(out/'sequence_hit_evidence.jsonl',hits)
    dump(out/'summary.json',{'source':'PDB_direct_independent_two_fixed_frames','candidate_pairs':len(rows),
        'sequence_groups':len({r['sequence_group_id'] for r in rows}),'source_groups':len({r['source_group'] for r in rows}),
        'candidate_tiers':dict(Counter(priorities[r['candidate_id']] for r in rows)),
        'sequence_queries':len(expected),'self_controls_verified':len(expected),'blocked_query_sequences':len(blocked_queries),
        'decision_status_counts':dict(Counter(r['status'] for r in decisions)),
        'exclusion_reason_counts':dict(Counter(x for r in decisions for x in r['reasons'])),
        'target_new_pairs':75,'final_joint_graph_required':True,'model_calls':0,'formal_test_authorized':False})
    names=('protocol.json','acquisition.lock.json','prepare.lock.json','alignment.lock.json','candidates.jsonl','selection_decisions.jsonl','sequence_hit_evidence.jsonl','summary.json')
    dump(out/'candidates.lock.json',{'files':{n:sha256(out/n) for n in names},'input_candidate_sha256':sha256(out/'candidates.jsonl'),'code_sha256':sha256(Path(__file__))})
    print(load(out/'summary.json'))


def main():
    if not __debug__:raise SystemExit('Prescreen requires Python without -O')
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--acquire',action='store_true');p.add_argument('--prepare',action='store_true');p.add_argument('--align',action='store_true');p.add_argument('--finalize',action='store_true');p.add_argument('--network',action='store_true')
    args=p.parse_args();out=args.out.resolve()
    if not out.is_relative_to(BASE):raise ValueError('Output outside release review workspace')
    if (out/'candidates.lock.json').exists():raise ValueError('Candidate queue already frozen')
    if sum((args.acquire,args.prepare,args.align,args.finalize))!=1:raise ValueError('Choose exactly one stage')
    if args.acquire:acquire(out,args.network)
    elif args.prepare:prepare(out)
    elif args.align:align(out)
    else:finalize(out)


if __name__=='__main__':main()
