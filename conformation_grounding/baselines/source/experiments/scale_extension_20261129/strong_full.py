"""Extend the frozen common contact panel to all 2,006 main-test questions."""
import argparse
from collections import defaultdict
from hashlib import sha256 as h256
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[2]
PREV=ROOT/'experiments/gap_closure_20261127'
sys.path.insert(0,str(PREV))
from conformation_grounding.io import dump,load,read_jsonl,sha256,write_jsonl
from evaluation.pocket_family_blind_20261115 import freeze
import strong_panel as scoring
import run_local_panel as local

EXP=Path(__file__).resolve().parent
REV=ROOT/'review/scale_extension_20261129'
OUT=REV/'strong'
PRIOR=ROOT/'review/gap_closure_20261127/strong'
PACK=OUT/'strong27full_20261129'
N_SHARDS=8


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    old_lock=load(PREV/'strong_protocol.json')
    for name,digest in old_lock['sources'].items():
        assert sha256(ROOT/name)==digest
    assert sha256(ROOT/'conformation_grounding/evaluate.py')==old_lock['scorer_sha256']
    allrows=[r for r in read_jsonl(scoring.CORE/'contact_requests.jsonl')
             if r['pool']=='main_heldout' and r['condition']=='coordinates' and r['protocol']=='single']
    gold={r['request_id']:r for r in read_jsonl(scoring.CORE/'contact_targets_evaluator_only.jsonl')
          if r['pool']=='main_heldout' and r['condition']=='coordinates' and r['protocol']=='single'}
    assert len(allrows)==len(gold)==4012
    groups={r['question_id']:(r['pair_id'],r['block_id']) for r in read_jsonl(scoring.BLOCKS)}
    old_public={r['request_id']:r for r in read_jsonl(PREV/'strong_requests.jsonl')}
    old_targets={r['request_id']:r for r in read_jsonl(PRIOR/'targets_private.jsonl')}
    assert len(old_public)==528
    rows=sorted(allrows,key=lambda r:(h256(('full-main-20261129|'+r['question_id']).encode()).hexdigest(),r['state']))
    targets=[];public=[]
    for r in rows:
        rid=r['request_id'];pair,block=groups[r['question_id']]
        assert r['prompt_sha256']==gold[rid]['prompt_sha256']==h256(r['prompt'].encode()).hexdigest()
        item={k:r[k] for k in ('request_id','question_id','state','prompt','prompt_sha256')}
        if rid in old_public:
            assert item==old_public[rid]
        public.append(item)
        targets.append(gold[rid]|dict(block_id=block,historical_anchor=old_targets.get(rid,{}).get('historical_anchor',False),
                                      previous_264_panel=rid in old_public))
    write_jsonl(EXP/'strong_requests.jsonl',public)
    write_jsonl(OUT/'targets_private.jsonl',targets)
    prior_run=PRIOR/'generated_gpt_oss_20b_sycl_b12757'
    attempts=sorted((prior_run/'attempts').glob('*.json'))
    assert len(attempts)==528
    previous={p.name:sha256(p) for p in attempts}
    old_config=load(prior_run/'configuration.json')
    frozen=dict(version='full-main-contact-20261129',questions=2006,states=4012,groups=132,pairs=223,
        previous_questions=264,new_questions=1742,new_states_per_model=3484,
        selection='Every remaining original main-test coordinate single-state request. No prediction-based selection or regeneration.',
        public_requests_sha256=sha256(EXP/'strong_requests.jsonl'),private_targets_sha256=sha256(OUT/'targets_private.jsonl'),
        source_protocol_sha256=sha256(PREV/'strong_protocol.json'),scorer_sha256=old_lock['scorer_sha256'],
        pair_scorer_sha256=sha256(Path(scoring.__file__)),local_runner_sha256=sha256(Path(local.__file__)),
        gpt_prior_configuration=old_config,gpt_prior_attempts=previous,
        gpt_precision='native MXFP4',qwen_precision='original BF16 on two V100 32GB per shard',
        max_generated_tokens=512,greedy=True,shards=N_SHARDS,
        failure_rule='Retain every archived response including blank final output and format errors. Only missing requests are new inference.',
        date_rule='Native templates follow the execution date; preserve the actual per-request input-token hash.',
        population='The original held-out benchmark, not newly blinded families.',
        bootstrap='Use the unchanged pair-then-conservative-group macro and paired group resampling; report count accuracy separately.')
    freeze(EXP/'strong_protocol.json',frozen)
    new_run=OUT/'generated_gpt_oss_20b_sycl_b12757'
    (new_run/'attempts').mkdir(parents=True,exist_ok=True)
    before=OUT/'gpt_previous_run';before.mkdir(exist_ok=True)
    for name in ('configuration.json','runtime.json','development_preflight.json','completion.json','responses.jsonl'):
        dest=before/name
        if dest.exists(): assert sha256(dest)==sha256(prior_run/name)
        else: shutil.copy2(prior_run/name,dest)
    for p in attempts:
        assert load(p)['prompt_sha256']==old_public[p.stem]['prompt_sha256']
        assert not load(p).get('transport_error')
        dest=new_run/'attempts'/p.name
        if dest.exists(): assert sha256(dest)==previous[p.name]
        else: shutil.copy2(p,dest)
    base=scoring.keyed(read_jsonl(scoring.BASE/'responses.jsonl'),'request_id')
    scoring.REV=OUT
    scoring.archive_score('qwen35_9b_archived',targets,[base[r['request_id']] for r in rows])
    archived=read_jsonl(scoring.ANCHOR/'responses.jsonl')
    scoring.archive_score('qwen35_27b_bf16_archived_anchor',
                          [r for r in targets if r['historical_anchor']],archived)
    archive=PRIOR/'received/pb28_strong27bf16_20614895_results.zip'
    assert sha256(archive)=='d5ed05426aa9490d76e1e44305db93e1435b7587663ca9f2a82b15ca00cc67ed'
    with ZipFile(archive) as z:
        archived += [json.loads(x) for x in z.read('runs/qwen35_27b_bf16_expanded/responses.jsonl').decode().splitlines()]
    assert len(archived)==len({r['request_id'] for r in archived})==528
    assert {r['request_id'] for r in archived}==set(old_public)
    write_jsonl(OUT/'qwen27_previous_responses.jsonl',archived)
    prior_stage=PRIOR/'strong27bf16_20261127'
    prior_spec=load(prior_stage/'packet.lock.json')
    PACK.mkdir(exist_ok=True)
    for name,digest in prior_spec['files'].items():
        if name=='requests.jsonl': continue
        source=prior_stage/name
        assert sha256(source)==digest
        dest=PACK/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists(): assert sha256(dest)==digest
        else: shutil.copy2(source,dest)
    remaining=[r for r in rows if r['request_id'] not in old_public]
    assert len(remaining)==3484
    write_jsonl(PACK/'requests.jsonl',remaining)
    qids=list(dict.fromkeys(r['question_id'] for r in remaining))
    buckets={qid:i%N_SHARDS for i,qid in enumerate(qids)}
    runs={}
    for i in range(N_SHARDS):
        selected=[r for r in remaining if buckets[r['question_id']]==i]
        runs[f'qwen35_27b_bf16_full_{i}']=dict(pool='main_heldout',conditions=['coordinates'],
            cohort=f'all_remaining_main_shard_{i}',request_ids=[r['request_id'] for r in selected],
            checkpoint_manifest='checkpoint_expected.json')
    files={name:sha256(PACK/name) for name in prior_spec['files']}
    packet=dict(prior_spec,source_plan_sha256=sha256(EXP/'strong_protocol.json'),runs=runs,files=files,
                archived_anchor_prompt_reuse=528,full_main_states=4012)
    freeze(PACK/'packet.lock.json',packet)
    with ZipFile(OUT/'strong27full_20261129.zip','w',ZIP_DEFLATED) as z:
        for name in list(files)+['packet.lock.json']:
            z.write(PACK/name,'strong27full_20261129/'+name)
    dump(OUT/'preparation.json',dict(prepared=True,prior_gpt_responses=528,prior_qwen27_responses=528,
        new_states_per_model=3484,shard_counts={n:len(v['request_ids']) for n,v in runs.items()},
        archive_sha256=sha256(OUT/'strong27full_20261129.zip'),archive_bytes=(OUT/'strong27full_20261129.zip').stat().st_size,
        no_evaluator_labels_in_remote_packet=True,protocol_sha256=sha256(EXP/'strong_protocol.json')))
    print(json.dumps(load(OUT/'preparation.json')),flush=True)


def score_gpt():
    frozen=load(EXP/'strong_protocol.json')
    run=OUT/'generated_gpt_oss_20b_sycl_b12757'
    for name,digest in frozen['gpt_prior_attempts'].items(): assert sha256(run/'attempts'/name)==digest
    assert load(run/'completion.json')['complete']
    records=read_jsonl(run/'responses.jsonl')
    assert len(records)==4012
    for r in records:
        if 'usage' in r: assert abs(r['usage']['prompt_tokens']-r['prompt_tokens_preflight'])<=1
    scoring.EXP=EXP;scoring.REV=OUT
    scoring.evaluate('gpt_oss_20b_sycl_full',run/'responses.jsonl')


def run_local():
    frozen=load(EXP/'strong_protocol.json')
    assert sha256(Path(local.__file__))==frozen['local_runner_sha256']
    local.EXP=EXP;local.REV=REV
    local.run(argparse.Namespace(panel='strong',model='gpt_oss_20b',backend='sycl',condition=None,gpu_layers=99))
    score_gpt()


def ingest_qwen(path):
    """Accept a complete eight-shard export without excluding failed answers."""
    from conformation_grounding.extension_runner_20261027 import cache_key
    packet=load(PACK/'packet.lock.json')
    requests={r['request_id']:r for r in read_jsonl(PACK/'requests.jsonl')}
    records=read_jsonl(OUT/'qwen27_previous_responses.jsonl')
    receipts=[]
    with ZipFile(path) as z:
        assert z.testzip() is None
        for name,run in packet['runs'].items():
            prefix='runs/'+name+'/'
            content=z.read(prefix+'responses.jsonl');config_bytes=z.read(prefix+'run_config.json')
            complete=json.loads(z.read(prefix+'completion.json'))
            config=json.loads(config_bytes)
            pre=json.loads(z.read(prefix+'preflight.json'));runtime=json.loads(z.read(prefix+'runtime.json'))
            assert complete['completed'] and complete['responses_sha256']==h256(content).hexdigest()
            assert complete['config_sha256']==h256(config_bytes).hexdigest()
            assert config['packet_lock_sha256']==sha256(PACK/'packet.lock.json')
            assert config['plan_lock_sha256']==sha256(EXP/'strong_protocol.json')
            assert config['revision']=='de6eeddefedce3f7f3eba945dabef2c6ec226023c215fe8f930f91a654410db1'
            assert config['max_input_tokens']==4096 and config['max_new_tokens']==512 and config['thinking'] is False
            assert config['selected_request_ids']==run['request_ids']
            assert runtime['backend']['dtype']=='torch.bfloat16' and runtime['checkpoint_verified']
            assert sorted(runtime['parameter_devices'])==['cuda:0','cuda:1']
            assert pre['no_truncation'] and pre['max_observed']<=4096
            assert {x['request_id'] for x in pre['token_lengths']}==set(run['request_ids'])
            fresh=[json.loads(line) for line in content.decode().splitlines()]
            assert len(fresh)==len(run['request_ids'])==complete['attempt_records']
            assert {r['request_id'] for r in fresh}==set(run['request_ids'])
            for row in fresh:
                req=requests[row['request_id']]
                assert row['prompt_sha256']==req['prompt_sha256']
                assert row['cache_identity_sha256']==cache_key(req,config)
            records.extend(fresh)
            receipts.append(dict(run=name,job=runtime['slurm_job_id'],count=len(fresh),
                responses_sha256=complete['responses_sha256'],max_input_tokens=pre['max_observed']))
    assert len(records)==len({r['request_id'] for r in records})==4012
    targets=read_jsonl(OUT/'targets_private.jsonl')
    assert {r['request_id'] for r in records}=={r['request_id'] for r in targets}
    dest=OUT/'qwen35_27b_bf16_full.responses.jsonl';write_jsonl(dest,records)
    scoring.REV=OUT
    scoring.archive_score('qwen35_27b_bf16_full',targets,records)
    dump(OUT/'qwen35_27b_bf16_full.ingest.json',dict(complete=True,records=len(records),old_records=528,
         new_records=3484,archive_sha256=sha256(path),shards=receipts,failed_answers_retained=True))
    print('QWEN_FULL_VERIFIED',len(records),flush=True)


def compare():
    names=['qwen35_9b_archived','qwen35_27b_bf16_full','gpt_oss_20b_sycl_full']
    scores={n:scoring.keyed(read_jsonl(OUT/(n+'.pair_scores.jsonl')),'question_id') for n in names}
    assert all(len(v)==2006 for v in scores.values())
    assert all(set(v)==set(scores[names[0]]) for v in scores.values())
    summaries={n:load(OUT/(n+'.summary.json')) for n in names}
    assert all(s['complete'] and s['missing_states']==0 for s in summaries.values())
    comparisons={}
    from itertools import combinations
    for a,b in combinations(names,2):
        diffs=[scores[a][qid]|dict(pair_delta=int(scores[a][qid]['pair_correct'])-int(scores[b][qid]['pair_correct']),
             evidence_delta=int(scores[a][qid]['evidence_pair_correct'])-int(scores[b][qid]['evidence_pair_correct'])) for qid in scores[a]]
        comparisons[a+' minus '+b]={k:scoring.metric(diffs,k) for k in ('pair_delta','evidence_delta')}
    dump(OUT/'full_common_comparison.json',dict(questions=2006,states_per_model=4012,complete_original_main_test=True,
        models=summaries,paired_group_bootstrap=comparisons,
        claim_scope='Three pinned model/configuration combinations on the original main holdout. These data do not establish a statement about every general-purpose model.',
        generation_failures_remain_in_denominator=True,scorer_sha256=sha256(Path(scoring.__file__))))
    print('FULL_COMMON_COMPARISON_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run-local','score-gpt','ingest-qwen','compare'])
    p.add_argument('--archive',type=Path)
    a=p.parse_args()
    if a.action=='ingest-qwen':
        if a.archive is None: p.error('--archive is required')
        ingest_qwen(a.archive)
    else: {'prepare':prepare,'run-local':run_local,'score-gpt':score_gpt,'compare':compare}[a.action]()
