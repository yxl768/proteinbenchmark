"""Rebuild the evidence table used by the dated AI data review."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import zipfile


def load(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def rows(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evidence(base):
    base=Path(base); selection=[]; strata=defaultdict(dict)
    contacts={r['pair_id']:r['source'] for r in load(base/'mapping/contact_states.json')}
    for dataset in load(base/'data_manifest/dataset_registry.json'):
        if 'rows' not in dataset:continue
        for item in rows(base/dataset['labels_path']):
            req=item['request'];target=item.get('target',req.get('target',{}));expected=target.get('expected',target)
            if not isinstance(expected,dict):expected={'answer':expected}
            label=expected.get('change',expected.get('more_open',expected.get('answer',req.get('answer'))))
            if label is None:label=expected.get('insufficient',expected.get('truth','unspecified'))
            task=req.get('task',dataset['id']);source=contacts.get(req.get('pair_id'),req.get('source_system',req.get('cohort',dataset['id'])))
            key=(dataset['id'],str(task),str(source),str(label))
            record=dict(dataset=dataset['id'],task=task,source=source,label=label,request_id=req['request_id'],
                question_id=req['question_id'],condition=req['condition'],label_key=item['label_key'],
                labels_path=dataset['labels_path'],labels_sha256=sha(base/dataset['labels_path']) if dataset['id'].startswith('pocket') else None,
                expected=expected if expected else {k:req[k] for k in ('answer','distance_angstrom','atom_pair') if k in req})
            strata[key][req['request_id']]=record
    for key,bucket in sorted(strata.items()):
        ordered=sorted(bucket.values(),key=lambda r:hashlib.sha256(('20261210|'+r['request_id']).encode()).hexdigest())
        selection.extend(ordered[:2])
    pilots=[]
    for dataset in ('pocket_ppt','pocket_prpp','bsa_six_groups','bsa_extension'):
        seen=set()
        for item in rows(base/f'labels_private/{dataset}.jsonl'):
            req=item['request']
            if req['condition']!='full_atoms' or req['question_id'] in seen:continue
            seen.add(req['question_id'])
            target=item.get('target',req.get('target',{}));target=target.get('expected',target)
            pilots.append(dict(dataset=dataset,question_id=req['question_id'],request_id=req['request_id'],
                pair=req.get('entry_ids',req.get('pair_id')),target=target,
                evidence_path=f'labels_private/{dataset}.jsonl'))
    quality=rows(base/'data_manifest/selection/distance_family_expansion_20261129/source_quality_audit.jsonl')
    exclusions=[dict(question_id=r['question_id'],cohort=r['cohort'],reasons=r['reasons'],
        source_states=r['states']) for r in quality if not r['quality_qualified']]
    disputed=[]
    with zipfile.ZipFile(base/'data_manifest/completion_sources_20261210.zip') as archive:
        for name in archive.namelist():
            if not name.endswith('pocket_screen.jsonl'):continue
            for r in (json.loads(s) for s in archive.read(name).decode('utf-8-sig').splitlines() if s.strip()):
                if 'checks' in r:
                    disputed.append(dict(member=name,site=r['candidate']['site_sampling_sha256'],pdb=r['pdb'],
                        checks=r['checks'],thresholds=r['thresholds'],classification=r['classification']))
    assert len(pilots)==9 and len(exclusions)==13 and len(disputed)==8
    return dict(strata=len(strata),sampled_requests=len(selection),sample=selection,
        pocket_and_BSA_cases=pilots,distance_quality_exclusions=exclusions,full_grid_rejections=disputed,
        sampling='SHA256(20261210|request_id), first two per dataset/task/source/label stratum; labels deduplicated by request ID',
        input_files={p:sha(base/p) for p in ('data_manifest/dataset_registry.json','data_manifest/completion_sources_20261210.zip',
            'mapping/contact_states.json','data_manifest/selection/distance_family_expansion_20261129/source_quality_audit.jsonl')})


def provenance(base):
    base=Path(base);folder=base/'configs/delivery_20261210/provenance_27b'
    expected=load(folder/'checkpoint_expected.json');preflight=load(folder/'modelscope_weights_verified.json')
    runtime=load(folder/'runtime.json');completion=load(folder/'completion.json');config=load(folder/'run_config.json')
    packet=load(folder/'packet.lock.json')
    assert sha(folder/'packet.lock.json')==config['packet_lock_sha256']
    expected_entry=packet['files']['checkpoint_expected.json']
    expected_digest=expected_entry['sha256'] if isinstance(expected_entry,dict) else expected_entry
    assert sha(folder/'checkpoint_expected.json')==expected_digest
    assert sha(folder/'checkpoint_expected.json')==preflight['checkpoint_manifest_sha256']
    assert preflight['complete'] and preflight['verified_files']==len(expected['files'])==23
    weights=runtime['backend']['weight_inventory']
    assert len(weights)==11 and all(expected['files'][w['name']]['bytes']==w['bytes'] for w in weights)
    matched=[name for name,digest in runtime['backend']['config_file_hashes'].items() if name in expected['files'] and expected['files'][name]['sha256']==digest]
    assert len(matched)==8
    assert sha(folder/'responses.jsonl')==completion['responses_sha256']
    assert sha(folder/'run_config.json')==completion['config_sha256']
    source=rows(folder/'responses.jsonl');assert len(source)==128
    published={r['response']['request_id']:r['response'] for r in rows(base/'results/responses/contact.jsonl') if r['model']=='Qwen3.5-27B BF16'}
    assert all(r==published[r['request_id']] for r in source)
    assert set(config['selected_request_ids'])=={r['request_id'] for r in source}
    from verify_9b_provenance import verify as verify_9b
    nine=verify_9b(base)
    return dict(qwen27b=dict(status='recovered_historical_preflight_chain',job=runtime['slurm_job_id'],
        answers=128,exact_original_answer_matches=128,verified_files=23,weight_shards=11,
        matching_runtime_config_hashes=matched,checkpoint_manifest_sha256=sha(folder/'checkpoint_expected.json'),
        files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}),
        qwen9b=nine)


def compute(base, output):
    result=evidence(base);history=provenance(base)
    for name,obj in [('ai_review_evidence.json',result),('historical_provenance.json',history)]:
        (Path(output)/name).write_bytes((json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))
    decision=load(Path(base)/'configs/delivery_20261210/ai_review_decisions.json')
    assert decision['reviewer_type']=='AI' and decision['human_signatures']==0
    assert sha(Path(output)/'ai_review_evidence.json')==decision['evidence_sha256']
    return dict(strata=result['strata'],sampled_requests=result['sampled_requests'],pocket_BSA_cases=9,
        distance_quality_exclusions=13,full_grid_rejections=8,qwen27b_recovered_answers=128,
        qwen9b_full_hash_recovered=True,qwen9b_recovered_answers=4012,qwen9b_provenance_checks=history['qwen9b']['checks_passed'])
