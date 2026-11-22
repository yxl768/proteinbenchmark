"""Freeze matched 27B/Fold2Reason/agent runs for every new seven-question condition."""
import base64
import hashlib
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from transformers import AutoTokenizer

from conformation_grounding.io import ROOT, load, dump, read_jsonl, sha256
from evaluation.native_family_packet_20261115 import freeze
from evaluation.aperture_followup_packet_20261117 import oracle
from evaluation.aperture_followup_tools_20261117 import AGENT_INSTRUCTION, centroid_distance
from evaluation.score_remaining_qa_20261113 import score_row

NAME = 'aperture_matched_extension_20261118'
EXP = ROOT / 'experiments' / NAME
OUT = ROOT / 'review' / NAME
PARENT = ROOT / 'experiments/cryptobank_aperture_qa_20261118'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def build():
    original = read_jsonl(PARENT / 'requests.jsonl')
    truth = {r['request_id']: r for r in read_jsonl(PARENT / 'targets_private.jsonl')}
    previous_archive = ROOT / 'review/cryptobank_aperture_20261118/received/ca18_results.zip'
    assert sha256(previous_archive) == '94a566898c8412c9af893364777bbba00520ea726d2c3f7d39a6cb1a492635bf'
    with ZipFile(previous_archive) as z:
        previous = {r['request_id']: r for n in z.namelist()
                    if '/responses/' in n and n.endswith('.json') for r in [json.loads(z.read(n))]}
    assert len(original) == len(truth) == len(previous) == 77
    base = ROOT / 'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'
    strong = ROOT / 'deliverables/strong_evaluation_20261027/checkpoint_expected.json'
    assets = ROOT / 'resources/qwen35_27b_20261027'
    for n in ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja']:
        assert sha256(assets / n) == load(base)['files'][n]['sha256'] == load(strong)['files'][n]['sha256']
    tok = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    def ids(messages):
        return tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    def user(text):
        return dict(role='user', content=[dict(type='text', text=text)])
    reqs, targets, preflight, histories = [], [], [], []
    for arm in ['fold2reason', 'qwen27b', 'qwen9b_agent']:
        for r in original:
            if arm == 'qwen9b_agent' and r['condition'] != 'paired':
                continue
            rid = digest(NAME + '|' + arm + '|' + r['question_id'] + '|' + r['condition'])[:24]
            req = dict(r, request_id=rid, arm=arm, source_request_id=r['request_id'])
            target = dict(truth[r['request_id']], request_id=rid, arm=arm, source_request_id=r['request_id'])
            parent_ids = ids([user(r['prompt'])])
            assert digest(json.dumps(parent_ids)) == previous[r['request_id']]['input_ids_sha256'] == r['expected_input_ids_sha256']
            answer = json.dumps(oracle(target), separators=(',', ':'))
            assert score_row(req, target, dict(raw_response=answer, output_tokens=1))['complete_answer_correct']
            input_ids = ids([user((AGENT_INSTRUCTION if arm == 'qwen9b_agent' else '') + r['prompt'])])
            oracle_tokens = len(tok.encode(answer, add_special_tokens=False))
            assert len(input_ids) + 512 <= 4096 and oracle_tokens + 1 <= 512
            if arm == 'qwen9b_agent':
                req.pop('expected_input_ids_sha256')
                data = json.loads(r['prompt'].split('Data: ', 1)[1])
                messages = [user(AGENT_INSTRUCTION + r['prompt'])]
                lengths = [len(ids(messages))]
                for state in ['A', 'B', 'A']:
                    messages += [dict(role='assistant', content=json.dumps(dict(tool='centroid_distance', state=state), separators=(',', ':'))),
                                 user(json.dumps(dict(tool_result=centroid_distance(data, state)), separators=(',', ':')))]
                    lengths.append(len(ids(messages)))
                assert max(lengths) + 512 <= 4096
                histories.append(dict(request_id=rid, canonical_three_call_input_lengths=lengths))
            reqs.append(req)
            targets.append(target)
            preflight.append(dict(request_id=rid, input_tokens=len(input_ids), oracle_tokens=oracle_tokens,
                                  initial_input_ids_sha256=digest(json.dumps(input_ids))))
    assert len(reqs) == len({r['request_id'] for r in reqs}) == 161
    # Preserve original 9B batch membership and within-batch order exactly.
    order = sorted(original, key=lambda r: (r['task'], previous[r['request_id']]['input_tokens'], r['request_id']))
    batches = [order[i:i + 8] for i in range(0, len(order), 8)]
    plans = []
    for arm in ['fold2reason', 'qwen27b']:
        lookup = {r['source_request_id']: r['request_id'] for r in reqs if r['arm'] == arm}
        for shard in range(3):
            plans.append(dict(model='27b' if arm == 'qwen27b' else arm, mode='direct',
                request_ids=[lookup[r['request_id']] for i, batch in enumerate(batches) if i % 3 == shard for r in batch]))
    plans.append(dict(model='9b', mode='agent', request_ids=[r['request_id'] for r in reqs if r['arm'] == 'qwen9b_agent']))
    assert sorted(x for plan in plans for x in plan['request_ids']) == sorted(r['request_id'] for r in reqs)
    freeze(EXP / 'requests.jsonl', reqs, True)
    freeze(EXP / 'targets_private.jsonl', targets, True)
    freeze(EXP / 'plan.json', plans)
    proto = dict(name=NAME, questions=7, groups=4, requests=161, arms={'fold2reason':77,'qwen27b':77,'qwen9b_agent':7},
        stage='Declared after 9B scoring; exploratory matched extension on all seven questions, no selective question dropping or new blind-test claim.',
        parent_requests_sha256=sha256(PARENT / 'requests.jsonl'), parent_archive_sha256=sha256(previous_archive),
        targets_sha256=sha256(EXP / 'targets_private.jsonl'),
        scorer_sha256=sha256(ROOT / 'evaluation/score_remaining_qa_20261113.py'),
        direct_prompts='Byte-identical to the existing 77 requests; same original sorted batches of eight and last five; split whole batches modulo three.',
        conditions=load(PARENT / 'protocol.json')['conditions'],
        agent='Same frozen instruction and geometry tool as prior eight-question agent. Up to three model-selected tool calls and four generations, no answer repairs or hidden labels.',
        max_new_tokens=512, max_input_tokens=4096, batch=8, dtype='float32', device='cpu', do_sample=False,
        seed=20261117, threads=32, base_model='Qwen/Qwen3.5-9B', base_revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        strong_model='Qwen/Qwen3.5-27B', strong_revision='fc05daec18b0a78c049392ed2e771dde82bdf654',
        adapter='Existing seed20260729 Fold2Reason, unchanged 248 FP32 BA hooks; no training.',
        raw_original_9B_threads=24, hardware_note='Additional models use 32 allocated CPU threads, recorded separately from the original 24-thread 9B run; no FLOPs-matching claim.',
        freecpuQ_only=True, max_concurrent=3, array_tasks=7, time_hours_per_task=6,
        output_repair=False, labels_in_packet=False, training=False)
    freeze(EXP / 'protocol.json', proto)
    parent_runner = ROOT / 'cluster/aperture_followup_cpu_20261117.py'
    code = parent_runner.read_text('utf8').replace("NAME='pb_ap_followup_20261117'", "NAME='pb_ap_matched_20261118'")
    code = code.replace("'--array=0-7%3'", "'--array=0-6%3'")
    assert code != parent_runner.read_text('utf8')
    compile(code, 'runner.py', 'exec')
    runner = OUT / 'runner.py'
    OUT.mkdir(parents=True, exist_ok=True)
    if runner.exists():
        assert runner.read_text('utf8') == code
    else:
        runner.write_text(code, encoding='utf8', newline='\n')
    files = {'runner.py':runner, 'adapter_loader.py':ROOT/'cluster/original_tasks_20261110.py',
        'geometry_tools.py':ROOT/'evaluation/aperture_followup_tools_20261117.py', 'base.lock.json':base, 'strong.lock.json':strong}
    for n in ['requests.jsonl','plan.json','protocol.json']:
        files[n] = EXP/n
    parent_lock = load(ROOT/'experiments/aperture_followup_20261117/packet.lock.json')
    freeze(EXP/'packet.lock.json', dict(files={n:sha256(p) for n,p in files.items()},
        adapter_weights_sha256=parent_lock['adapter_weights_sha256'],
        adapter_config_sha256=parent_lock['adapter_config_sha256'], evaluator_labels_in_packet=False))
    files['packet.lock.json'] = EXP/'packet.lock.json'
    archive = ROOT/'deliverables'/f'{NAME}.zip'
    with ZipFile(archive,'w') as z:
        for n,p in sorted(files.items()):
            z.writestr(ZipInfo(n,(2026,11,18,0,0,0)), p.read_bytes(), compress_type=ZIP_DEFLATED)
    deploy = 'import base64,hashlib,io,pathlib,subprocess,zipfile\n'
    deploy += 'raw=base64.b64decode('+repr(base64.b64encode(archive.read_bytes()).decode())+')\n'
    deploy += 'assert hashlib.sha256(raw).hexdigest()=='+repr(sha256(archive))+'\n'
    deploy += f"root=pathlib.Path.home()/{NAME!r};root.mkdir(exist_ok=True)\nz=zipfile.ZipFile(io.BytesIO(raw))\n"
    deploy += 'assert set(z.namelist())==set('+repr(sorted(files))+')\n'
    deploy += "for n in z.namelist():\n p=root/n\n if p.exists():assert p.read_bytes()==z.read(n),n\n else:p.write_bytes(z.read(n))\n"
    deploy += "if not (root/'submission.json').exists():subprocess.check_call([str(pathlib.Path.home()/'proteinvlm_smoke/.venv/bin/python'),str(root/'runner.py'),'submit'])\nelse:print('ALREADY_SUBMITTED',(root/'submission.json').read_text())\n"
    compile(deploy,'am18.py','exec')
    (ROOT/'deliverables/am18.py').write_text(deploy,encoding='utf8',newline='\n')
    dump(OUT/'preflight.json',dict(passed=True,rows=preflight,agent_histories=histories,
        original_input_hashes_verified=77,oracle_roundtrips=161,original_batch_membership_preserved=True,
        archive_sha256=sha256(archive),archive_bytes=archive.stat().st_size,
        deploy_sha256=sha256(ROOT/'deliverables/am18.py'),evaluator_labels_in_packet=False))
    print(dict(requests=len(reqs),shards=[len(p['request_ids']) for p in plans],archive_sha256=sha256(archive),deploy_bytes=(ROOT/'deliverables/am18.py').stat().st_size))


if __name__=='__main__':
    build()
