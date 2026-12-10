"""Verify the recovered 2026-10-29 9B input, checkpoint, and answer chain."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import zipfile


RUN = 'qwen35_9b_heldout_coordinates_20261027'
CONFIG = 'configs/delivery_20261210/provenance_9b'
INPUT = 'baselines/packets/provenance_9b_original_20261029.zip'
OUTPUT = 'results/evidence/delivery_20261210/provenance_9b_results_20261029.zip'
INPUT_SHA = '671b46e6a6e44969ec865e9ee5708e3e253257552a084dbf05bee293723ab616'
OUTPUT_SHA = '080144a4f97d5ade6db5ab9fd6addf2b9ed90a0bb06d018f771f1ed6540d368e'
LOCK_SHA = 'dfbb21e24ea089e4f3a81d0215914cc1bb2cb58b6cfbd95e75a5ddee8525ada7'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def jsonlines(data):
    return [json.loads(line) for line in data.decode('utf-8-sig').splitlines() if line.strip()]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def verify(base):
    base = Path(base)
    folder = base / CONFIG
    checks = []

    def require(condition, name):
        if not condition:
            raise ValueError('9B provenance check failed: ' + name)
        checks.append(name)

    raw_input = (base / INPUT).read_bytes()
    raw_output = (base / OUTPUT).read_bytes()
    index = load(base / 'data_manifest/historical_9b_20261210.json')
    require(index['input_archive'] == INPUT and index['output_archive'] == OUTPUT and
            index['metadata_directory'] == CONFIG and index['job_id'] == '20458916' and
            index['answer_records'] == 4012 and index['weight_shards'] == 4 and index['new_model_answers'] == 0,
            'delivery_index_identity')
    indexed = {INPUT, OUTPUT} | {p.relative_to(base).as_posix() for p in folder.iterdir() if p.is_file()}
    require(set(index['files']) == indexed and all(
        entry['sha256'] == digest((base / name).read_bytes()) and entry['bytes'] == (base / name).stat().st_size
        for name, entry in index['files'].items()), 'delivery_index_file_hashes')
    require(digest(raw_input) == INPUT_SHA, 'original_input_archive_sha256')
    require(digest(raw_output) == OUTPUT_SHA, 'original_output_archive_sha256')
    with zipfile.ZipFile(base / INPUT) as archive:
        inputs = {name: archive.read(name) for name in archive.namelist()}
        require(len(inputs) == len(archive.namelist()), 'unique_input_members')
    with zipfile.ZipFile(base / OUTPUT) as archive:
        outputs = {name: archive.read(name) for name in archive.namelist()}
        require(len(outputs) == len(archive.namelist()), 'unique_output_members')
    lock = json.loads(inputs['packet.lock.json'])
    manifest = load(folder / 'results.manifest.json')
    receipt = load(folder / 'import_receipt.json')
    require(digest(inputs['packet.lock.json']) == LOCK_SHA, 'original_packet_lock_sha256')
    require(set(inputs) == set(lock['files']) | {'packet.lock.json'}, 'input_member_inventory')
    require(all(digest(inputs[n]) == h for n, h in lock['files'].items()), 'frozen_input_file_hashes')
    require(manifest['archive_sha256'] == receipt['archive_sha256'] == OUTPUT_SHA,
            'output_manifest_and_import_receipt')
    require(manifest['bytes'] == len(raw_output), 'output_archive_size')
    require(manifest['packet_lock_sha256'] == receipt['packet_lock_sha256'] == LOCK_SHA,
            'imported_packet_identity')
    require(set(outputs) == set(manifest['files']), 'output_member_inventory')
    require(all(digest(outputs[n]) == h for n, h in manifest['files'].items()), 'output_member_hashes')
    require(receipt['verified_runs'] == [RUN] and receipt['raw_responses_preserved'], 'imported_run')

    prefix = 'runs/' + RUN + '/'
    for name in ('preflight.json', 'runtime.json', 'run_config.json', 'completion.json'):
        require((folder / name).read_bytes() == outputs[prefix + name], 'original_copy/' + name)
    for name in ('checkpoint_expected.json', 'packet.lock.json'):
        require((folder / name).read_bytes() == inputs[name], 'original_copy/' + name)
    expected = json.loads(inputs['checkpoint_expected.json'])['files']
    preflight = json.loads(outputs[prefix + 'preflight.json'])
    checkpoint = preflight['checkpoint']
    runtime = json.loads(outputs[prefix + 'runtime.json'])
    config = json.loads(outputs[prefix + 'run_config.json'])
    completion = json.loads(outputs[prefix + 'completion.json'])
    answers = jsonlines(outputs[prefix + 'responses.jsonl'])
    requests = jsonlines(inputs['requests.jsonl'])
    selected = lock['runs'][RUN]['request_ids']
    mapping = {r['request_id']: r for r in requests}
    require(checkpoint['all_matched'] and checkpoint['files'] == expected,
            'historical_full_checkpoint_preflight')
    weights = {n: v for n, v in expected.items() if n.endswith('.safetensors')}
    require(len(expected) == 13 and len(weights) == 4, 'complete_four_shard_inventory')
    identity = digest(json.dumps(expected, sort_keys=True).encode())
    require(identity == checkpoint['checkpoint_identity_sha256'] == config['revision'], 'checkpoint_identity')
    require(config['packet_lock_sha256'] == LOCK_SHA, 'run_config_packet_identity')
    require(config['model'] == checkpoint['model_path'] == runtime['backend']['local_checkpoint'],
            'same_checkpoint_path')
    require(runtime['slurm_job_id'] == '20458916' and runtime['checkpoint_verified'], 'historical_job')
    require({w['name']: w['bytes'] for w in runtime['backend']['weight_inventory']} ==
            {n: v['bytes'] for n, v in weights.items()}, 'runtime_weight_inventory')
    require(all(expected[n]['sha256'] == h for n, h in runtime['backend']['config_file_hashes'].items()),
            'runtime_config_hashes')
    require(runtime['backend']['dtype'] == 'torch.bfloat16' and runtime['parameter_devices'] == ['cuda:0'],
            'gpu_bf16_runtime')
    require(config['max_input_tokens'] == lock['max_input_tokens'] == 4096 and
            config['max_new_tokens'] == lock['max_new_tokens'] == 512 and not config['thinking'],
            'frozen_decoding_configuration')
    require(len(mapping) == len(requests) == len(selected) == len(set(selected)) == 4012,
            'unique_4012_requests')
    require(config['selected_request_ids'] == selected and set(mapping) == set(selected), 'selected_requests')
    require([r['request_id'] for r in answers] == selected, 'complete_ordered_answer_inventory')
    require(all(digest(r['prompt'].encode()) == r['prompt_sha256'] for r in requests), 'request_prompt_hashes')
    public_requests = {r['request_id']: r for r in jsonlines((base / 'questions/contact.jsonl').read_bytes())}
    require(set(selected) <= set(public_requests) and all(
        all(public_requests[rid][key] == mapping[rid][key] for key in ('prompt', 'prompt_sha256', 'state', 'question_id'))
        for rid in selected), 'public_questions_match_frozen_inputs')
    require(all(r['prompt_sha256'] == mapping[r['request_id']]['prompt_sha256'] for r in answers),
            'answer_prompt_hashes')
    require(all(r['cache_identity_sha256'] == digest(canonical({
        'prompt': mapping[r['request_id']]['prompt_sha256'],
        'transport': mapping[r['request_id']].get('transport'), 'config': config})) for r in answers),
        'answer_cache_identities')
    require({r['request_id'] for r in preflight['token_lengths']} == set(selected) and
            len(preflight['token_lengths']) == 4012 and preflight['no_truncation'] and
            max(r['tokens'] for r in preflight['token_lengths']) == preflight['max_observed'] <= 4096,
            'complete_token_preflight')
    require(completion['completed'] and completion['selected_requests'] == completion['attempt_records'] == 4012,
            'complete_4012_answers')
    require(completion['responses_sha256'] == digest(outputs[prefix + 'responses.jsonl']) and
            completion['config_sha256'] == digest(outputs[prefix + 'run_config.json']), 'completion_hashes')
    parse = datetime.fromisoformat
    require(parse(checkpoint['checked_at_utc']) < parse(runtime['started_at']) <=
            min(parse(r['completed_at_utc']) for r in answers) <=
            max(parse(r['completed_at_utc']) for r in answers) <= parse(completion['completed_at_utc']),
            'preflight_precedes_inference')
    public = [r['response'] for r in jsonlines((base / 'results/responses/contact.jsonl').read_bytes())
              if r['model'] == 'Qwen3.5-9B BF16']
    require(len(public) == 4012 and len({r['request_id'] for r in public}) == 4012, 'public_answer_inventory')
    require({r['request_id']: r for r in public} == {r['request_id']: r for r in answers},
            'public_answers_exact_original_matches')
    return dict(status='recovered_historical_preflight_chain', job='20458916', answers=4012,
        exact_original_answer_matches=4012, verified_files=13, weight_shards=4,
        checked_at_utc=checkpoint['checked_at_utc'], completed_at_utc=completion['completed_at_utc'],
        checkpoint_identity_sha256=identity, weight_files=weights,
        checkpoint_manifest_sha256=digest(inputs['checkpoint_expected.json']),
        preflight_sha256=digest(outputs[prefix + 'preflight.json']), packet_lock_sha256=LOCK_SHA,
        input_archive_path=INPUT, input_archive_sha256=INPUT_SHA,
        output_archive_path=OUTPUT, output_archive_sha256=OUTPUT_SHA,
        responses_sha256=completion['responses_sha256'], prompt_and_cache_identities_verified=4012,
        runtime_weight_sha256_status=runtime['backend']['weight_sha256_status'],
        weight_verification_source='preflight.json/checkpoint; extension_runner.execute -> week3.verify_checkpoint',
        independent_rerun=dict(status='not_submitted', new_model_answers=0),
        files={p.name: digest(p.read_bytes()) for p in sorted(folder.iterdir()) if p.is_file()},
        checks_passed=len(checks), checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = verify(args.base)
    if args.output:
        args.output.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + '\n').encode())
    print(json.dumps({k: result[k] for k in ('status', 'job', 'answers', 'weight_shards', 'checks_passed')}))


if __name__ == '__main__':
    main()
