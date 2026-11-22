"""Import a lossless Week3 cluster export; authenticate it against observed SHA."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile
from .io import ROOT, dump, sha256
from .paper_evaluate import evaluate
from .week3 import verify_packet, input_identity, digest


def import_results(archive, manifest, observed_archive_sha256, output):
    archive, manifest, output = Path(archive), Path(manifest), Path(output).resolve()
    if not output.is_relative_to(ROOT / 'review') or output.exists(): raise ValueError('Use a new workspace review destination')
    meta = json.loads(manifest.read_text(encoding='utf8'))
    if (len(observed_archive_sha256) != 64 or sha256(archive) != observed_archive_sha256
            or meta['archive_sha256'] != observed_archive_sha256 or archive.stat().st_size != meta['bytes']):
        raise ValueError('Export does not match the SHA256 observed on the cluster')
    packet = ROOT / 'deliverables/week3_development_20261026'
    spec, requests = verify_packet(packet)
    if meta['packet_lock_sha256'] != sha256(packet / 'packet.lock.json'): raise ValueError('Export refers to a different packet')
    expected = meta['files']; data = {}
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or set(names) != set(expected): raise ValueError('ZIP member inventory differs')
        for name in names:
            target = (output / name).resolve()
            allowed = (name.startswith('runs/paper_core_v2/week3_qwen35_') and Path(name).name in
                       {'run_config.json', 'responses.jsonl', 'completion.json', 'progress.json', 'runtime.json'}) or name in {
                           'preflight.json', 'accounting_before.json', 'accounting_after.json', 'job_environment.json', 'token_tensor_audit.json'}
            if not target.is_relative_to(output) or not allowed or z.getinfo(name).file_size > 32_000_000:
                raise ValueError('Unsafe or unexpected result member: ' + name)
            content = z.read(name)
            if hashlib.sha256(content).hexdigest() != expected[name]: raise ValueError('Result member checksum mismatch')
            data[name] = content
    # Validate routing/configurations before writing or reporting any model results.
    configs = [json.loads(v) for k, v in data.items() if k.endswith('/run_config.json')]
    request_map = {r['request_id']: r for r in requests}
    allowed_modes = set(spec['execution_order'])
    if len({c['backend'] for c in configs}) != len(configs): raise ValueError('Duplicate backend runs')
    for config in configs:
        if config['backend'] not in allowed_modes or config['pool'] != 'main_development': raise ValueError('Unexpected backend/split')
        if config['plan_lock_sha256'] != spec['plan_lock_sha256'] or config['packet_lock_sha256'] != meta['packet_lock_sha256']:
            raise ValueError('Run configuration not bound to original plan and packet')
        conditions = spec['model_runs'].get(config['backend'], {}).get('conditions', spec['conditions'])
        selected = [r['request_id'] for r in requests if r['condition'] in conditions]
        if config['selected_request_ids'] != selected or config['conditions'] != conditions: raise ValueError('Selected requests changed')
        if any(rid not in request_map for rid in selected): raise ValueError('Unknown requests')
        model_run = config['backend'].startswith('hf')
        if config['is_language_model'] != model_run or config['thinking'] is not False:
            raise ValueError('Backend identity or thinking configuration changed')
        if config['max_input_tokens'] != spec['max_input_tokens'] or config['max_new_tokens'] != spec['max_new_tokens']:
            raise ValueError('Token configuration changed')
        if model_run:
            preflight = json.loads(data['preflight.json'])
            expected_checkpoint = json.loads((packet / 'checkpoint_expected.json').read_text())
            if preflight['checkpoint']['files'] != expected_checkpoint['files'] or not preflight['preflight_passed']:
                raise ValueError('Model preflight/checkpoint differs')
            identity = digest(json.dumps(expected_checkpoint['files'], sort_keys=True))
            if config['revision'] != identity or config['model'] != expected_checkpoint['remote_checkpoint']:
                raise ValueError('Model identity changed')
        prefix = 'runs/paper_core_v2/week3_qwen35_' + config['backend'] + '_20261026/'
        response_bytes = data.get(prefix + 'responses.jsonl', b'')
        seen = set()
        for line in response_bytes.decode('utf8').splitlines():
            response = json.loads(line)
            rid = response['request_id']
            if rid in seen or rid not in set(selected): raise ValueError('Duplicate or unselected response')
            seen.add(rid)
            if response['prompt_sha256'] != request_map[rid]['prompt_sha256'] or response['cache_identity_sha256'] != input_identity(
                    request_map[rid]['prompt'], config['revision'], config['backend']):
                raise ValueError('Response cache identity differs')
        if prefix + 'completion.json' in data:
            completion = json.loads(data[prefix + 'completion.json'])
            if (completion['completed'] is not True or seen != set(selected)
                    or completion['attempt_records'] != len(selected)
                    or completion['selected_requests'] != len(selected)
                    or completion['responses_sha256'] != hashlib.sha256(response_bytes).hexdigest()
                    or completion['config_sha256'] != hashlib.sha256(data[prefix + 'run_config.json']).hexdigest()):
                raise ValueError('Completion proof differs from immutable results')
    prefixes = {'runs/paper_core_v2/week3_qwen35_' + c['backend'] + '_20261026/' for c in configs}
    if any(name.startswith('runs/') and str(Path(name).parent).replace('\\', '/') + '/' not in prefixes for name in data):
        raise ValueError('Results without a matching run configuration')
    output.mkdir(parents=True)
    for name, content in data.items():
        target = output / name; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(content)
    shutil.copyfile(manifest, output / 'results.manifest.json')
    reports = {}
    for config in configs:
        path = output / 'runs/paper_core_v2' / ('week3_qwen35_' + config['backend'] + '_20261026')
        report = evaluate(ROOT / 'experiments/paper_core_v2_20261026', path, output / 'scored' / config['backend'])
        reports[config['backend']] = {k: {'status': v['status'], 'accuracy': v.get('accuracy'),
                                                'refusal_protocol_accuracy': v.get('refusal_protocol_accuracy')}
                                     for k, v in report['results'].items() if k.startswith('contact/')}
    dump(output / 'import_receipt.json', {'created_from': str(archive.resolve()), 'archive_sha256': observed_archive_sha256,
         'packet_lock_sha256': meta['packet_lock_sha256'], 'original_plan_unchanged': True,
         'raw_responses_imported': True, 'results_recomputed_locally': True, 'backend_reports': reports,
         'full_heldout_primary_evaluation': False})
    return reports


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--observed-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(import_results(a.archive, a.manifest, a.observed_sha256, a.output))
