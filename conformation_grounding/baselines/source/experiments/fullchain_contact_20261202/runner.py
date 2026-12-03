"""Submit or run the CSU packet without access to private scoring labels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile


PYTHON = Path.home() / 'proteinvlm_smoke/.venv/bin/python'
JOB_NAME = 'pb_fullchain64'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, record):
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_packet(archive):
    with ZipFile(archive) as packet:
        lock_bytes = packet.read('packet.lock.json')
        lock = json.loads(lock_bytes)
        if sorted(packet.namelist()) != sorted([*lock['files'], 'packet.lock.json']):
            raise ValueError('Unexpected files in the public packet')
        for name, expected in lock['files'].items():
            if sha256(packet.read(name)) != expected:
                raise ValueError(f'Packet checksum mismatch: {name}')
        model_lock = json.loads(packet.read('checkpoint.lock.json'))
        shards = [[json.loads(line) for line in packet.read(f'requests-{i}.jsonl').splitlines()]
                  for i in range(len(lock['shards']))]
    if [len(rows) for rows in shards] != lock['shards'] or lock['shards'] != [64, 64, 64, 64]:
        raise ValueError('Invalid shard sizes')
    ids = set()
    for row in (row for shard in shards for row in shard):
        rid = row['request_id']
        if (set(row) != {'request_id', 'prompt', 'prompt_sha256', 'coordinate_rows'}
            or len(rid) != 32 or any(ch not in '0123456789abcdef' for ch in rid) or rid in ids
            or sha256(row['prompt'].encode('utf-8')) != row['prompt_sha256']):
            raise ValueError(f'Invalid request in public packet: {rid}')
        ids.add(rid)
    return lock, sha256(lock_bytes), model_lock, shards


def model_stats(model_lock):
    model = Path(model_lock['remote_checkpoint'])
    stats = {}
    for name, expected in model_lock['files'].items():
        stat = (model / name).stat()
        if stat.st_size != expected['bytes']:
            raise ValueError(f'Model file size mismatch: {name}')
        stats[name] = [stat.st_size, stat.st_mtime_ns, expected['sha256']]
    return model, stats


def submit(archive, root, lock, packet_hash, model_lock):
    import fcntl

    if not PYTHON.is_file():
        raise FileNotFoundError(f'CSU model environment missing: {PYTHON}')
    model_stats(model_lock)
    with (root / 'submit.flock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        receipt = root / 'submission.json'
        if receipt.exists():
            previous = read_json(receipt)
            if previous['packet_manifest_sha256'] != packet_hash:
                raise ValueError('An earlier submission uses a different packet')
            print('ALREADY_SUBMITTED', previous['job'], flush=True)
            return previous['job']
        active = subprocess.check_output(
            ['squeue', '-h', '-u', os.environ['USER'], '--name=' + JOB_NAME, '-o', '%A'], text=True
        ).split()
        if active:
            raise RuntimeError(f'An active job with this name already exists: {sorted(set(active))}')
        staged = root / 'packet.pyz'
        staged_tmp = staged.with_suffix('.pending')
        shutil.copyfile(archive, staged_tmp)
        staged_tmp.replace(staged)
        command = shlex.join([str(PYTHON), '-u', str(staged), 'run'])
        args = ['sbatch', '--parsable', '--account=free', '--partition=gpu2Q,gpu4Q,gpu8Q', '--qos=gpuq',
                '--gres=gpu:tesla:1', '--nodes=1', '--ntasks=1', '--cpus-per-task=8', '--mem=64G',
                f'--time={lock["wall_minutes_per_shard"]}', '--job-name=' + JOB_NAME,
                f'--array=0-{len(lock["shards"]) - 1}%{lock["max_concurrent_shards"]}',
                '--chdir=' + str(root), '--output=' + str(root / 'slurm-%A_%a.log'), '--wrap=' + command]
        job = subprocess.check_output(args, text=True).strip().split(';')[0]
        if not job.isdecimal():
            raise RuntimeError(f'Slurm did not return a numeric job ID: {job!r}')
        print('SUBMITTED', job, flush=True)
        write_json(receipt, {'job': job, 'submitted_unix': time.time(), 'packet_manifest_sha256': packet_hash,
                             'packet_sha256': file_hash(staged), 'sbatch': args})
        return job


def verify_model(root, model_lock):
    import fcntl

    model, stats = model_stats(model_lock)
    marker = root / 'checkpoint_verified.json'
    with (root / 'checkpoint.flock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not marker.exists() or read_json(marker) != stats:
            for name, (_, _, expected) in stats.items():
                if file_hash(model / name) != expected:
                    raise ValueError(f'Model file checksum mismatch: {name}')
            if model_stats(model_lock)[1] != stats:
                raise ValueError('Checkpoint changed during verification')
            write_json(marker, stats)
    return model


def publish(root, shards, packet_hash):
    import fcntl

    with (root / 'publish.flock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        manifests = [root / f'shard-{i}/complete.json' for i in range(len(shards))]
        if any(not path.exists() for path in manifests):
            return
        responses = root / 'responses.zip'
        temp = responses.with_suffix('.pending')
        with ZipFile(temp, 'w', compression=ZIP_DEFLATED) as output:
            for manifest, rows in zip(manifests, shards):
                info = read_json(manifest)
                if info['packet_manifest_sha256'] != packet_hash or info['responses'] != len(rows):
                    raise ValueError(f'Invalid shard manifest: {manifest}')
                output.write(manifest, f'{manifest.parent.name}/complete.json')
                for row in rows:
                    rid = row['request_id']
                    path = manifest.parent / f'{rid}.json'
                    record = read_json(path)
                    if (record['request_id'] != rid or record['prompt_sha256'] != row['prompt_sha256']
                        or record['packet_manifest_sha256'] != packet_hash):
                        raise ValueError(f'Invalid saved response: {rid}')
                    output.write(path, f'responses/{rid}.json')
        temp.replace(responses)
        write_json(root / 'complete.json', {'responses': sum(map(len, shards)), 'archive_sha256': file_hash(responses),
                                            'packet_manifest_sha256': packet_hash, 'completed_unix': time.time()})
        print('ALL_SHARDS_COMPLETE', responses, flush=True)


def run(root, lock, packet_hash, model_lock, shards):
    import fcntl

    index = int(os.environ['SLURM_ARRAY_TASK_ID'])
    job = os.environ['SLURM_JOB_ID']
    out = root / f'shard-{index}'
    out.mkdir(exist_ok=True)
    with (out / 'run.flock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        model_path = verify_model(root, model_lock)
        import torch
        import transformers

        started = time.monotonic()
        if torch.cuda.device_count() != 1 or not hasattr(transformers.GenerationConfig(), 'prefill_chunk_size'):
            raise RuntimeError('One CUDA device and a Transformers build with chunked prefill are required')
        torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
        torch.manual_seed(20261202)
        processor = transformers.AutoProcessor.from_pretrained(model_path, local_files_only=True)
        pending = []
        for row in shards[index]:
            rid = row['request_id']
            path = out / f'{rid}.json'
            if path.exists():
                saved = read_json(path)
                if saved['prompt_sha256'] != row['prompt_sha256'] or saved['packet_manifest_sha256'] != packet_hash:
                    raise ValueError(f'Resume checksum mismatch: {rid}')
                continue
            messages = [{'role': 'user', 'content': [{'type': 'text', 'text': row['prompt']}]}]
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors='pt', enable_thinking=False)
            width = int(inputs['input_ids'].shape[1])
            if width > lock['max_input_tokens']:
                raise ValueError(f'Input exceeds the frozen untruncated limit: {rid}, {width} tokens')
            pending.append((row, path, inputs, width))
        model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False, dtype=torch.float16,
            attn_implementation='sdpa', device_map={'': 0}
        ).eval()
        if any(p.device.type != 'cuda' or (p.is_floating_point() and p.dtype != torch.float16)
               for p in model.parameters()):
            raise RuntimeError('Unexpected model device or weight dtype')
        print('READY', job, index, torch.cuda.get_device_name(0), len(pending), flush=True)
        for row, path, inputs, width in pending:
            begin = time.monotonic()
            with torch.inference_mode():
                output = model.generate(**inputs.to(model.device), do_sample=False, use_cache=True,
                                        max_new_tokens=lock['max_new_tokens'], prefill_chunk_size=lock['prefill_chunk_size'])
            token_ids = output[0, width:].tolist()
            write_json(path, {**{k: value for k, value in row.items() if k != 'prompt'}, 'job': job, 'shard': index,
                              'packet_manifest_sha256': packet_hash, 'input_tokens': width,
                              'output_tokens': len(token_ids), 'inference_seconds': time.monotonic() - begin,
                              'raw_response': processor.tokenizer.decode(token_ids, skip_special_tokens=True)})
        write_json(out / 'complete.json', {'job': job, 'shard': index, 'packet_manifest_sha256': packet_hash,
                                         'responses': len(shards[index]), 'model': lock['model'], 'dtype': lock['dtype'],
                                         'node': socket.gethostname(), 'device': torch.cuda.get_device_name(0),
                                         'torch': str(torch.__version__), 'transformers': transformers.__version__,
                                         'wall_seconds_since_checkpoint_check': time.monotonic() - started})
    publish(root, shards, packet_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify', 'submit', 'status', 'run'])
    args = parser.parse_args()
    archive = Path(sys.argv[0]).resolve()
    lock, packet_hash, model_lock, shards = load_packet(archive)
    if args.action == 'verify':
        print(f'VERIFIED {sum(map(len, shards))} requests {packet_hash}')
        return
    root = Path.home() / lock['name']
    if args.action == 'submit':
        root.mkdir(exist_ok=True)
        job = submit(archive, root, lock, packet_hash, model_lock)
        subprocess.run(['squeue', '-j', job, '-o', '%i %T %S %l %R'], check=False)
        subprocess.run(['squeue', '--start', '-j', job, '-o', '%i %T %S %l %R'], check=False)
    elif args.action == 'status':
        print((root / 'complete.json').read_text() if (root / 'complete.json').is_file() else 'RESULTS_PENDING')
        print((root / 'submission.json').read_text(), end='')
    else:
        run(root, lock, packet_hash, model_lock, shards)


if __name__ == '__main__':
    main()
