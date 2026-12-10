"""Run the original 4,012 contact requests with before/after weight fingerprints.

On the original inference environment:
  python replay_9b_provenance.py --model MODEL_DIRECTORY --work NEW_DIRECTORY
This launcher never submits a scheduler job. --verify-only checks the packet.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n',encoding='utf-8')


def fingerprint(model):
    index=json.loads((model/'model.safetensors.index.json').read_text())
    weights=set(index['weight_map'].values())
    assert len(weights)==4 and all(Path(name).name==name for name in weights)
    files=weights|{p.name for p in model.iterdir() if p.is_file() and p.suffix in ('.json','.txt','.jinja','.model')}
    return {name:dict(bytes=(model/name).stat().st_size,sha256=sha(model/name)) for name in sorted(files)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet',type=Path,default=Path(__file__).parent/'packets/provenance_9b_frozen_20261210.zip')
    parser.add_argument('--model',type=Path)
    parser.add_argument('--work',type=Path)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--wall-seconds',type=int,default=22500)
    args=parser.parse_args()
    with zipfile.ZipFile(args.packet) as archive:
        data={n:archive.read(n) for n in archive.namelist()}
    lock=json.loads(data['packet.lock.json'])
    assert set(data)==set(lock['files'])|{'packet.lock.json'}
    for name,entry in lock['files'].items():
        digest=entry['sha256'] if isinstance(entry,dict) else entry
        assert hashlib.sha256(data[name]).hexdigest()==digest,name
    run_name='qwen35_9b_heldout_coordinates_20261027'
    assert len(lock['runs'][run_name]['request_ids'])==4012
    if args.verify_only:
        print(json.dumps(dict(packet_sha256=sha(args.packet),requests=4012,files=len(data),status='verified')));return
    if args.model is None or args.work is None:parser.error('--model and --work are required for inference')
    work=args.work.resolve();work.mkdir(parents=True,exist_ok=False)
    for name,value in data.items():
        path=work/name
        if not path.resolve().is_relative_to(work):raise ValueError('Unsafe packet member')
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value)
    before=fingerprint(args.model)
    save(work/'weights_before.json',before)
    record=dict(job=os.environ.get('SLURM_JOB_ID'),packet_sha256=sha(args.packet),
        weight_manifest_sha256=sha(work/'weights_before.json'),requests=4012,started_at_utc=datetime.now(timezone.utc).isoformat(),
        original_model_answers_reused=False,python=sys.version)
    save(work/'provenance_start.json',record)
    command=[sys.executable,'-m','conformation_grounding.extension_runner_20261027','execute',
        '--root',str(work),'--name',run_name,'--model',str(args.model.resolve()),'--wall-seconds',str(args.wall_seconds)]
    environment=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')
    try:
        status=subprocess.run(command,cwd=work,env=environment).returncode
    finally:
        after=fingerprint(args.model);save(work/'weights_after.json',after)
        if after!=before:raise RuntimeError('Model files changed during inference')
    completion=work/'runs'/run_name/'completion.json'
    done=json.loads(completion.read_text()) if completion.exists() else {}
    record.update(returncode=status,completed=bool(done.get('completed')),completion=done,
        before_after_weight_hashes_equal=True)
    save(work/'provenance_completion.json',record)
    if status or not record['completed']:raise SystemExit(status or 2)


if __name__=='__main__':main()
