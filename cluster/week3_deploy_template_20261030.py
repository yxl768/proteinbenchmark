"""Offline deployment of authenticated Week 3 development packets.

Generated deliverable embeds packet bytes. Run on the authorized cluster account.
Stages assets on a CPU allocation; a GPU profile requires a separate explicit mode.
No downloads, credential handling, or modification of old experiment directories.
"""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
from zipfile import ZipFile

PACKETS = {}  # Filled by the local builder with pinned payloads and hashes.
HOME = Path('/public/home/hpc8205250602')
TEXT_PYTHON = HOME/'proteinvlm_smoke/.venv/bin/python'
NATIVE_PYTHON = HOME/'conformation_gating_native_20261011/native_venv/bin/python'
ASSET_ZIP_SHA = 'c06bb71fa3a22f525c8dc643feaf105a7d914d7416c738afd9538d8e7ba224b0'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def safe_extract(source, root):
    """Validate all paths before writing; preserve and verify any existing files."""
    root = Path(root)
    if root.is_symlink() or any(p.is_symlink() for p in root.parents):
        raise ValueError('Symlink in deployment root')
    root = root.resolve()
    with ZipFile(source) as archive:
        members = archive.infolist()
        names = [i.filename for i in members]
        if len(names) != len(set(names)): raise ValueError('Duplicate archive paths')
        for item in members:
            rel = PurePosixPath(item.filename)
            target = root.joinpath(*rel.parts)
            if (not rel.parts or rel.is_absolute() or '..' in rel.parts or
                '\\' in item.filename or ':' in item.filename or
                not target.resolve().is_relative_to(root) or
                (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError('Unsafe archive member: '+item.filename)
            for parent in [target, *target.parents]:
                if parent == root.parent: break
                if parent.is_symlink(): raise ValueError('Symlink in deployment path')
        needed = sum(i.file_size for i in members if not root.joinpath(*PurePosixPath(i.filename).parts).exists())
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < needed + 2*1024**3:
            raise ValueError('Insufficient disk space for verified deployment')
        for item in members:
            target = root.joinpath(*PurePosixPath(item.filename).parts)
            if item.is_dir(): target.mkdir(parents=True, exist_ok=True); continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                h = hashlib.sha256()
                with archive.open(item) as src:
                    for block in iter(lambda: src.read(8*1024*1024), b''): h.update(block)
                if target.stat().st_size != item.file_size or digest(target) != h.hexdigest():
                    raise ValueError('Existing file differs; not overwritten: '+str(target))
                continue
            part = target.with_name(target.name+'.stage-part')
            if part.exists():
                raise ValueError('Interrupted staging file retained; inspect before retry: '+str(part))
            with archive.open(item) as src, part.open('xb') as dst:
                shutil.copyfileobj(src, dst, 8*1024*1024)
            if part.stat().st_size != item.file_size: raise ValueError('Incomplete extraction')
            part.rename(target)


def deploy_packet(track):
    spec = PACKETS[track]
    data = base64.b64decode(spec['payload'], validate=True)
    if hashlib.sha256(data).hexdigest() != spec['archive_sha256']:
        raise ValueError('Embedded packet digest mismatch')
    root = HOME/spec['directory']
    safe_extract(io.BytesIO(data), root)
    if digest(root/'packet.lock.json') != spec['packet_lock_sha256']:
        raise ValueError('Packet lock digest mismatch')
    return root


def run(command, cwd=HOME):
    return subprocess.check_output(list(map(str, command)), cwd=str(cwd), text=True).strip()


def ensure_no_active(track):
    queue = run(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'])
    prefix = 'pb_'+('native' if track == 'native' else 'strong')+'_week3_'
    if any(prefix in line for line in queue.splitlines()):
        raise RuntimeError('An allocation for this Week 3 track is already pending/running')


def stage(track):
    spec = PACKETS[track]; root = HOME/spec['directory']
    if digest(root/'packet.lock.json') != spec['packet_lock_sha256']: raise ValueError('Packet changed')
    if track == 'native':
        archive = HOME/'prot2chat_assets_20261027.zip'
        if digest(archive) != ASSET_ZIP_SHA: raise ValueError('Uploaded native asset ZIP differs')
        assets = HOME/'prot2chat_assets_20261027'; safe_extract(archive, assets)
        expected = json.loads((root/'native_assets_expected.json').read_text())['files']
        for rel, item in expected.items():
            p = (assets/rel).resolve()
            if not p.is_relative_to(assets.resolve()) or p.stat().st_size != item['bytes'] or digest(p) != item['sha256']:
                raise ValueError('Native asset verification failed: '+rel)
        python = NATIVE_PYTHON
        command = [python,'-m',spec['module'],'preflight','--root',root,'--assets',assets]
    else:
        python = TEXT_PYTHON
        command = [python,'-m',spec['module'],'preflight','--root',root,'--mode','hf','--model',HOME/'qwen35_27b_20261027']
    print(run(command, root), flush=True)
    receipt = {'stage_complete':True,'GPU_used':False,'packet_lock_sha256':spec['packet_lock_sha256']}
    (root/'deployment_stage_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('WEEK3_CPU_STAGE_COMPLETE '+track, flush=True)


def submit(track, profile=False):
    root = deploy_packet(track); ensure_no_active(track)
    kind = 'profile' if profile else 'stage'
    receipt = root/('deployment_'+kind+'_submission.json')
    if receipt.exists(): raise RuntimeError('Submission receipt already exists; inspect job instead of resubmitting')
    spec = PACKETS[track]
    if profile:
        stage_receipt = json.loads((root/'deployment_stage_receipt.json').read_text())
        if not stage_receipt['stage_complete'] or stage_receipt['packet_lock_sha256'] != spec['packet_lock_sha256']:
            raise ValueError('Verified CPU staging required before GPU profile')
        print(run([TEXT_PYTHON, root/'extension_budget_check_20261027.py','--gpus','2','--wall-seconds','900',
                   '--output',root/'submission_budget.json']),flush=True)
        command = ['sbatch','--parsable',root/spec['sbatch']]
    else:
        python = NATIVE_PYTHON if track == 'native' else TEXT_PYTHON
        if not python.is_file(): raise FileNotFoundError('Required cluster Python environment missing: '+str(python))
        if track == 'native' and not (HOME/'prot2chat_assets_20261027.zip').is_file():
            raise FileNotFoundError('Upload prot2chat_assets_20261027.zip to the account home first')
        if track == 'strong' and not (HOME/'qwen35_27b_20261027').is_dir():
            raise FileNotFoundError('Stage the complete pinned qwen35_27b_20261027 directory first')
        wrapper = shlex.join([str(TEXT_PYTHON),str(Path(__file__).resolve()),'--stage',track])
        command = ['sbatch','--parsable','--job-name=pb_'+track+'_week3_stage_20261030',
                   '--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1',
                   '--cpus-per-task=4','--mem=8G','--time=00:30:00','--chdir='+str(HOME),
                   '--output='+str(HOME/('pb_'+track+'_week3_stage.%j.out')),
                   '--error='+str(HOME/('pb_'+track+'_week3_stage.%j.err')),'--wrap',wrapper]
    # Write a guard before submitting. Unknown outcomes must never trigger blind retries.
    with receipt.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps({'status':'submission_attempted','track':track,'kind':kind,'command':list(map(str,command))},indent=2)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    reply = run(command)
    if not re.fullmatch(r'\d+(?:;[\w.-]+)?',reply): raise RuntimeError('Unknown scheduler reply; inspect submission receipt and queue')
    job_id=reply.split(';')[0]
    receipt.write_text(json.dumps({'status':'submitted','job_id':job_id,'track':track,'kind':kind},indent=2)+'\n')
    print('Submitted '+kind+' job '+job_id+'. Keep this job ID; do not rerun this submission.',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('track',nargs='?',choices=('native','strong'))
    parser.add_argument('--profile',action='store_true');parser.add_argument('--stage',choices=('native','strong'))
    args=parser.parse_args()
    if args.stage:stage(args.stage)
    elif args.track:submit(args.track,args.profile)
    else:parser.error('Choose native or strong')
