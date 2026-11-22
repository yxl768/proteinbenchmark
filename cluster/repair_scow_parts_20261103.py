"""Build or run an eight-part repair ZIP for the interrupted Prot2Chat upload."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile

import recover_scow_upload_20261102 as scow


FIXES = (1280, 3104, 3329, 3330, 3331, 3332, 3333, 3334)
PACKAGE = 'prot2chat_patch.zip'


def part_name(index):
    return f'parts/{index}.bin'


def length(index, size, block):
    return min(block, size - (index - 1) * block)


def add_entry(archive, name, data):
    # Fixed metadata makes a rebuild byte-for-byte reproducible.
    archive.writestr(zipfile.ZipInfo(name, (2026, 11, 3, 0, 0, 0)), data)


def build(source, output, *, size=scow.SIZE, block=scow.CHUNK_SIZE, expected=scow.SHA, fixes=FIXES):
    if source.stat().st_size != size:
        raise ValueError('Local asset ZIP size differs from the frozen archive')
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.pb_patch_build_') as work:
        packet = Path(work) / PACKAGE
        whole = hashlib.sha256()
        hashes = []
        with source.open('rb') as stream, zipfile.ZipFile(packet, 'x') as archive:
            add_entry(archive, '__main__.py', Path(__file__).read_bytes())
            add_entry(archive, 'recover_scow_upload_20261102.py', Path(scow.__file__).read_bytes())
            for index in range(1, math.ceil(size / block) + 1):
                data = stream.read(block)
                if len(data) != length(index, size, block):
                    raise ValueError(f'Local asset ZIP changed at part {index}')
                whole.update(data)
                hashes.append(hashlib.sha256(data).hexdigest())
                if index in fixes:
                    add_entry(archive, part_name(index), data)
            if stream.read(1) or whole.hexdigest() != expected:
                raise ValueError('Local asset ZIP SHA256 differs from the frozen archive')
            manifest = {'size': size, 'block': block, 'archive_sha256': expected,
                        'fixes': list(fixes), 'hashes': hashes}
            add_entry(archive, 'parts.json', json.dumps(manifest, separators=(',', ':')).encode())
        with zipfile.ZipFile(packet) as archive:
            check_packet(archive, size, block, expected, fixes)
        if output.exists():
            if scow.digest(packet) != scow.digest(output):
                raise FileExistsError('A different repair packet already exists: ' + str(output))
        else:
            os.link(packet, output)


def check_packet(archive, size=scow.SIZE, block=scow.CHUNK_SIZE, expected=scow.SHA, fixes=FIXES):
    manifest = json.loads(archive.read('parts.json'))
    if (manifest['size'], manifest['block'], manifest['archive_sha256'], manifest['fixes']) != (
            size, block, expected, list(fixes)):
        raise ValueError('Repair manifest does not match the intended archive and indices')
    hashes = manifest['hashes']
    if len(hashes) != math.ceil(size / block) or not all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes):
        raise ValueError('Invalid original part hash inventory')
    names = ['__main__.py', 'recover_scow_upload_20261102.py', 'parts.json', *map(part_name, fixes)]
    if sorted(archive.namelist()) != sorted(names):
        raise ValueError('Unexpected, duplicate or missing ZIP members')
    for index in fixes:
        member = archive.getinfo(part_name(index))
        if member.file_size != length(index, size, block) or hashlib.sha256(archive.read(member)).hexdigest() != hashes[index - 1]:
            raise ValueError(f'Invalid replacement part {index}')
    return manifest


def select_existing(source, manifest):
    info, rows = scow.inventory(source, manifest['size'], manifest['block'])
    if info['duplicate_indices'] or info['extra_indices'] or info['unrecognized_files']:
        raise ValueError('Ambiguous SCOW source inventory: ' + json.dumps(info))
    by_index = {int(scow.PATTERN.fullmatch(r['path'].name)[2]): r for r in rows}
    existing = {}
    unavailable = []
    for index, expected in enumerate(manifest['hashes'], 1):
        if index in manifest['fixes']:
            continue
        row = by_index.get(index)
        wanted_size = length(index, manifest['size'], manifest['block'])
        if row is None or row['sha256'] != expected or row['state'][0] != wanted_size:
            unavailable.append(index)
        else:
            existing[index] = row
    if unavailable:
        raise ValueError('Additional missing or mismatched indices: ' + str(unavailable))
    return existing


def restore(archive, manifest, source, target):
    size, block, expected = manifest['size'], manifest['block'], manifest['archive_sha256']
    if target.is_symlink() or any(parent.is_symlink() for parent in target.parents):
        raise ValueError('Symlinked destination refused')
    if target.exists():
        if target.stat().st_size == size and scow.digest(target) == expected:
            return {'status': 'already_verified', 'bytes': size, 'sha256': expected, 'target': str(target)}
        raise FileExistsError('Existing target differs, preserved: ' + str(target))
    existing = select_existing(source, manifest)
    if shutil.disk_usage(target.parent).free < size + 1024**3:
        raise OSError('Need the archive size plus 1 GiB free to assemble it')
    # Both temporary file and final link live on the target filesystem. Never write to SCOW's directory.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.pb_prot2chat_merge_') as work:
        assembled = Path(work) / 'archive.tmp'
        whole = hashlib.sha256()
        with assembled.open('xb') as out:
            for index, part_hash in enumerate(manifest['hashes'], 1):
                if index in existing:
                    row = existing[index]
                    path = row['path']
                    if path.is_symlink() or scow.state(path) != row['state']:
                        raise ValueError(f'Original part {index} changed before reading')
                    with path.open('rb') as inp:
                        data = inp.read(block + 1)
                    if scow.state(path) != row['state']:
                        raise ValueError(f'Original part {index} changed during reading')
                else:
                    data = archive.read(part_name(index))
                if len(data) != length(index, size, block) or hashlib.sha256(data).hexdigest() != part_hash:
                    raise ValueError(f'Size or SHA256 mismatch at part {index}')
                out.write(data)
                whole.update(data)
                if index % 250 == 0:
                    print('VERIFIED_PARTS', index, '/', len(manifest['hashes']), flush=True)
            out.flush()
            os.fsync(out.fileno())
        if assembled.stat().st_size != size or whole.hexdigest() != expected:
            raise ValueError('Final archive identity differs; no target published')
        os.link(assembled, target)  # Atomic publication; refuses to overwrite a concurrent upload.
    return {'status': 'recovered_verified_stream', 'target': str(target), 'bytes': size,
            'sha256': expected, 'parts_verified': len(manifest['hashes']), 'patch_indices': manifest['fixes'],
            'existing_parts_verified': len(existing), 'original_chunks_retained': True}


def submit(packet, existing_count):
    home = scow.HOME
    receipt = home / 'scow_upload_recovery_20261102.submission.json'
    print('PATCH_PREFLIGHT_PASSED', existing_count, 'existing +', len(FIXES), 'replacement parts', flush=True)
    if scow.TARGET.exists() or (home / 'scow_upload_recovery_20261102.complete.json').exists():
        raise SystemExit('A target or completion receipt exists; inspect it before any new submission')
    if receipt.exists():
        print('Existing recovery submission; check its job ID before retrying:', receipt.read_text())
        return
    queue = subprocess.check_output(['squeue', '-h', '-u', os.environ['USER'], '-o', '%i|%j'], text=True)
    if scow.PREFIX in queue:
        raise SystemExit('A recovery job is already active')
    packet_hash = scow.digest(packet)
    wrap = shlex.join([sys.executable, str(packet), 'recover', '--packet-sha256', packet_hash])
    command = ['sbatch', '--parsable', '--job-name=' + scow.PREFIX, '--account=free', '--partition=freecpuQ',
               '--qos=normal', '--nodes=1', '--ntasks=1', '--cpus-per-task=2', '--mem=1G', '--time=00:30:00',
               '--chdir=' + str(home), '--output=' + str(home / 'pb_native_upload_recover.%j.out'),
               '--error=' + str(home / 'pb_native_upload_recover.%j.err'), '--wrap', wrap]
    # The old and new entry points share this exclusive receipt to prevent duplicate submissions.
    scow.save_exclusive(receipt, {'status': 'submission_attempted', 'CPU_only': True, 'command': command})
    reply = subprocess.check_output(command, text=True).strip()
    if not re.fullmatch(r'\d+(?:;[\w.-]+)?', reply):
        raise ValueError('Unknown scheduler reply; inspect the queue before retrying')
    job_id = reply.split(';')[0]
    with tempfile.TemporaryDirectory(dir=home, prefix='.pb_cpu_receipt_') as work:
        updated = Path(work) / 'submission.json'
        scow.save_exclusive(updated, {'status': 'submitted', 'job_id': job_id, 'CPU_only': True, 'packet_sha256': packet_hash})
        os.replace(updated, receipt)
    print('Submitted CPU recovery job', job_id, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'inspect', 'submit', 'recover'))
    parser.add_argument('--packet-sha256')
    args = parser.parse_args()
    if args.action == 'build':
        directory = Path(__file__).resolve().parents[1] / 'deliverables'
        output = directory / PACKAGE
        build(directory / scow.TARGET.name, output)
        print(output, output.stat().st_size, scow.digest(output), flush=True)
        return
    if os.environ.get('USER') != scow.HOME.name:
        raise SystemExit('Use the authorized CSU account')
    packet = Path(sys.argv[0]).resolve()
    if packet.parent != scow.HOME:
        raise SystemExit('Place the repair ZIP in the account home directory')
    with zipfile.ZipFile(packet) as archive:
        manifest = check_packet(archive)
        if args.action == 'recover':
            job_id = os.environ.get('SLURM_JOB_ID', '')
            if not job_id.isdigit() or scow.digest(packet) != args.packet_sha256:
                raise SystemExit('A CPU allocation and the submitted packet digest are required')
            result = restore(archive, manifest, scow.SOURCE, scow.TARGET)
            result['slurm_job_id'] = job_id
            scow.save_exclusive(scow.HOME / 'scow_upload_recovery_20261102.complete.json', result)
            print('RECOVERY_VERIFIED', json.dumps(result), flush=True)
        else:
            existing = select_existing(scow.SOURCE, manifest)
            if args.action == 'submit':
                submit(packet, len(existing))
            else:
                print(json.dumps({'existing_parts_by_metadata': len(existing), 'verified_patch_indices': FIXES}))


if __name__ == '__main__':
    main()
