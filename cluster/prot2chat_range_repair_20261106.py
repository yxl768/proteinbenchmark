"""Recover the frozen native archive using eight pinned public-file ranges.

The web upload endpoint returned 404. Only ZIP metadata travels in this small
launcher; model bytes are fetched from the public author snapshot and checked
against local, frozen byte-range hashes. Original SCOW chunks are read-only.
"""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HOME = Path('/public/home/hpc8205250602')
SOURCE = HOME / 'scow/uploadFileTemp/f29ab65e9ccb41fd574b7ec502d31bb0'
TARGET = HOME / 'prot2chat_assets_20261027.zip'
CACHE = HOME / 'prot2chat_range_parts_20261106'
REVISION = '4fc1786068e775cb1bf176521932ab42c55724f2'
SIZE = 17479547089
SHA = 'c06bb71fa3a22f525c8dc643feaf105a7d914d7416c738afd9538d8e7ba224b0'
BLOCK = 5242880
FIXES = (1280, 3104, 3329, 3330, 3331, 3332, 3333, 3334)
PATTERN = re.compile(r'([0-9a-f]{64})_([1-9][0-9]*)\.scowuploadtemp')
SUBMISSION = HOME / 'scow_upload_recovery_20261102.submission.json'
COMPLETE = HOME / 'scow_upload_recovery_20261102.complete.json'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(data)
    return h.hexdigest()


def checked(data, size, sha):
    if len(data) != size or digest(data) != sha:
        raise ValueError('Pinned byte range differs; no replacement installed')
    return data


def build(repo):
    original = repo / 'deliverables/prot2chat_assets_20261027.zip'
    with ZipFile(repo / 'deliverables/prot2chat_patch.zip') as patch:
        part_hashes = json.loads(patch.read('parts.json'))['hashes']
    recipe = {'archive_bytes': SIZE, 'archive_sha256': SHA, 'revision': REVISION, 'parts': []}
    with ZipFile(original) as archive, original.open('rb') as stream:
        intervals = []
        for member in archive.infolist():
            if member.compress_type != 0:
                raise ValueError('Only the original stored ZIP is supported')
            stream.seek(member.header_offset + 26)
            name_len, extra_len = struct.unpack('<HH', stream.read(4))
            start = member.header_offset + 30 + name_len + extra_len
            if member.filename.startswith('checkpoint/') and member.file_size > 1024**2:
                intervals.append((start, start + member.file_size, member.filename))
        for index in FIXES:
            start = (index - 1) * BLOCK
            end = min(index * BLOCK, SIZE)
            stream.seek(start)
            expected = checked(stream.read(end - start), end - start, part_hashes[index - 1])
            segments = []
            cursor = start
            while cursor < end:
                item = next((x for x in intervals if x[0] <= cursor < x[1]), None)
                if item:
                    stop = min(end, item[1])
                    segment = {'path': item[2][len('checkpoint/'):],
                               'offset': cursor - item[0], 'file_bytes': item[1] - item[0]}
                else:
                    stop = min([x[0] for x in intervals if x[0] > cursor] + [end])
                    stop = min(stop, end)
                    segment = {'inline': base64.b64encode(expected[cursor-start:stop-start]).decode()}
                data = expected[cursor-start:stop-start]
                segment.update(bytes=len(data), sha256=digest(data))
                segments.append(segment)
                cursor = stop
            recipe['parts'].append({'index': index, 'bytes': len(expected),
                                    'sha256': digest(expected), 'segments': segments})
    # Independent reconstruction from extracted local assets checks ZIP offsets.
    for part in recipe['parts']:
        blocks = []
        for segment in part['segments']:
            if 'inline' in segment:
                data = base64.b64decode(segment['inline'])
            else:
                with (repo / 'resources/prot2chat/checkpoint' / segment['path']).open('rb') as stream:
                    stream.seek(segment['offset'])
                    data = stream.read(segment['bytes'])
            blocks.append(checked(data, segment['bytes'], segment['sha256']))
        checked(b''.join(blocks), part['bytes'], part['sha256'])
    output = repo / 'deliverables/prot2chat_range_repair_20261106.pyz'
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for name, data in [('__main__.py', Path(__file__).read_bytes()),
                           ('recipe.json', json.dumps(recipe, separators=(',', ':')).encode())]:
            member = ZipInfo(name, (2026, 11, 6, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            archive.writestr(member, data)
    data = buffer.getvalue()
    if output.exists() and output.read_bytes() != data:
        raise FileExistsError('Different launcher already exists')
    if not output.exists():
        output.write_bytes(data)
    print(json.dumps({'launcher': str(output), 'bytes': len(data), 'sha256': digest(data),
                      'parts_reconstructed_locally': len(recipe['parts']),
                      'replacement_bytes': sum(x['bytes'] for x in recipe['parts'])}))


def recipe():
    with ZipFile(sys.argv[0]) as archive:
        value = json.loads(archive.read('recipe.json'))
    if (value['archive_bytes'], value['archive_sha256'], value['revision']) != (SIZE, SHA, REVISION):
        raise ValueError('Wrong frozen archive identity')
    if [x['index'] for x in value['parts']] != list(FIXES):
        raise ValueError('Wrong replacement inventory')
    return value


def fetch_segment(segment, opener=urlopen):
    if 'inline' in segment:
        return checked(base64.b64decode(segment['inline']), segment['bytes'], segment['sha256'])
    path = segment['path']
    if not path.startswith('zcw51699/prot2chat/') or '..' in path.split('/'):
        raise ValueError('Source outside the author snapshot')
    start, count, total = segment['offset'], segment['bytes'], segment['file_bytes']
    url = 'https://hf-mirror.com/zcw51699/prot2chat/resolve/' + REVISION + '/' + quote(path)
    request = Request(url, headers={'Range': f'bytes={start}-{start+count-1}', 'Accept-Encoding': 'identity'})
    with opener(request, timeout=60) as response:
        if response.headers.get('Content-Encoding', 'identity') != 'identity':
            raise ValueError('Encoded response refused')
        if response.status == 206:
            if response.headers.get('Content-Range') != f'bytes {start}-{start+count-1}/{total}':
                raise ValueError('Wrong HTTP range; no replacement installed')
            data = response.read(count + 1)
        elif response.status == 200 and total <= 16 * 1024**2:
            whole = response.read(total + 1)
            if len(whole) != total:
                raise ValueError('Small source length differs')
            data = whole[start:start+count]
        else:
            raise ValueError('Server did not honor a bounded byte-range request')
    return checked(data, count, segment['sha256'])


def fetch(value):
    if CACHE.is_symlink():
        raise ValueError('Symlinked cache refused')
    CACHE.mkdir(exist_ok=True)
    for part in value['parts']:
        path = CACHE / (str(part['index']) + '.bin')
        if path.is_symlink():
            raise ValueError('Symlinked replacement refused')
        if path.exists():
            checked(path.read_bytes(), part['bytes'], part['sha256'])
        else:
            data = b''.join(fetch_segment(segment) for segment in part['segments'])
            checked(data, part['bytes'], part['sha256'])
            with path.open('xb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        print('VERIFIED_REPLACEMENT', part['index'], part['bytes'], part['sha256'], flush=True)
    print('RANGE_FETCH_COMPLETE', len(value['parts']), flush=True)


def inventory(value):
    if not SOURCE.is_dir() or SOURCE.is_symlink() or any(x.is_symlink() for x in SOURCE.parents):
        raise ValueError('Source missing or symlinked')
    rows = {}
    for path in SOURCE.iterdir():
        match = PATTERN.fullmatch(path.name)
        if not match or path.is_symlink() or not path.is_file():
            raise ValueError('Ambiguous original upload directory')
        index = int(match[2])
        if index in rows or not 1 <= index <= 3334:
            raise ValueError('Duplicate or unexpected original part')
        rows[index] = (path, match[1])
    for part in value['parts']:
        path = CACHE / (str(part['index']) + '.bin')
        if path.is_symlink():
            raise ValueError('Symlinked replacement')
        checked(path.read_bytes(), part['bytes'], part['sha256'])
        rows[part['index']] = (path, part['sha256'])
    if sorted(rows) != list(range(1, 3335)):
        raise ValueError('Additional source parts are missing')
    for index, (path, sha) in rows.items():
        if path.stat().st_size != min(BLOCK, SIZE - (index - 1) * BLOCK):
            raise ValueError('Additional original part is truncated: ' + str(index))
    return rows


def save_exclusive(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def submit(value):
    inventory(value)
    if TARGET.exists() or COMPLETE.exists() or SUBMISSION.exists():
        raise ValueError('Archive or recovery receipt already exists; inspect before retrying')
    queue = subprocess.check_output(['squeue', '-h', '-u', os.environ['USER'], '-o', '%i|%j'], text=True)
    if 'pb_native_upload_recover' in queue:
        raise ValueError('An upload recovery is already active')
    app = Path(sys.argv[0]).resolve()
    wrap = shlex.join([sys.executable, str(app), 'merge', '--launcher-sha256', file_hash(app)])
    command = ['sbatch', '--parsable', '--account=free', '--partition=freecpuQ', '--qos=normal',
               '--nodes=1', '--ntasks=1', '--cpus-per-task=2', '--mem=1G', '--time=00:30:00',
               '--job-name=pb_native_upload_recover_20261106', '--chdir=' + str(HOME),
               '--output=' + str(HOME / 'pb_native_upload_recover.%j.out'),
               '--error=' + str(HOME / 'pb_native_upload_recover.%j.err'), '--wrap', wrap]
    save_exclusive(SUBMISSION, {'status': 'submission_attempted', 'CPU_only': True, 'command': command})
    reply = subprocess.check_output(command, text=True).strip()
    if not re.fullmatch(r'\d+(?:;[\w.-]+)?', reply):
        raise ValueError('Unknown scheduler reply; check queue before retrying')
    receipt = {'status': 'submitted', 'job_id': reply.split(';')[0], 'CPU_only': True,
               'launcher_sha256': file_hash(app), 'method': 'pinned_public_ranges_20261106'}
    with tempfile.TemporaryDirectory(dir=HOME, prefix='.pb_range_receipt_') as work:
        path = Path(work) / 'submission.json'
        save_exclusive(path, receipt)
        os.replace(path, SUBMISSION)
    print('Submitted CPU recovery job', receipt['job_id'], flush=True)


def merge(value):
    rows = inventory(value)
    if TARGET.exists() or TARGET.is_symlink() or COMPLETE.exists():
        raise ValueError('Existing output preserved')
    if shutil.disk_usage(HOME).free < SIZE + 1024**3:
        raise ValueError('Insufficient free space for a verified archive')
    combined = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=HOME, prefix='.pb_range_merge_') as work:
        output = Path(work) / 'archive.tmp'
        with output.open('xb') as stream:
            for index in range(1, 3335):
                path, sha = rows[index]
                before = path.stat()
                data = checked(path.read_bytes(), min(BLOCK, SIZE - (index-1)*BLOCK), sha)
                after = path.stat()
                if path.is_symlink() or (before.st_size, before.st_mtime_ns, before.st_ino) != (
                        after.st_size, after.st_mtime_ns, after.st_ino):
                    raise ValueError('Source changed during reading')
                stream.write(data)
                combined.update(data)
                if index % 250 == 0:
                    print('VERIFIED_PARTS', index, '/ 3334', flush=True)
            stream.flush()
            os.fsync(stream.fileno())
        if output.stat().st_size != SIZE or combined.hexdigest() != SHA:
            raise ValueError('Full original archive identity differs; no archive published')
        os.link(output, TARGET)
    result = {'status': 'recovered_verified_stream', 'target': str(TARGET), 'bytes': SIZE,
              'sha256': SHA, 'parts_verified': 3334, 'existing_parts_verified': 3326,
              'patch_indices': list(FIXES), 'original_chunks_retained': True,
              'slurm_job_id': os.environ['SLURM_JOB_ID'], 'method': 'pinned_public_ranges_20261106'}
    save_exclusive(COMPLETE, result)
    print('RECOVERY_VERIFIED', json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('build', 'fetch', 'submit', 'merge'))
    parser.add_argument('--launcher-sha256')
    args = parser.parse_args()
    if args.action == 'build':
        build(Path(__file__).resolve().parents[1])
        return
    if Path.home().resolve() != HOME or os.environ.get('USER') != HOME.name:
        raise ValueError('Use the authorized CSU account')
    value = recipe()
    if args.action == 'fetch':
        fetch(value)
    elif args.action == 'submit':
        submit(value)
    else:
        if not os.environ.get('SLURM_JOB_ID', '').isdigit() or file_hash(Path(sys.argv[0])) != args.launcher_sha256:
            raise ValueError('The submitted CPU allocation and launcher identity are required')
        merge(value)


if __name__ == '__main__':
    main()
