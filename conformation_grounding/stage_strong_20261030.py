"""Serial, bounded-retry staging of the original pinned Qwen 27B checkpoint.

Existing complete files and .download.part bytes are never overwritten. A short
HTTP read is resumable; a complete file with the wrong SHA is a hard failure.
No inference, uploads, model execution, or duplicate 55 GB archive is performed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import errno
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import ssl
import subprocess
import time
import urllib.error
import urllib.request

from .io import ROOT, stamp

REPO = 'Qwen/Qwen3.5-27B'
REVISION = 'fc05daec18b0a78c049392ed2e771dde82bdf654'
MANIFEST = ROOT / 'resources/extension_discovery_20261008/Qwen_Qwen3.5-27B.json'
MANIFEST_SHA256 = '8985d2915967f17ff31e96af56737a648358f9dd0dc5b9f571cb35f95e179668'
EXPECTED = ROOT / 'deliverables/strong_evaluation_20261027/checkpoint_expected.json'
EXPECTED_SHA256 = 'ff5ed1739e55bd4f4483d11f79eee57817e974a22a87fa69e2dd370db78f70de'
DESTINATION = ROOT / 'resources/qwen35_27b_20261027'
BLOCK = 4 * 1024**2


class IntegrityError(ValueError):
    """Stop and retain all bytes; retries must not hide an integrity failure."""


class EarlyEOF(ConnectionError):
    pass


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''): h.update(block)
    return h.hexdigest()


def partial_path(path):
    return path.with_suffix(path.suffix + '.download.part')


def load_pinned_spec():
    if file_hash(MANIFEST) != MANIFEST_SHA256 or file_hash(EXPECTED) != EXPECTED_SHA256:
        raise IntegrityError('Pinned local manifest changed; stop without downloading')
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    expected = json.loads(EXPECTED.read_text(encoding='utf-8'))
    if (manifest['id'], manifest['sha'], expected['repo_id'], expected['revision']) != (REPO, REVISION, REPO, REVISION):
        raise IntegrityError('Pinned repository/revision differs')
    rows = {r['rfilename']: r for r in manifest['siblings'] if r['rfilename'] != '.gitattributes'}
    if set(rows) != set(expected['files']): raise IntegrityError('Pinned file inventory differs')
    for name, record in expected['files'].items():
        rel = PurePosixPath(name)
        if (rel.is_absolute() or '..' in rel.parts or not rel.parts or '\\' in name or ':' in name or
            rows[name]['size'] != record['bytes'] or not re.fullmatch(r'[0-9a-f]{64}', record['sha256'])):
            raise IntegrityError('Unsafe or changed expected file: ' + name)
        if rows[name].get('lfs', {}).get('sha256', record['sha256']) != record['sha256']:
            raise IntegrityError('Original LFS SHA differs: ' + name)
    return expected


def active_downloaders(processes, current_pid):
    """Ignore our Windows venv launcher ancestor, never unrelated downloads."""
    by_id = {int(p['pid']): p for p in processes}
    ancestors = {current_pid}; cursor = current_pid
    while cursor in by_id:
        parent = int(by_id[cursor].get('ppid', 0))
        if not parent or parent in ancestors: break
        ancestors.add(parent); cursor = parent
    found = []
    for p in processes:
        command = p.get('command') or ''; pid = int(p['pid'])
        versions = re.findall(r'(?:^|\s)-m\s+conformation_grounding\.stage_strong_(20261027|20261030)(?=\s|$)', command)
        versions += re.findall(r'(?:^|[\s"/\\])stage_strong_(20261027|20261030)\.py(?=["\s]|$)', command)
        old = '20261027' in versions
        new = '20261030' in versions
        if pid != current_pid and (old or (new and pid not in ancestors)):
            found.append(pid)
    return found


def ensure_no_other_downloaders():
    if os.name == 'nt':
        script = ("Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object {$_.Name -match '^python(?:w)?(?:[0-9.]+)?\\.exe$'} | "
                  "Select-Object @{n='pid';e={$_.ProcessId}},@{n='ppid';e={$_.ParentProcessId}},"
                  "@{n='command';e={$_.CommandLine}} | ConvertTo-Json -Compress")
        output = subprocess.check_output(['powershell.exe', '-NoProfile', '-Command', script],
            text=True, creationflags=subprocess.CREATE_NO_WINDOW, timeout=30)
        processes = json.loads(output) if output.strip() else []
        if isinstance(processes, dict): processes = [processes]
    else:
        if not Path('/proc').is_dir(): raise RuntimeError('Cannot inspect competing downloaders on this platform')
        processes = []
        for p in Path('/proc').iterdir():
            if not p.name.isdigit(): continue
            try:
                cmd = (p/'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
                if 'python' not in cmd.split(' ', 1)[0].lower(): continue
                status = (p/'status').read_text()
                ppid = int(re.search(r'^PPid:\s*(\d+)', status, re.M).group(1))
                processes.append({'pid': int(p.name), 'ppid': ppid, 'command': cmd})
            except (FileNotFoundError, PermissionError, ProcessLookupError): continue
    other = active_downloaders(processes, os.getpid())
    if other: raise RuntimeError('Another strong-checkpoint downloader is active; stop, do not kill it: '+str(other))


@contextmanager
def download_lock(root):
    """OS lock is released on process exit; the small lock file stays in place."""
    path = root / '.stage_strong_20261030.lock'
    with path.open('a+b') as lock:
        if lock.tell() == 0: lock.write(b'0'); lock.flush()
        lock.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Strong checkpoint staging lock is already held') from exc
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == 'nt': msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.stage30-tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def validate_response(response, offset, size):
    status = response.status
    if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
        raise IntegrityError('Encoded transfer refused; partial preserved')
    if offset or status == 206:
        if status != 206 or response.headers.get('Content-Range') != f'bytes {offset}-{size-1}/{size}':
            raise IntegrityError('Server did not honor exact remaining range; no bytes appended')
    elif status != 200:
        raise IntegrityError('Unexpected HTTP status: '+str(status))
    length = response.headers.get('Content-Length')
    if length is not None and (not length.isdigit() or int(length) != size-offset):
        raise IntegrityError('HTTP length differs from pinned remainder; no bytes appended')


def resumable_download(url, path, size, expected_sha, *, attempts=8, timeout=180,
                       opener=None, sleeper=None, block_size=BLOCK):
    """Append only a validated range. Retry resets/short reads from persisted size."""
    if attempts < 1 or timeout <= 0: raise ValueError('Positive retry and timeout limits required')
    opener = opener or urllib.request.urlopen; sleeper = sleeper or time.sleep
    path = Path(path); part = partial_path(path)
    if path.exists():
        if path.stat().st_size != size or file_hash(path) != expected_sha:
            raise IntegrityError('Existing complete file differs; retained without overwrite: '+path.name)
        return {'bytes': size, 'sha256': expected_sha}
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts+1):
        offset = part.stat().st_size if part.exists() else 0
        if offset > size: raise IntegrityError('Partial exceeds manifest size; retained: '+part.name)
        if offset == size: break
        headers = {'User-Agent': 'ConformationGroundingDevelopment/0.4', 'Accept-Encoding': 'identity'}
        if offset: headers['Range'] = f'bytes={offset}-'
        print('TRANSFER', path.name, 'resume_at', offset, 'attempt', attempt, '/', attempts, flush=True)
        try:
            with opener(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
                validate_response(response, offset, size)
                count = offset
                with part.open('ab' if part.exists() else 'xb') as out:
                    def append(block):
                        nonlocal count
                        if count + len(block) > size: raise IntegrityError('Response exceeds pinned length; retained')
                        out.write(block); count += len(block)
                        if count//(256*1024**2) != (count-len(block))//(256*1024**2):
                            print(path.name, count, '/', size, flush=True)
                    try:
                        while count < size:
                            try: block = response.read(min(block_size, size-count))
                            except http.client.IncompleteRead as exc:
                                if exc.partial: append(exc.partial)
                                raise EarlyEOF('HTTP incomplete read; retained bytes') from exc
                            if not block: raise EarlyEOF(f'Early EOF at {count}/{size}; retained bytes')
                            append(block)
                    finally:
                        out.flush(); os.fsync(out.fileno())
            break
        except IntegrityError:
            raise
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504): raise
            if isinstance(getattr(exc, 'reason', None), ssl.SSLCertVerificationError): raise
            if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EACCES, errno.EROFS, errno.EIO): raise
            print('RETRYABLE', type(exc).__name__, str(exc), flush=True)
            # Bytes might have reached the expected end before an EOF exception.
            if part.exists() and part.stat().st_size == size: break
            if attempt == attempts:
                raise RuntimeError('Retry limit reached; partial retained for later resume: '+part.name) from exc
            sleeper(min(30, 2**attempt))
    if not part.exists() or part.stat().st_size != size:
        raise RuntimeError('Download incomplete; partial retained, no completion receipt')
    if file_hash(part) != expected_sha:
        raise IntegrityError('Complete partial SHA256 differs; retained without redownload: '+part.name)
    if path.exists(): raise IntegrityError('Target appeared during transfer; both files retained')
    if os.name == 'nt': part.rename(path)  # Windows refuses an existing destination.
    else:
        os.link(part, path)  # Atomic no-replace equivalent; only remove verified partial after link.
        part.unlink()
    atomic_json(path.with_suffix(path.suffix+'.source_20261030.json'), {
        'url': url, 'revision': REVISION, 'sha256': expected_sha, 'bytes': size,
        'retrieved_at_utc': stamp(), 'transfer': 'serial bounded retry and verified HTTP range resume'})
    return {'bytes': size, 'sha256': expected_sha}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--attempts', type=int, default=8)
    parser.add_argument('--read-timeout', type=int, default=180)
    args = parser.parse_args()
    if not 1 <= args.attempts <= 12 or not 60 <= args.read_timeout <= 600:
        parser.error('attempts must be 1..12 and read timeout 60..600 seconds')
    spec = load_pinned_spec(); root = DESTINATION; root.mkdir(exist_ok=True)
    with download_lock(root):
        ensure_no_other_downloaders()
        remaining = 0
        for name, record in spec['files'].items():
            path = root/name; available = path if path.exists() else partial_path(path)
            size = available.stat().st_size if available.exists() else 0
            if size > record['bytes']: raise IntegrityError('Existing file exceeds pinned size: '+name)
            remaining += record['bytes'] - size
        if shutil.disk_usage(root).free < remaining + 8*1024**3:
            raise RuntimeError('Insufficient free disk for remaining bytes plus 8 GiB reserve')
        if args.check_only:
            print(json.dumps({'ready_for_serial_resume': True, 'remaining_download_bytes': remaining,
                'files': len(spec['files']), 'repository': REPO, 'revision': REVISION,
                'file_hash_verification_not_yet_performed': True, 'download_started': False}))
            return
        records = {}; progress = root/'staging_progress_20261030.json'
        try:
            for name, record in spec['files'].items():
                ensure_no_other_downloaders()
                url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
                records[name] = resumable_download(url, root/name, record['bytes'], record['sha256'],
                    attempts=args.attempts, timeout=args.read_timeout)
                atomic_json(progress, {'complete': False, 'pid': os.getpid(), 'files': records,
                    'checked_at_utc': stamp(), 'source_manifest_sha256': MANIFEST_SHA256})
            if records != spec['files']: raise IntegrityError('Verified inventory differs; no completion receipt')
            atomic_json(root/'checkpoint_expected.json', {**spec, 'complete': True,
                'checked_at_utc': stamp(), 'source_manifest_sha256': MANIFEST_SHA256,
                'expected_manifest_sha256': EXPECTED_SHA256})
            atomic_json(progress, {'complete': True, 'pid': os.getpid(), 'files': records, 'checked_at_utc': stamp()})
            print('COMPLETE', len(records), 'all lengths and SHA256 verified', flush=True)
        except Exception as exc:
            atomic_json(progress, {'complete': False, 'pid': os.getpid(), 'files': records,
                'checked_at_utc': stamp(), 'error': {'type': type(exc).__name__, 'message': str(exc)},
                'partial_files_preserved': True})
            raise


if __name__ == '__main__': main()
