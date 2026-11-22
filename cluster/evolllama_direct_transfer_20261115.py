"""Transport the frozen weight archive and invoke the audited free-CPU workflow."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

URL = '__TRANSFER_URL__'
SIZE = 18843264747
SHA = '44fcfec3f71ffbba894b7c754ea35529df931f0fe5f1b7205473a7a0def5a0ef'
INSTALLER_SHA = '33f37de987f50e82d950ea7afb01ab57681d6d8c0fd5805e0836e6db3549bd2f'
ROOT = Path.home() / 'native_evolllama_20261115'
ARCHIVE = Path.home() / 'evolllama_fixed_weights_20261115.zip'
PARTIAL = ARCHIVE.with_suffix('.zip.direct6_unverified')
STATUS = ROOT / 'stage6_transfer_status.json'
RECEIPT = ROOT / 'stage6_transfer_submission.json'


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def installer():
    path = Path.home() / 'ew.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == INSTALLER_SHA
    return path


def fetch():
    started = time.time()
    installer()
    assert not ARCHIVE.exists() and PARTIAL.exists() and PARTIAL.stat().st_size == 0
    command = ['curl', '--noproxy', '*', '--fail', '--show-error', '--silent',
               '--connect-timeout', '10', '--max-time', '2400', '--retry', '2',
               '--retry-delay', '2', '--continue-at', '-', '--output', str(PARTIAL), URL]
    process = subprocess.Popen(command)
    while True:
        code = process.poll()
        size = PARTIAL.stat().st_size
        save(STATUS, dict(status='transferring', pid=os.getpid(), curl_pid=process.pid,
                         bytes=size, expected_bytes=SIZE, expected_sha256=SHA,
                         started_epoch=started, observed_epoch=time.time()))
        if code is not None:
            assert code == 0, 'curl exit ' + str(code)
            break
        time.sleep(5)
    assert PARTIAL.stat().st_size == SIZE and not ARCHIVE.exists()
    PARTIAL.rename(ARCHIVE)
    record = dict(status='download_complete_unverified', bytes=SIZE, expected_sha256=SHA,
                  started_epoch=started, ended_epoch=time.time(),
                  scope='Full archive downloaded. SHA and per-file read-back verification are required in stage5; no QA result claimed.')
    save(ROOT / 'stage6_transfer_completion.json', record)
    save(STATUS, record)
    # The unchanged, SHA-pinned installer verifies every scientific lock,
    # submits verification on freecpuQ, and makes QA depend on its success.
    command = [str(Path.home() / 'proteinvlm_smoke/.venv/bin/python'), str(installer()), 'submit']
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True)
    save(ROOT / 'stage6_submit_result.json', dict(command=command, returncode=result.returncode,
                                                output=result.stdout, observed_epoch=time.time()))
    print(result.stdout, flush=True)
    assert result.returncode == 0


def start():
    installer()
    assert not ARCHIVE.exists() and not PARTIAL.exists() and not RECEIPT.exists()
    assert URL.startswith('http://') and '__' not in URL
    with PARTIAL.open('xb'):
        pass
    with (ROOT / 'stage6_transfer.log').open('x') as log:
        process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'fetch'],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    record = dict(pid=process.pid, archive_bytes=SIZE, archive_sha256=SHA,
                  installer_sha256=INSTALLER_SHA,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  started_epoch=time.time(), scope='Transfer on login node; all model verification and inference use authorized freecpuQ, zero GPU.')
    save(RECEIPT, record)
    print('TRANSFER_STARTED', process.pid, flush=True)


if __name__ == '__main__':
    try:
        assert len(sys.argv) == 2 and sys.argv[1] in ('start', 'fetch')
        globals()[sys.argv[1]]()
    except BaseException as exc:
        save(ROOT / 'stage6_transfer_failure.json', dict(error=repr(exc), observed_epoch=time.time()))
        raise
