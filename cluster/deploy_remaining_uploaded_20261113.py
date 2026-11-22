"""Reviewed task-only deployment; transfer payload is injected by the browser terminal."""
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

data=(Path(__file__).resolve().parent / 'continue_and_atcase_20261113.zip').read_bytes()
assert len(data)==27670
assert hashlib.sha256(data).hexdigest()=='ccd9cfb248f75d64c4756dc58e90e7f5c8da102a0e4e6a99f6c7b7baf0c91521'
base=Path.home()


def put(path,raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_bytes()==raw,'Refuse conflicting existing task file: '+str(path)
    else:path.write_bytes(raw)


put(base/'e6_cpu_profile_20261110/continue_and_atcase_20261113.zip',data)
outer=ZipFile(io.BytesIO(data))
assert set(outer.namelist())=={'atcase_qa_20261113.zip','e6_continue_20261113.py','continuation_protocol.json'}
e6=base/'e6_four_arms_20261111'
amendment=json.loads(outer.read('continuation_protocol.json'))
assert hashlib.sha256((e6/'runner.py').read_bytes()).hexdigest()==amendment['original_runner_sha256']
assert hashlib.sha256(outer.read('e6_continue_20261113.py')).hexdigest()==amendment['runner_sha256']
assert hashlib.sha256((e6/'protocol.json').read_bytes()).hexdigest()==amendment['original_protocol_sha256']
for name in ('e6_continue_20261113.py','continuation_protocol.json'):put(e6/name,outer.read(name))
qa=base/'atcase_qa_20261113'
packet=outer.read('atcase_qa_20261113.zip')
assert hashlib.sha256(packet).hexdigest()=='b5e91a47cfb174da371d03e9899e4196c25128042b8773114f5de87bfdead848'
inner=ZipFile(io.BytesIO(packet))
assert set(inner.namelist())=={'runner.py','requests.jsonl','protocol.json','packet.lock.json','base.lock.json'}
for name in inner.namelist():put(qa/name,inner.read(name))
python=str(base/'proteinvlm_smoke/.venv/bin/python')
for directory,runner,receipt in ((qa,'runner.py','submission.json'),(e6,'e6_continue_20261113.py','continuation_submission.json')):
    if not (directory/receipt).exists():subprocess.check_call([python,str(directory/runner),'submit'])
    print('VERIFIED_SUBMISSION',directory.name,json.loads((directory/receipt).read_text())['job'],flush=True)
