"""Package label-free CPU inference and a reviewable idempotent deploy command."""
import base64
import json
import shlex
from zipfile import ZipFile, ZIP_DEFLATED
from conformation_grounding.io import ROOT, load, dump, sha256, read_jsonl

EXP = ROOT / 'experiments/md_reaudit_20261114/compositional_qa_v2'
OUT = ROOT / 'review/md_reaudit_20261114/compositional_qa_v2'
runner = ROOT / 'cluster/compositional_qa_cpu_20261114.py'
source = ROOT / 'cluster/atcase_qa_cpu_20261113.py'
text = source.read_text(encoding='utf8')
changes = {
    'NAME="pb_atcase_qa_20261113"': 'NAME="pb_composition_20261114"\nSHARD=int(os.environ.get("SLURM_ARRAY_TASK_ID","0"))',
    'out=ROOT/"results";dst=ROOT/"remaining_qa_results.zip";tmp=dst.with_suffix(".tmp")':
    'out=ROOT/("results_"+str(SHARD));dst=ROOT/("compositional_results_"+str(SHARD)+".zip");tmp=dst.with_suffix(".tmp")',
    'out=ROOT/"results";out.mkdir(exist_ok=True)': 'out=ROOT/("results_"+str(SHARD));out.mkdir(exist_ok=True)',
    'rows=[json.loads(s) for s in (ROOT/"requests.jsonl").read_text().splitlines()]':
    'all_rows=[json.loads(s) for s in (ROOT/"requests.jsonl").read_text().splitlines()]\n    rows=[r for i,r in enumerate(all_rows) if i%2==SHARD]',
    'args=["sbatch","--parsable",': 'args=["sbatch","--parsable","--array=0-1",',
    '"--output="+str(ROOT/"slurm.%j.log")': '"--output="+str(ROOT/"slurm.%A_%a.log")',
}
for old, new in changes.items():
    assert text.count(old) == 1, old
    text = text.replace(old, new)
if runner.exists():
    assert runner.read_text(encoding='utf8') == text
else:
    runner.write_text(text, encoding='utf8')
protocol = load(EXP / 'protocol.json')
audit = load(OUT / 'input_audit.json')
assert audit['passed'] and audit['requests_sha256'] == sha256(EXP / 'requests.jsonl')
checks = load(OUT / 'scoring_checks.json')
assert checks['passed']
assert audit['scorer_sha256'] == checks['script_sha256'] == sha256(ROOT / 'evaluation/compositional_audit_20261114.py')
base = ROOT / 'deliverables/formal_coordinates_20261029_v3/checkpoint_expected.json'
lock = dict(base_revision=protocol['base_revision'], requests_sha256=sha256(EXP / 'requests.jsonl'),
    runner_sha256=sha256(runner), protocol_sha256=sha256(EXP / 'protocol.json'), evaluator_labels_in_packet=False,
    shards=2, total_requests=len(read_jsonl(EXP / 'requests.jsonl')), independent_input_audit_sha256=sha256(OUT / 'input_audit.json'))
dump(EXP / 'packet.lock.json', lock)
files = {runner: 'runner.py', EXP / 'requests.jsonl': 'requests.jsonl', EXP / 'protocol.json': 'protocol.json',
         EXP / 'packet.lock.json': 'packet.lock.json', base: 'base.lock.json'}
archive = ROOT / 'deliverables/compositional_qa_20261114.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
    for path, name in files.items():
        z.write(path, name)
deploy = '''import hashlib,io,json,pathlib,zipfile,subprocess
root=pathlib.Path.home()
b=(root/'e6_cpu_profile_20261110/compositional_qa_20261114.zip').read_bytes()
assert hashlib.sha256(b).hexdigest()==ARCHIVE_HASH
p=root/'compositional_qa_20261114'
p.mkdir(exist_ok=True)
z=zipfile.ZipFile(io.BytesIO(b))
assert set(z.namelist())==EXPECTED_NAMES
for name in z.namelist():
    f=p/name
    data=z.read(name)
    if f.exists(): assert f.read_bytes()==data
    else: f.write_bytes(data)
if (p/'submission.json').exists(): print('ALREADY_SUBMITTED',json.loads((p/'submission.json').read_text())['job'])
else: subprocess.check_call([str(root/'proteinvlm_smoke/.venv/bin/python'),str(p/'runner.py'),'submit'])
'''.replace('ARCHIVE_HASH', repr(sha256(archive))).replace('EXPECTED_NAMES', repr(set(files.values())))
command = 'python3 -c ' + shlex.quote(deploy)
(ROOT / 'deliverables/compositional_qa_20261114_deploy.txt').write_text(command, encoding='utf8')
# An alternate direct terminal transfer, supplied as a file for review; never sent to a third party automatically.
encoded = base64.b64encode(archive.read_bytes()).decode()
bootstrap = "import base64,pathlib; p=pathlib.Path.home()/'e6_cpu_profile_20261110/compositional_qa_20261114.zip'; data=base64.b64decode("+repr(encoded)+"); assert not p.exists() or p.read_bytes()==data; p.write_bytes(data)"
(ROOT / 'deliverables/compositional_qa_20261114_terminal_upload.txt').write_text('python3 -c '+shlex.quote(bootstrap), encoding='utf8')
dump(OUT / 'packet_receipt.json', dict(archive=str(archive.relative_to(ROOT)), bytes=archive.stat().st_size,
    sha256=sha256(archive), members=list(files.values()), requests=lock['total_requests'],
    terminal_upload_command_bytes=len(bootstrap), submitted=False,
    rule='submitted=false records packaging time only; a later scheduler receipt is required to claim submission.'))
print('PACKAGED', archive.stat().st_size, sha256(archive), 'TERMINAL_CHARS', len(bootstrap))
