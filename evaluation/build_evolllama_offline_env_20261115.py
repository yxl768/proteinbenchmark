"""Package public offline wheels separately from frozen scientific requests."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    wheelhouse=ROOT/'resources/native_multichain_20261115/evolllama/wheelhouse'
    script=ROOT/'cluster/evolllama_stage4_20261115.py'
    manifest=ROOT/'experiments/evolllama_native_20261115/model_manifest.json'
    exp=ROOT/'experiments/evolllama_recovery4_20261115';exp.mkdir(exist_ok=True)
    wheels=sorted(wheelhouse.glob('*.whl'));assert len(wheels)==20
    lock=dict(stage_script_sha256=sha(script),model_manifest_sha256=sha(manifest),native_runner_sha256=sha(ROOT/'cluster/evolllama_native_20261115.py'),
              wheels={p.name:sha(p) for p in wheels})
    (exp/'stage4.lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    amendment=dict(reason='Compute DNS and login-node outbound network failures. Use public offline wheels and later exact pinned model files.',
        changes='Isolated Python 3.11 environment; read-only parent torch path; offline pip. Existing QA job dependency updated only after separate exact weight verification.',
        unchanged=['Scientific requests','Scientific scorer','Native model runner','Model manifest','All model parameters','CPU FP32 greedy configuration'],
        new_training=False,gpu_seconds=0)
    (exp/'amendment.json').write_text(json.dumps(amendment,indent=2)+'\n')
    archive=ROOT/'deliverables/evolllama_offline_env_20261115.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
        z.write(script,'stage4.py');z.write(exp/'stage4.lock.json','stage4.lock.json');z.write(exp/'amendment.json','stage4_amendment.json')
        for p in wheels:z.write(p,'wheelhouse/'+p.name)
    installer='''import hashlib,json,subprocess,zipfile
from pathlib import Path
root=Path.home()/'native_evolllama_20261115'
archive=Path.home()/'evolllama_offline_env_20261115.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==ARCHIVE_SHA
assert root.is_dir()
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 for item in z.infolist():
  path=(root/item.filename).resolve();assert path.is_relative_to(root.resolve())
  data=z.read(item)
  if path.exists():assert path.read_bytes()==data,item.filename
  else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
python=Path.home()/'proteinvlm_smoke/.venv/bin/python'
subprocess.run([str(python),'-B',str(root/'stage4.py'),'submit','environment'],check=True)
'''.replace('ARCHIVE_SHA',repr(sha(archive)))
    dest=ROOT/'deliverables/ee.py';dest.write_text(installer,encoding='utf8')
    record=dict(archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,installer_sha256=sha(dest),installer_bytes=dest.stat().st_size)
    (exp/'package_receipt.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))


if __name__=='__main__':main()
