"""Operational recovery: stdlib downloads and the unchanged frozen native QA packet."""
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    old = ROOT / 'cluster/evolllama_stage_20261115.py'
    code = old.read_text(encoding='utf8')
    replacements = [
        ('    import requests', '    import urllib.request'),
        ("with requests.get(url,headers={'Range':f'bytes={start}-{stop}'},stream=True,timeout=(30,180)) as response:\n                response.raise_for_status()\n                if response.status_code==206:",
         "request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{stop}','User-Agent':'proteinbenchmark-reproducibility/1.0'})\n            with urllib.request.urlopen(request,timeout=180) as response:\n                if response.status==206:"),
        ("else:assert start==0 and response.status_code==200", "else:assert start==0 and response.status==200"),
        ("for chunk in response.iter_content(1<<20):", "for chunk in iter(lambda:response.read(1<<20),b''):"),
        ("'stage.lock.json'", "'stage2.lock.json'"),
        ("'stage_status.json'", "'stage2_status.json'"),
        ("'stage_submission.json'", "'stage2_submission.json'"),
        ("'stage_failure.json'", "'stage2_failure.json'"),
        ("'stage.%j.log'", "'stage2.%j.log'"),
        ("--job-name=pb_evolllama_stage", "--job-name=pb_evolllama_stage2"),
        ("save(ROOT/'stage_completion.json',result);", "save(ROOT/'stage2_completion.json',result);save(ROOT/'stage_completion.json',result);"),
    ]
    for before, after in replacements:
        assert before in code, before
        code = code.replace(before, after)
    compile(code, 'stage2.py', 'exec')
    dest = ROOT / 'cluster/evolllama_stage2_20261115.py'
    dest.write_text(code, encoding='utf8', newline='\n')
    exp = ROOT / 'experiments/evolllama_recovery_20261115'
    exp.mkdir(exist_ok=True)
    manifest = ROOT / 'experiments/evolllama_native_20261115/model_manifest.json'
    lock = dict(stage_script_sha256=sha(dest), model_manifest_sha256=sha(manifest))
    amendment = dict(date='2026-11-15', previous_stage_job='20549712',
        failure="ModuleNotFoundError: No module named 'requests'; zero verified downloads and zero QA generations",
        change='Use Python standard-library urllib with default TLS verification, identical pinned URLs/byte ranges/SHA-256 checks, same isolated version-pinned environment. No changes to model files, scientific inputs, native runner, generation settings, or scorer.',
        stage_script_sha256=sha(dest), original_stage_script_sha256=sha(old), model_manifest_sha256=sha(manifest),
        native_archive_sha256=sha(ROOT/'deliverables/evolllama_native_20261115.zip'),
        submission='Submit unchanged native runner afterok to the recovered stage job. Preserve original failure and submission evidence.',
        account='free', partition='freecpuQ', expected_gpu_seconds=0)
    (exp/'amendment.json').write_text(json.dumps(amendment,indent=2)+'\n',encoding='utf8')
    (exp/'stage2.lock.json').write_text(json.dumps(lock,indent=2)+'\n',encoding='utf8')
    monitor=(ROOT/'deliverables/em.py').read_text(encoding='utf8')
    monitor=monitor.replace("'stage_submission.json','qa_submission.json'", "'stage_submission.json','stage2_submission.json','qa_submission.json'")
    monitor=monitor.replace("glob('stage_*.json')", "glob('stage*.json')")
    monitor=monitor.replace("experiments_snapshot.zip", "experiments_snapshot_v2.zip")
    archive=ROOT/'deliverables/evolllama_recovery_20261115.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        with ZipFile(ROOT/'deliverables/evolllama_native_20261115.zip') as native:
            for name in native.namelist(): z.writestr(name,native.read(name))
        z.writestr('stage2.py',code)
        z.writestr('monitor2.py',monitor)
        z.write(exp/'amendment.json','stage2_amendment.json')
        z.write(exp/'stage2.lock.json','stage2.lock.json')
    installer='''"""Deploy verified recovery and submit only once; no paid GPU use."""
import base64,hashlib,io,json,shlex,subprocess,sys
from pathlib import Path,PurePosixPath
from zipfile import ZipFile
ROOT=Path.home()/'native_evolllama_20261115'
PAYLOAD=__PAYLOAD__
raw=base64.b64decode(PAYLOAD);assert hashlib.sha256(raw).hexdigest()==__SHA__
with ZipFile(io.BytesIO(raw)) as z:
    assert len(z.namelist())==len(set(z.namelist()))
    for name in z.namelist():
        assert not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts
        p=ROOT/name;content=z.read(name);p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():assert p.read_bytes()==content,'Existing file differs: '+name
        else:p.write_bytes(content)
if len(sys.argv)>1 and sys.argv[1]=='status':
    subprocess.run([sys.executable,str(ROOT/'monitor2.py')],check=True);sys.exit(0)
python=str(Path.home()/'proteinvlm_smoke/.venv/bin/python')
subprocess.run([python,'-B',str(ROOT/'stage2.py'),'submit'],check=True)
dest=ROOT/'qa_submission.json'
if dest.exists():print('QA_ALREADY_SUBMITTED',json.loads(dest.read_text())['job']);sys.exit(0)
dependency=json.loads((ROOT/'stage2_submission.json').read_text())['job'].split(';')[0];assert dependency.isdecimal()
args=['sbatch','--parsable','--account=free','--partition=freecpuQ','--qos=normal','--nodes=1','--ntasks=1','--cpus-per-task=32',
      '--mem=96G','--time=06:00:00','--array=0-2','--job-name=pb_evolllama_native','--dependency=afterok:'+dependency,
      '--chdir='+str(ROOT),'--output='+str(ROOT/'native.%A_%a.log'),
      '--wrap='+shlex.quote(str(ROOT/'env/bin/python'))+' -B '+shlex.quote(str(ROOT/'native.py'))+' run']
job=subprocess.check_output(args,universal_newlines=True).strip()
record=dict(job=job,command=args,expected_gpu_seconds=0,stage_job=dependency,operational_amendment_sha256=hashlib.sha256((ROOT/'stage2_amendment.json').read_bytes()).hexdigest())
tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(record,indent=2)+'\\n');tmp.replace(dest)
print('QA_SUBMITTED',job,'DEPENDENCY',dependency)
'''
    installer=installer.replace('__PAYLOAD__',repr(base64.b64encode(archive.read_bytes()).decode())).replace('__SHA__',repr(sha(archive)))
    compile(installer,'er.py','exec')
    script=ROOT/'deliverables/er.py';script.write_text(installer,encoding='utf8',newline='\n')
    print(json.dumps(dict(archive_sha256=sha(archive),installer_sha256=sha(script),installer_bytes=script.stat().st_size,stage2_sha256=sha(dest))))


if __name__=='__main__':main()
