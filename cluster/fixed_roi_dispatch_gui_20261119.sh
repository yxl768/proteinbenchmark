#!/bin/bash
#SBATCH --account=free
#SBATCH --partition=freecpuQ
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --job-name=pb_roi_stage19
set -euo pipefail
cd /public/home/hpc8205250602
python3 - <<'PY'
from pathlib import Path
import hashlib,json,os,subprocess,shlex,zipfile
home=Path.home()
p=home/"fixed_roi_blind_qa_20261119.zip"
assert p.stat().st_size==316924
assert hashlib.sha256(p.read_bytes()).hexdigest()=="38ff1a3befaf0636941ecd164eeb5107d10740d1ce4f3ecf6093024f0201e507"
z=zipfile.ZipFile(str(p));assert z.testzip() is None
assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in z.namelist())
d=home/"fixed_roi_blind_qa_20261119"
assert not d.exists(),"Do not overwrite an earlier experiment"
d.mkdir();z.extractall(str(d))
for name,h in json.loads((d/"packet.lock.json").read_text())["files"].items():
    assert hashlib.sha256((d/name).read_bytes()).hexdigest()==h,name
(d/"stage_completion.json").write_text(json.dumps(dict(packet_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),controller_job=os.environ["SLURM_JOB_ID"],complete=True)))
print("ROI_PACKET_ALL_HASHES_VERIFIED",flush=True)
subprocess.check_call([str(home/"proteinvlm_smoke/.venv/bin/python"),str(d/"runner.py"),"submit"])
roi_job=json.loads((d/"submission.json").read_text())["job"].split(";")[0]
collector=d/"collector.py"
collector.write_text('"""Archive only complete research outputs, with independent scheduler evidence."""\nimport argparse\nimport hashlib\nimport json\nimport os\nfrom pathlib import Path\nimport subprocess\nimport time\nfrom zipfile import ZipFile,ZIP_DEFLATED\n\n\ndef sha(path):\n    h=hashlib.sha256()\n    with Path(path).open(\'rb\') as f:\n        for b in iter(lambda:f.read(4<<20),b\'\'):h.update(b)\n    return h.hexdigest()\n\n\ndef main(mode):\n    home=Path.home()\n    if mode==\'native_position\':\n        root=home/\'native_position_ablation_20261119\';expected=42;shards=[0];job=\'20569634\';stem=\'np19_position_results\'\n    else:\n        root=home/\'fixed_roi_blind_qa_20261119\';expected=36;shards=list(range(6));stem=\'roi19_continuous_results\'\n        job=json.loads((root/\'submission.json\').read_text())[\'job\'].split(\';\')[0]\n    lock=json.loads((root/\'packet.lock.json\').read_text())\n    for name,h in lock[\'files\'].items():assert sha(root/name)==h,name\n    requests=[json.loads(s) for s in (root/\'requests.jsonl\').read_text().splitlines()]\n    assert len(requests)==expected\n    request_ids={r[\'request_id\'] for r in requests};found=set();runtimes=[]\n    for shard in shards:\n        out=root/\'results\'/str(shard)\n        status=json.loads((out/\'status.json\').read_text());assert status[\'status\']==\'completed\'\n        completion=json.loads((out/\'completion.json\').read_text())\n        wanted=sum(r.get(\'shard\',0)==shard for r in requests)\n        assert completion[\'requests\']==completion[\'actual_files\']==wanted\n        runtime=json.loads((out/\'runtime.json\').read_text());runtimes.append(runtime)\n        for p in (out/\'responses\').glob(\'*.json\'):\n            r=json.loads(p.read_text());assert r[\'request_id\']==p.stem and p.stem not in found\n            assert r[\'job\']==runtime[\'job\'];found.add(p.stem)\n        assert not (out/\'failure.json\').exists()\n    assert found==request_ids\n    runtime_ids={str(r[\'job\']) for r in runtimes}\n    columns=[\'JobIDRaw\',\'JobID\',\'State\',\'ExitCode\',\'ElapsedRaw\',\'AllocCPUS\',\'Start\',\'End\',\'TimelimitRaw\']\n    command=[\'sacct\',\'-j\',job,\'-X\',\'-n\',\'-P\',\'--format=JobIDRaw,JobID%32,State,ExitCode,ElapsedRaw,AllocCPUS,Start,End,TimelimitRaw\']\n    for attempt in range(12):\n        raw=subprocess.check_output(command,universal_newlines=True)\n        records=[dict(zip(columns,line.strip().split(\'|\'))) for line in raw.splitlines() if line.strip()]\n        own=[r for r in records if r[\'JobIDRaw\'] in runtime_ids]\n        if len(own)==len(runtime_ids) and all(r[\'State\']==\'COMPLETED\' and r[\'ExitCode\']==\'0:0\' for r in own):break\n        time.sleep(5)\n    else:raise RuntimeError(\'Persistent scheduler completion evidence not yet available: \'+raw)\n    receipt=dict(job=job,mode=mode,response_count=expected,shards=shards,sacct=raw,sacct_command=command,accounting=own,\n        allocated_cpu_hours=sum(int(r[\'ElapsedRaw\'])*int(r[\'AllocCPUS\'])/3600 for r in own),gpu_hours=0,\n        collector_job=os.environ.get(\'SLURM_JOB_ID\'),collector_sha256=sha(__file__),complete=True)\n    (root/\'collection_receipt.json\').write_text(json.dumps(receipt,indent=2)+\'\\n\')\n    files={}\n    for name in lock[\'files\']:files[name]=root/name\n    files[\'packet.lock.json\']=root/\'packet.lock.json\'\n    files[\'collection_receipt.json\']=root/\'collection_receipt.json\'\n    files[\'collector.py\']=Path(__file__)\n    for name in [\'submission.json\',\'stage_completion.json\']:\n        if (root/name).exists():files[name]=root/name\n    for p in sorted((root/\'results\').rglob(\'*.json\')):files[p.relative_to(root).as_posix()]=p\n    if mode==\'native_position\':\n        for ext in [\'log\',\'err\']:\n            p=home/(\'position.\'+job+\'.\'+ext)\n            if p.exists():files[\'logs/\'+p.name]=p\n    else:\n        for p in sorted(root.glob(\'slurm.\'+job+\'_*.log\')):files[\'logs/\'+p.name]=p\n    manifest={n:dict(bytes=p.stat().st_size,sha256=sha(p)) for n,p in files.items()}\n    archive=home/(stem+\'.zip\');tmp=home/(stem+\'.tmp\')\n    assert not archive.exists(),\'Do not silently replace an already delivered archive\'\n    with ZipFile(str(tmp),\'w\',ZIP_DEFLATED) as z:\n        for n,p in sorted(files.items()):z.write(str(p),n)\n        z.writestr(\'archive_manifest.json\',json.dumps(dict(files=manifest),indent=2)+\'\\n\')\n    with ZipFile(str(tmp)) as z:assert z.testzip() is None\n    tmp.rename(archive)\n    final=dict(receipt,archive=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),files=len(files)+1)\n    (home/(stem+\'.receipt.json\')).write_text(json.dumps(final,indent=2)+\'\\n\')\n    print(json.dumps(final),flush=True)\n\n\nif __name__==\'__main__\':\n    p=argparse.ArgumentParser();p.add_argument(\'mode\',choices=[\'native_position\',\'roi\']);a=p.parse_args();main(a.mode)\n')
assert hashlib.sha256(collector.read_bytes()).hexdigest()=="83fce47366da43d48262b26045cc52193cfbfc6b1a164c5d317b354b8c7b17f5"
receipts=[]
for mode,dependency in [("native_position","20569634"),("roi",roi_job)]:
    args=["sbatch","--parsable","--account=free","--partition=freecpuQ","--qos=normal","--nodes=1","--ntasks=1","--cpus-per-task=1","--mem=2G","--time=00:05:00","--dependency=afterok:"+dependency,"--job-name=pb_collect_"+mode,"--chdir="+str(home),"--output="+str(home/("collect_"+mode+".%j.log")),"--wrap="+" ".join(shlex.quote(s) for s in ["python3",str(collector),mode])]
    job=subprocess.check_output(args,universal_newlines=True).strip()
    receipts.append(dict(mode=mode,job=job,dependency=dependency,command=args))
(d/"collection_submissions.json").write_text(json.dumps(receipts,indent=2)+"\n")
print("GENERATIONS_ARRAY",roi_job,"COLLECTION_JOBS",json.dumps(receipts),flush=True)
PY
