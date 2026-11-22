"""Freeze an execution-only recovery after a failed prefill equivalence check."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
RETRIES = {
    1: {
        "suffix": "",
        "chunks": (512, 256),
        "reason": "Original shard0 failed the frozen logit equivalence check before any formal answer. Original shard1 is retained and continues.",
        "selection": "Try512 then256 on the same2051/3073-token prefixes; retain every failure; choose the first passing candidate before any formal QA. If neither passes, abort.",
        "status_roots": "(ORIGINAL,ROOT)",
        "installer": "ff2.py",
    },
    2: {
        "suffix": "2",
        "chunks": (2048,),
        "reason": "Original shard0 and job20549680 (512/256 chunks) failed before any formal answer. Larger2048 chunks are an execution-only recovery; no tolerance changes. Original shard1 continues.",
        "selection": "Try2048 on the same2051/3073-token prefixes (both exceed the chunk size). Both logits and greedy tokens must pass the original tolerances before any formal QA; otherwise abort.",
        "status_roots": "(ORIGINAL,Path.home()/'fab_pocket_retry_20261115',ROOT)",
        "installer": "ff3.py",
    },
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(attempt=1):
    retry = RETRIES[attempt]
    suffix = retry["suffix"]
    directory = f"fab_pocket_retry{suffix}_20261115"
    chunks = retry["chunks"]
    original = ROOT / "cluster/fab_pocket_cpu_20261115.py"
    dest = ROOT / "cluster" / f"{directory}.py"
    exp = ROOT / "experiments/fab_pocket_qa_20261115"
    out = ROOT / "experiments" / directory
    out.mkdir(exist_ok=True)
    code = original.read_text(encoding='utf8')
    changes = [
        ("NAME='pb_fab_pocket_20261115'", f"NAME='pb_fab_retry{suffix}_20261115'"),
        ("CHUNK=1024", f"CHUNK={chunks[0]}\nCHUNK_CANDIDATES={repr(chunks).replace(' ', '')}"),
        ("def run(shard):", "def run(shard):\n    global CHUNK\n    assert shard==0"),
        ("assert sha(__file__)==lock['runner_sha256']", "amendment=load(ROOT/'amendment.json')\n    assert sha(__file__)==amendment['runner_sha256']\n    assert lock['runner_sha256']==amendment['original_runner_sha256']\n    assert lock['requests_sha256']==amendment['requests_sha256'] and lock['protocol_sha256']==amendment['protocol_sha256']"),
        ("validate_prefill(model,processor,validation_row,out,torch)", "attempts=[]\n    for CHUNK in CHUNK_CANDIDATES:\n        check_dir=out/('prefill_candidate_'+str(CHUNK));check_dir.mkdir(exist_ok=True)\n        try:\n            validate_prefill(model,processor,validation_row,check_dir,torch)\n        except AssertionError as exc:\n            attempts.append(dict(chunk=CHUNK,passed=False,error=str(exc)))\n            save(check_dir/'failure.json',attempts[-1]);continue\n        attempts.append(dict(chunk=CHUNK,passed=True))\n        save(out/'prefill_validation.json',load(check_dir/'prefill_validation.json'));break\n    else:raise RuntimeError('All prespecified prefill candidates failed the unchanged tolerances')\n    save(out/'prefill_selection.json',dict(candidates=list(CHUNK_CANDIDATES),attempts=attempts,selected=CHUNK))\n    runtime.update(prefill_chunk_size=CHUNK,amendment_sha256=sha(ROOT/'amendment.json'))\n    save(out/'runtime.json',runtime)"),
        ("'--array=0-1'", "'--array=0'"),
        ("for name in ('submission.json','packet.lock.json','input_audit.json'):", "for name in ('submission.json','packet.lock.json','input_audit.json','amendment.json'):"),
    ]
    for before, after in changes:
        assert code.count(before) == 1, before
        code = code.replace(before, after)
    if dest.exists():
        assert dest.read_text(encoding='utf8') == code
    else:
        dest.write_text(code, encoding='utf8', newline='\n')
    lock = json.loads((exp/'packet.lock.json').read_text())
    amendment = dict(date='2026-11-15', original_job='20549670', failed_allocation='20549671', shard=0,
        reason=retry["reason"],
        original_runner_sha256=sha(original), runner_sha256=sha(dest), requests_sha256=lock['requests_sha256'],
        protocol_sha256=lock['protocol_sha256'], prefill_chunk_candidates=list(chunks), rtol=1e-4, atol=.002,
        selection=retry["selection"],
        unchanged='All6frozen requests, targets, full atom inputs, model revision and weights, greedy256-token output cap, and geometric scoring remain unchanged. This run executes only the3missing shard0requests.',
        expected_gpu_seconds=0, account='free', partition='freecpuQ')
    ap = out/'amendment.json'
    if ap.exists():
        assert json.loads(ap.read_text()) == amendment
    else:
        ap.write_text(json.dumps(amendment,indent=2)+'\n',encoding='utf8')
    archive = ROOT / "deliverables" / f"{directory}.zip"
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        z.write(dest,'runner.py');z.write(ap,'amendment.json')
        with ZipFile(ROOT/'deliverables/fab_pocket_qa_20261115.zip') as original_zip:
            for name in ('requests.jsonl','protocol.json','packet.lock.json','input_audit.json','base.lock.json'):
                z.writestr(name,original_zip.read(name))
    installer = '''"""Idempotent execution-only Fab recovery and combined evidence export."""
import base64,hashlib,io,json,subprocess,sys,time
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path.home()/__RETRY_DIRECTORY__
ORIGINAL=Path.home()/'fab_pocket_qa_20261115'
ARCHIVE_SHA=__ARCHIVE_SHA__
PAYLOAD=__PAYLOAD__
def main():
    if len(sys.argv)>1 and sys.argv[1]=='status':
        monitor={'observed_epoch':time.time(),'runs':{}}
        for root in __STATUS_ROOTS__:
            job=json.loads((root/'submission.json').read_text())['job'].split(';')[0];assert job.isdecimal()
            run={'job':job,'shards':{}};monitor['runs'][root.name]=run
            for name,cmd in [('queue',['squeue','-h','-j',job,'-o','%i|%T|%M|%R']),('accounting',['sacct','-n','-P','-X','-j',job,'-o','JobIDRaw,JobID,State,ExitCode,ElapsedRaw,AllocCPUS,End'])]:
                p=subprocess.run(cmd,universal_newlines=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                run[name]={'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
                print(root.name,name,p.stdout.strip())
            for d in sorted((root/'results').glob('*')):
                if not d.is_dir():continue
                status=json.loads((d/'status.json').read_text()) if (d/'status.json').exists() else None
                failure=json.loads((d/'failure.json').read_text()) if (d/'failure.json').exists() else None
                complete=json.loads((d/'completion.json').read_text()) if (d/'completion.json').exists() else None
                count=len(list((d/'responses').glob('*.json')))
                run['shards'][d.name]={'status':status,'failure':failure,'completion':complete,'responses':count}
                print('SHARD',d.name,'RESPONSES',count,'COMPLETE',bool(complete),'STATUS',json.dumps(status),'FAILED',bool(failure))
        (ROOT/'combined_monitor.json').write_text(json.dumps(monitor,indent=2)+'\\n')
        dst=Path.home()/'fab_all_snapshot.zip';tmp=dst.with_suffix('.tmp')
        with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
            for root in __STATUS_ROOTS__:
                for p in sorted(root.rglob('*.json')):z.write(p,root.name+'/'+p.relative_to(root).as_posix())
                for p in sorted(root.glob('slurm.*.log')):z.write(p,root.name+'/'+p.relative_to(root).as_posix())
        tmp.replace(dst);print('EXPORT',dst.name,dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest());return
    raw=base64.b64decode(PAYLOAD);assert hashlib.sha256(raw).hexdigest()==ARCHIVE_SHA
    ROOT.mkdir(exist_ok=True)
    with ZipFile(io.BytesIO(raw)) as z:
        expected={'runner.py','amendment.json','requests.jsonl','protocol.json','packet.lock.json','input_audit.json','base.lock.json'}
        assert set(z.namelist())==expected and len(z.namelist())==len(expected)
        for name in z.namelist():
            p=ROOT/name;content=z.read(name)
            if p.exists():assert p.read_bytes()==content,'Existing file differs: '+name
            else:p.write_bytes(content)
    if (ROOT/'submission.json').exists():print('ALREADY_SUBMITTED',json.loads((ROOT/'submission.json').read_text())['job']);return
    subprocess.run([str(Path.home()/'proteinvlm_smoke/.venv/bin/python'),'-B',str(ROOT/'runner.py'),'submit'],check=True)
if __name__=='__main__':main()
'''
    installer = (
        installer.replace("__RETRY_DIRECTORY__", repr(directory))
        .replace("__STATUS_ROOTS__", retry["status_roots"])
        .replace("__ARCHIVE_SHA__", repr(sha(archive)))
        .replace("__PAYLOAD__", repr(base64.b64encode(archive.read_bytes()).decode()))
    )
    script = ROOT / "deliverables" / retry["installer"]
    compile(installer, script.name, "exec")
    compile(code, str(dest), "exec")
    script.write_text(installer, encoding="utf-8", newline="\n")
    print(json.dumps(dict(archive_sha256=sha(archive),installer_sha256=sha(script),runner_sha256=sha(dest),installer_bytes=script.stat().st_size)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, choices=RETRIES, default=1)
    main(parser.parse_args().attempt)
