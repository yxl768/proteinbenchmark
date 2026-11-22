"""Read-only job progress and an optional evidence bundle for this experiment only."""
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

BASE = Path.home()
E6 = BASE / 'e6_four_arms_20261111'
QA = BASE / 'remaining_qa_20261111'
OUT = BASE / 'remaining_monitor_20261113'
ARMS = ['single_state', 'paired', 'paired_plus_invariance', 'paired_plus_evidence']


def read(path):
    if not path.exists(): return None
    return json.loads(path.read_text())


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = dict(time_utc=datetime.now(timezone.utc).isoformat(), e6={}, qa={})
    for arm in ARMS:
        d = E6 / 'results' / arm
        runtime = read(d / 'runtime.json') or {}
        r = dict(status=read(d / 'status.json'), loaded_seconds=runtime.get('loaded_seconds'),
                 job=runtime.get('job'), base_responses=len(list((d / 'base/responses').glob('*.json'))), seeds={})
        for seed in (7, 17, 27):
            sd = d / ('seed_' + str(seed)); training = read(sd / 'training.json') or {}
            updates = training.get('updates', [])
            r['seeds'][str(seed)] = dict(updates=len(updates), last_loss=updates[-1]['loss'] if updates else None,
                training_seconds=sum(x['seconds'] for x in updates), responses=len(list((sd / 'responses').glob('*.json'))),
                trained=read(sd / 'trained.json'), completion=read(sd / 'completion.json'))
        report['e6'][arm] = r
    report['qa'] = dict(runtime=read(QA / 'results/runtime.json'),
        responses=len(list((QA / 'results/responses').glob('*.json'))), completion=read(QA / 'results/completion.json'))
    submissions = {'e6': read(E6 / 'submission.json'), 'qa': read(QA / 'submission.json')}
    report['job_ids'] = {k: v['job'] if v else None for k, v in submissions.items()}
    ids = ','.join(x.split(';')[0] for x in report['job_ids'].values() if x)
    for label, cmd in [('queue', ['squeue', '-h', '-j', ids, '-o', '%i|%T|%M|%R']),
                       ('accounting', ['sacct', '-n', '-P', '-j', ids, '--format=JobID,State,ExitCode,Elapsed,AllocCPUS,AllocTRES'])]:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=20)
        report[label] = dict(code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
    OUT.mkdir(exist_ok=True)
    text = json.dumps(report, ensure_ascii=True, allow_nan=False)
    (OUT / 'progress.json').write_text(text + '\n')
    compact = dict(time_utc=report['time_utc'], job_ids=report['job_ids'], queue=report['queue']['stdout'],
        e6={a: dict(status=r['status'], loaded_seconds=r['loaded_seconds'], base_responses=r['base_responses'],
                  seeds={s: {k: v[k] for k in ('updates', 'responses', 'last_loss')} for s, v in r['seeds'].items()}) for a, r in report['e6'].items()},
        qa_responses=report['qa']['responses'], qa_complete=report['qa']['completion'] is not None)
    print(json.dumps(compact, ensure_ascii=True, allow_nan=False), flush=True)
    if '--bundle' in sys.argv:
        # Runner exports are atomically replaced, so their contents are internally consistent snapshots.
        paths = [(E6 / (a + '_results.zip'), a + '_results.zip') for a in ARMS]
        paths += [(QA / 'remaining_qa_results.zip', 'remaining_qa_results.zip')]
        receipts = []
        tmp = OUT / 'results_bundle.tmp'
        with ZipFile(tmp, 'w', ZIP_STORED) as z:
            for path, name in paths:
                if path.exists():
                    raw = path.read_bytes(); z.writestr(name, raw)
                    receipts.append(dict(name=name, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
            z.writestr('progress.json', text)
            z.writestr('submission_receipts.json', json.dumps(submissions))
            z.writestr('archive_receipts.json', json.dumps(receipts))
        archive = OUT / 'results_bundle.zip'; tmp.replace(archive)
        digest = sha(archive); (OUT / 'results_bundle.sha256').write_text(digest + '\n')
        print('EVIDENCE_BUNDLE', archive, archive.stat().st_size, digest, flush=True)


if __name__ == '__main__': main()
