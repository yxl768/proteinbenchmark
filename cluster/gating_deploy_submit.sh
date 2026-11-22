#!/usr/bin/env bash
#SBATCH --partition=freecpuQ
#SBATCH --qos=normal
#SBATCH --account=free
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=none
#SBATCH --time=00:10:00
set -euo pipefail
/public/home/hpc8205250602/proteinvlm_smoke/.venv/bin/python - <<'PY'
import hashlib, json, pathlib, subprocess, zipfile
root = pathlib.Path('/public/home/hpc8205250602')
archive = root/'gating_cluster_v1.zip'
expected = 'cc88aa6aa9d1cab9a714821c04969c619de6d30c944d02ade452e7e7be06954f'
assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected, 'Archive mismatch'
project = root/'conformation_gating_20261011'
assert not project.exists(), 'Refuse to overwrite an existing deployment'
ids = ['20355919','20356371','20356979','20357098','20357505']
raw = subprocess.check_output(['sacct','-n','-P','-j',','.join(ids),'--format=JobIDRaw,JobName%80,State,ElapsedRaw,AllocTRES%160'], text=True)
records = {}
for line in raw.splitlines():
    fields = line.strip().split('|')
    if fields[0] in ids:
        assert fields[2] == 'COMPLETED', 'Prior job state changed'
        ngpu = 2 if fields[0] == '20355919' else 1
        assert 'gres/gpu:tesla='+str(ngpu) in fields[4], 'GPU allocation changed'
        records[fields[0]] = {'elapsed_seconds': int(fields[3]), 'gpus': ngpu}
assert set(records) == set(ids), 'Incomplete accounting'
hours = sum(v['elapsed_seconds']*v['gpus']/3600 for v in records.values())
assert hours + 1 <= 8, 'GPU budget exceeded'
active = subprocess.check_output(['squeue','-h','-u','hpc8205250602','-o','%i|%j'], text=True)
assert not any('conformation_gating_qwen35' in x or 'conformation_grounding_qwen35' in x for x in active.splitlines()), 'Duplicate active model job'
with zipfile.ZipFile(archive) as z:
    for info in z.infolist():
        target = (project/info.filename).resolve()
        assert target.is_relative_to(project.resolve()), 'Unsafe member path'
        assert (info.external_attr >> 16) & 0o170000 != 0o120000, 'Symlink member'
    project.mkdir()
    z.extractall(project)
script = project/'cluster/gate_cluster_job.sh'
result = subprocess.check_output(['sbatch','--parsable','--job-name=conformation_gating_qwen35_v1','--partition=gpu2Q','--qos=normal','--account=free','--nodes=1','--ntasks=1','--cpus-per-task=8','--gres=gpu:tesla:1','--time=01:00:00','--chdir='+str(project),'--output='+str(project/'gating.%j.out'),'--error='+str(project/'gating.%j.err'),str(script)], text=True).strip()
record = {'job_id': result, 'prior_jobs': records, 'prior_gpu_hours': hours, 'reserved_maximum_gpu_hours': 1, 'total_budget_gpu_hours': 8, 'api_budget_usd': 0, 'bundle_sha256': expected, 'formal_test_used': False}
(project/'submission.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record), flush=True)
PY
