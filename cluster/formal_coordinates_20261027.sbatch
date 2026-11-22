#!/usr/bin/env bash
#SBATCH --job-name=pb_formal_coordinates_20261027
#SBATCH --account=free
#SBATCH --partition=gpu2Q
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:tesla:1
#SBATCH --mem=64G
#SBATCH --time=06:25:00
#SBATCH --chdir=/public/home/hpc8205250602
#SBATCH --output=/public/home/hpc8205250602/pb_formal_coordinates.%j.out
#SBATCH --error=/public/home/hpc8205250602/pb_formal_coordinates.%j.err
set -euo pipefail
task_home=/public/home/hpc8205250602
task_python="$task_home/proteinvlm_smoke/.venv/bin/python"
task_root="$task_home/formal_coordinates_20261027_v2"
task_model="$task_home/proteinvlm_smoke/models/qwen35_9b"
"$task_python" - <<'PY'
import hashlib,json,os,re,subprocess,zipfile
from pathlib import Path
home=Path('/public/home/hpc8205250602'); root=home/'formal_coordinates_20261027_v2'
archive=home/'formal_coordinates_20261027_v2.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='02e7e9b04eb66618f3cb67f22b2e40331216c3a99d64b98909d4cd0459f7a9b4','Archive changed'
assert not root.exists(),'Fresh deployment only; audit previous allocation before resume'
ids=['20355919','20356371','20356979','20357098','20357505','20366838','20433962']
raw=subprocess.check_output(['sacct','-X','-S','2026-10-01','-j',','.join(ids),'-n','-P','--format=JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode'],text=True)
records=[]
for line in raw.splitlines():
    f=line.split('|')
    if len(f)<5 or f[0] not in ids: continue
    m=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',f[3])
    count=int(m.group(1)) if m else sum(map(int,re.findall(r'(?:^|,)gres/gpu:[^=,]+=(\d+)',f[3])))
    assert f[1]=='COMPLETED' and f[4]=='0:0',f
    records.append(dict(job_id=f[0],elapsed_seconds=int(f[2]),GPUs=count,gpu_seconds=int(f[2])*count))
assert len(records)==len(ids) and {r['job_id'] for r in records}==set(ids)
prior=sum(r['gpu_seconds'] for r in records)
assert prior==17443,'Historical ledger differs; stop for audit'
assert prior+23100<=13.98*3600,'Hard reservation exceeds authorized budget'
queue=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'],text=True)
assert not [s for s in queue.splitlines() if 'pb_formal_coordinates' in s and s.split('|')[0]!=os.environ['SLURM_JOB_ID']],'Duplicate submission'
root.mkdir()
with zipfile.ZipFile(archive) as z:
    for name in z.namelist(): assert (root/name).resolve().is_relative_to(root.resolve()),'Unsafe ZIP'
    z.extractall(root)
(root/'accounting_before.json').write_text(json.dumps(dict(source='sacct -X allocations; no steps',jobs=records,prior_GPU_seconds=prior,new_hard_cap_GPU_seconds=23100,total_authorized_GPU_hours=13.98,job_id=os.environ['SLURM_JOB_ID'],API_spend_USD=0),indent=2)+'\n')
print('FORMAL_DEPLOYMENT_AND_BUDGET_PASSED',flush=True)
PY
cd "$task_root"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
trap '"$task_python" -m conformation_grounding.extension_runner_20261027 export --root "$task_root"' EXIT
"$task_python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0),flush=True)'
"$task_python" -m conformation_grounding.extension_runner_20261027 execute --root "$task_root" --name qwen35_9b_heldout_coordinates_20261027 --model "$task_model" --wall-seconds 22500
