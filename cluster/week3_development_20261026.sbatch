#!/usr/bin/env bash
#SBATCH --job-name=proteinbenchmark_week3_v1
#SBATCH --account=free
#SBATCH --partition=gpu2Q
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:tesla:1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --chdir=/public/home/hpc8205250602
#SBATCH --output=/public/home/hpc8205250602/proteinbenchmark_week3.%j.out
#SBATCH --error=/public/home/hpc8205250602/proteinbenchmark_week3.%j.err
set -euo pipefail
task_home=/public/home/hpc8205250602
task_python="$task_home/proteinvlm_smoke/.venv/bin/python"
task_model="$task_home/proteinvlm_smoke/models/qwen35_9b"
task_root="$task_home/week3_development_20261026"
"$task_python" - <<'PY'
import hashlib,json,os,re,subprocess,zipfile
from pathlib import Path
home=Path('/public/home/hpc8205250602')
archive=home/'week3_development_20261026.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='7db69cc4f423707fb302faf93b0bc458948bc70bb292e7620b555b445812208a','Archive changed'
root=home/'week3_development_20261026'
assert not root.exists(),'New deployment only; inspect prior job before resuming'
jobs=['20355919','20356371','20356979','20357098','20357505','20366838']
raw=subprocess.check_output(['sacct','-X','-S','2026-10-01','-j',','.join(jobs),'-n','-P','--format=JobIDRaw,State,ElapsedRaw,AllocTRES,Start,End,ExitCode'],text=True)
records=[]
for line in raw.splitlines():
    f=line.split('|')
    if len(f)<7 or f[0] not in jobs:continue
    m=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',f[3])
    count=int(m.group(1)) if m else sum(map(int,re.findall(r'(?:^|,)gres/gpu:[^=,]+=(\d+)',f[3])))
    assert f[1]=='COMPLETED' and f[6]=='0:0',f
    records.append(dict(job_id=f[0],state=f[1],elapsed_seconds=int(f[2]),allocated_gpus=count,gpu_seconds=int(f[2])*count))
assert len(records)==len(jobs) and {r['job_id'] for r in records}==set(jobs),'Missing historical allocation records'
prior=sum(r['gpu_seconds'] for r in records)
assert abs(prior/3600-3.922222222222222)<1e-8,'Historical ledger changed; re-audit required'
assert prior+5400<=8*3600,'GPU hard reservation exceeds total budget'
queued=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'],text=True)
other=[s for s in queued.splitlines() if 'proteinbenchmark_week3' in s and s.split('|')[0]!=os.environ['SLURM_JOB_ID']]
assert not other,'Duplicate Week3 jobs present'
root.mkdir()
with zipfile.ZipFile(archive) as z:
    for name in z.namelist():
        assert (root/name).resolve().is_relative_to(root.resolve()),'Unsafe archive path'
    z.extractall(root)
(root/'accounting_before.json').write_text(json.dumps(dict(source='sacct -X main allocations; no job steps',jobs=records,prior_GPU_hours=prior/3600,new_job_hard_cap_GPU_hours=1.5,total_reserved_upper_GPU_hours=(prior+5400)/3600,job_id=os.environ['SLURM_JOB_ID'],API_spend_USD=0),indent=2)+'\n')
(root/'job_environment.json').write_text(json.dumps({k:os.environ.get(k) for k in ['SLURM_JOB_ID','SLURM_JOB_NODELIST','SLURM_CPUS_PER_TASK','CUDA_VISIBLE_DEVICES']},indent=2)+'\n')
print('DEPLOYMENT_AND_BUDGET_CHECK_PASSED',prior/3600,flush=True)
PY
cd "$task_root"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
finalize() {
  "$task_python" -m conformation_grounding.week3 export --root "$task_root"
}
trap finalize EXIT
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$task_python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print("GPU",torch.cuda.get_device_name(0),"TORCH",torch.__version__,flush=True)'
"$task_python" -m conformation_grounding.week3 execute --root "$task_root" --model "$task_model"
