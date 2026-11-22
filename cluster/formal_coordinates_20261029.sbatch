#!/usr/bin/env bash
#SBATCH --job-name=pb_formal_coordinates_20261029
#SBATCH --account=free
#SBATCH --partition=gpu2Q
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:tesla:1
#SBATCH --mem=64G
#SBATCH --time=06:25:00
#SBATCH --chdir=/public/home/hpc8205250602/formal_coordinates_20261029_v3
#SBATCH --output=/public/home/hpc8205250602/pb_formal_coordinates_repair.%j.out
#SBATCH --error=/public/home/hpc8205250602/pb_formal_coordinates_repair.%j.err
set -euo pipefail
task_home=/public/home/hpc8205250602
task_python="$task_home/proteinvlm_smoke/.venv/bin/python"
task_root="$task_home/formal_coordinates_20261029_v3"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
"$task_python" -m conformation_grounding.extension_runner_20261027 verify --root "$task_root"
"$task_python" "$task_root/extension_budget_check_20261027.py" --gpus 1 --wall-seconds 23100 --output "$task_root/accounting_before.json"
"$task_python" - <<'PY'
import os,subprocess
queue=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'],text=True)
assert not [s for s in queue.splitlines() if 'pb_formal_coordinates' in s and s.split('|')[0]!=os.environ['SLURM_JOB_ID']], 'Duplicate formal allocation'
import torch
assert torch.cuda.is_available() and torch.cuda.device_count()==1
print('FORMAL_REPAIR_PREFLIGHT_PASSED',torch.cuda.get_device_name(0),flush=True)
PY
"$task_python" -m conformation_grounding.extension_runner_20261027 execute --root "$task_root" --name qwen35_9b_heldout_coordinates_20261027 --model "$task_home/proteinvlm_smoke/models/qwen35_9b" --wall-seconds 22500
