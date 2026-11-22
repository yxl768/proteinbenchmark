#!/usr/bin/env bash
#SBATCH --job-name=pb_native_week3_profile_20261029
#SBATCH --account=free
#SBATCH --partition=gpu2Q
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:tesla:2
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --chdir=/public/home/hpc8205250602/week3_native_20261029
#SBATCH --output=/public/home/hpc8205250602/pb_native_week3_profile.%j.out
#SBATCH --error=/public/home/hpc8205250602/pb_native_week3_profile.%j.err
set -euo pipefail
task_base=/public/home/hpc8205250602
task_python="$task_base/conformation_gating_native_20261011/native_venv/bin/python"
task_root="$task_base/week3_native_20261029"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
"$task_python" - <<'PY'
import os, subprocess
rows = subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'],text=True).splitlines()
duplicates = [r for r in rows if r.split('|')[0] != os.environ['SLURM_JOB_ID'] and 'pb_native_week3_' in r]
assert not duplicates, 'Another Week 3 native-model allocation is active; do not overlap profile/resume jobs'
PY
"$task_python" "$task_root/extension_budget_check_20261027.py" --gpus 2 --wall-seconds 900 --output "$task_root/accounting_before.json"
"$task_python" -m conformation_grounding.week3_native_20261029 verify --root "$task_root"
"$task_python" -m conformation_grounding.week3_native_20261029 execute --root "$task_root" --assets "$task_base/prot2chat_assets_20261027" --wall-seconds 780
