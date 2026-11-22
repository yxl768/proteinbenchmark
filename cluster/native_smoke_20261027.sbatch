#!/usr/bin/env bash
#SBATCH --job-name=pb_native_smoke_20261027
#SBATCH --account=free
#SBATCH --partition=gpu2Q
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:tesla:2
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --chdir=/public/home/hpc8205250602/native_evaluation_20261027
#SBATCH --output=/public/home/hpc8205250602/pb_native_smoke.%j.out
#SBATCH --error=/public/home/hpc8205250602/pb_native_smoke.%j.err
set -euo pipefail
task_base=/public/home/hpc8205250602
task_python="$task_base/conformation_gating_native_20261011/native_venv/bin/python"
"$task_python" "$task_base/extension_budget_check_20261027.py" --gpus 2 --wall-seconds 900 --output accounting_before.json
"$task_python" -c 'import json; assert json.load(open("staging_receipt.json"))["complete"]'
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
"$task_python" -m conformation_grounding.native_run_20261027 --name prot2chat_legacy_development_smoke --assets "$task_base/prot2chat_assets_20261027" --wall-seconds 780
