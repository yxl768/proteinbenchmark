#!/usr/bin/env bash
#SBATCH --job-name=pb_strong_profile_20261027
#SBATCH --account=free
#SBATCH --partition=gpu2Q
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:tesla:2
#SBATCH --mem=96G
#SBATCH --time=00:15:00
#SBATCH --chdir=/public/home/hpc8205250602/strong_evaluation_20261027
#SBATCH --output=/public/home/hpc8205250602/pb_strong_profile.%j.out
#SBATCH --error=/public/home/hpc8205250602/pb_strong_profile.%j.err
set -euo pipefail
task_base=/public/home/hpc8205250602
task_python="$task_base/proteinvlm_smoke/.venv/bin/python"
"$task_python" "$task_base/extension_budget_check_20261027.py" --gpus 2 --wall-seconds 900 --output accounting_before.json
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
"$task_python" -m conformation_grounding.extension_runner_20261027 execute --name qwen35_27b_development_diagnostic --model "$task_base/qwen35_27b_20261027" --wall-seconds 780
