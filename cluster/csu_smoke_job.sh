#!/usr/bin/env bash
# Uses a dedicated project directory and reads the existing checkpoint/environment.
set -euo pipefail
task_root=/public/home/hpc8205250602
task_project="$task_root/conformation_grounding_pilot_20261008"
task_python="$task_root/proteinvlm_smoke/.venv/bin/python"
task_model="$task_root/proteinvlm_smoke/models/qwen35_9b"
task_archive="$task_root/pilot_cluster_bundle_v2.zip"
if [[ ! -x "$task_python" || ! -d "$task_model" || ! -f "$task_archive" ]]; then
  printf 'Required existing environment, checkpoint, or archive missing.\n' >&2
  exit 2
fi
if [[ ! -e "$task_project" ]]; then
  mkdir "$task_project"
  "$task_python" -m zipfile -e "$task_archive" "$task_project"
elif [[ ! -f "$task_project/runs/pilot_v1/dataset.lock.json" ]]; then
  printf 'Refusing to write into an unrelated existing directory.\n' >&2
  exit 2
fi
cd "$task_project"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
"$task_python" -c 'import torch; print("CUDA", torch.cuda.is_available(), "GPUs", torch.cuda.device_count(), "TORCH", torch.__version__)'
"$task_python" -m conformation_grounding.run --backend hf --model "$task_model" \
  --name qwen35_csu_smoke2 --max-questions 2 --max-input-tokens 4096 --max-new-tokens 512
"$task_python" -m conformation_grounding.evaluate --run qwen35_csu_smoke2
"$task_python" -m conformation_grounding.report
