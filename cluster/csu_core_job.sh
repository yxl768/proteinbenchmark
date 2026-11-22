#!/usr/bin/env bash
# One GPU, six-hour hard limit enforced by the companion Slurm submission.
# Reuses the frozen pilot input and reads the existing environment/checkpoint.
set -euo pipefail
task_root=/public/home/hpc8205250602
task_project="$task_root/conformation_grounding_pilot_20261008"
task_python="$task_root/proteinvlm_smoke/.venv/bin/python"
task_model="$task_root/proteinvlm_smoke/models/qwen35_9b"
if [[ ! -x "$task_python" || ! -d "$task_model" || ! -f "$task_project/runs/pilot_v1/dataset.lock.json" ]]; then
  printf 'Required frozen project, existing environment, or checkpoint missing.\n' >&2
  exit 2
fi
cd "$task_project"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$task_python" -c 'import torch; print("CUDA", torch.cuda.is_available(), "GPUs", torch.cuda.device_count(), "TORCH", torch.__version__); assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Exactly one GPU must be allocated"'
"$task_python" -m conformation_grounding.run --backend hf --model "$task_model" \
  --name qwen35_csu_core327 --variants coordinates,sequence_only --max-questions 0 \
  --max-input-tokens 4096 --max-new-tokens 512
"$task_python" -m conformation_grounding.evaluate --run qwen35_csu_core327
"$task_python" -m conformation_grounding.report
