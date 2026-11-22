#!/usr/bin/env bash
set -euo pipefail
task_root=/public/home/hpc8205250602
task_project="$task_root/conformation_grounding_followup_20261008"
task_python="$task_root/proteinvlm_smoke/.venv/bin/python"
task_model="$task_root/proteinvlm_smoke/models/qwen35_9b"
cd "$task_project"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
"$task_python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1'
for task_mode in fixed_tools agent; do
  task_name="qwen35_csu_${task_mode}_16"
  "$task_python" -m conformation_grounding.run --backend "hf_${task_mode}" --model "$task_model" \
    --name "$task_name" --request-set experiments/diagnostic_v2/request_set.lock.json \
    --variants coordinates --max-questions 16 --max-input-tokens 4096 --max-new-tokens 512
  "$task_python" -m conformation_grounding.evaluate --run "$task_name"
  "$task_python" -m conformation_grounding.extended_metrics --run "$task_name"
done
