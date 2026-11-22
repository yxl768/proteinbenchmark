#!/usr/bin/env bash
set -euo pipefail
task_root=/public/home/hpc8205250602
task_project="$task_root/conformation_grounding_followup_20261008"
task_python="$task_root/proteinvlm_smoke/.venv/bin/python"
"$task_python" "$task_root/csu_deploy_agent_v5.py" "$1"
cd "$task_project"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
"$task_python" -m conformation_grounding.run --backend hf_agent --tool-protocol strict_json_v2 \
  --model "$task_root/proteinvlm_smoke/models/qwen35_9b" --name qwen35_csu_agent_strict_v2_16 \
  --request-set experiments/diagnostic_v2/request_set.lock.json --variants coordinates --max-questions 16 \
  --max-input-tokens 4096 --max-new-tokens 512
"$task_python" -m conformation_grounding.evaluate --run qwen35_csu_agent_strict_v2_16
"$task_python" -m conformation_grounding.extended_metrics --run qwen35_csu_agent_strict_v2_16
