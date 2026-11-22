#!/usr/bin/env bash
# Run only inside a scheduled single-GPU job; deployment is done on CPU first.
set -euo pipefail
task_project=/public/home/hpc8205250602/conformation_gating_20261011
task_python=/public/home/hpc8205250602/proteinvlm_smoke/.venv/bin/python
task_model=/public/home/hpc8205250602/proteinvlm_smoke/models/qwen35_9b
cd "$task_project"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
"$task_python" -m conformation_grounding.gating_run --backend hf --model "$task_model" --name qwen35_gate_all_v1
"$task_python" -m conformation_grounding.gating_run --backend hf_fixed_tools --model "$task_model" --variants coordinates --name qwen35_gate_fixed_v1
"$task_python" -m conformation_grounding.gating_run --backend hf_agent --model "$task_model" --variants coordinates --name qwen35_gate_agent_v1
"$task_python" -m conformation_grounding.gating_export
