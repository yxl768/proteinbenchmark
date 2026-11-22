#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT_DIR:?Set PROJECT_DIR to the uploaded project directory}"
: "${MODEL_PATH:?Set MODEL_PATH to an existing local checkpoint directory}"
task_python="${PYTHON_EXE:-python}"
task_run_name="${RUN_NAME:-qwen35_smoke}"
task_max_questions="${MAX_QUESTIONS:-12}"
task_variants="${VARIANTS:-coordinates,sequence_only,facts,se3,renumber,missing_atom,dual,dual_swapped,identical}"
cd "$PROJECT_DIR"
if [[ ! -d "$MODEL_PATH" ]]; then
  printf 'MODEL_PATH does not exist; no model download will be started.\n' >&2
  exit 2
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
"$task_python" -m conformation_grounding.run --backend hf --model "$MODEL_PATH" \
  --name "$task_run_name" --max-questions "$task_max_questions" --variants "$task_variants" \
  --max-input-tokens 4096 --max-new-tokens 512
"$task_python" -m conformation_grounding.evaluate --run "$task_run_name"
