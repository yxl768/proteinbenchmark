#!/usr/bin/env bash
set -euo pipefail
task_project=/public/home/hpc8205250602/conformation_grounding_followup_20261008
task_work="$task_project/resources/prot2chat_native"
task_python="$task_work/venv/bin/python"
if [[ ! -f "$task_work/staging.json" || ! -x "$task_python" ]]; then
  printf 'Native weights or isolated environment not ready; refusing GPU work.\n' >&2; exit 2
fi
cd "$task_project"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$task_python" -m conformation_grounding.run --backend prot2chat --prot2chat-root "$task_work" \
 --name prot2chat_csu_native_v1 --request-set experiments/prot2chat_native_v1/request_set.lock.json \
 --max-input-tokens 4096 --max-new-tokens 512
"$task_python" -m conformation_grounding.evaluate --run prot2chat_csu_native_v1
"$task_python" -m conformation_grounding.extended_metrics --run prot2chat_csu_native_v1
