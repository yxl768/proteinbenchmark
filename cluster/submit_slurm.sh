#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT_DIR:?Set PROJECT_DIR}"
: "${MODEL_PATH:?Set MODEL_PATH}"
: "${PARTITION:?Set the actual GPU PARTITION supplied by the center}"
if ! command -v sbatch >/dev/null 2>&1; then
  printf 'sbatch not found; inspect the actual scheduler before using this template.\n' >&2
  exit 2
fi
mkdir -p "$PROJECT_DIR/runs/cluster_logs"
task_options=(--job-name=protein-grounding --partition="$PARTITION" \
  --nodes=1 --ntasks=1 --cpus-per-task="${CPUS:-8}" --gres="${GPU_GRES:-gpu:1}" \
  --mem="${MEMORY:-64G}" --time="${WALLTIME:-01:00:00}" \
  --chdir="$PROJECT_DIR" --export=ALL \
  --output="$PROJECT_DIR/runs/cluster_logs/%j.out" \
  --error="$PROJECT_DIR/runs/cluster_logs/%j.err")
if [[ -n "${ACCOUNT:-}" ]]; then
  task_options+=(--account="$ACCOUNT")
fi
if [[ -n "${QOS:-}" ]]; then
  task_options+=(--qos="$QOS")
fi
sbatch "${task_options[@]}" "$PROJECT_DIR/cluster/gpu_job.sh"
