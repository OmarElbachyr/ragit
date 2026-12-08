#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

LOG_DIR="$PROJECT_ROOT/logs/benchmark"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/benchmark_for_paper_$(date +%Y%m%d_%H%M%S).log"
GPU_ID="${GPU_ID:-0}"

cd "$PROJECT_ROOT"

nohup env CUDA_VISIBLE_DEVICES="$GPU_ID" \
    python -u "$PROJECT_ROOT/scripts/experiments/run_benchmark_for_paper.py" \
    > "$LOG_FILE" 2>&1 &

PID=$!

echo "Started paper benchmark (PID $PID)."
echo "Physical GPU: $GPU_ID"
echo "Log file: $LOG_FILE"
echo "Press Ctrl+C to stop viewing logs; the benchmark will continue."
echo "============================================================"

tail -f "$LOG_FILE"
