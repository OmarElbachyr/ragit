#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

LOG_DIR="$PROJECT_ROOT/logs/parsing"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/parse_pdfs_$(date +%Y%m%d_%H%M%S).log"

nohup python -u "$PROJECT_ROOT/scripts/experiments/parse_pdfs.py" \
    > "$LOG_FILE" 2>&1 &

PID=$!

echo "Started PDF parsing (PID $PID)."
echo "Log file: $LOG_FILE"
echo "Press Ctrl+C to stop viewing logs; parsing will continue."
echo "============================================================"

tail -f "$LOG_FILE"