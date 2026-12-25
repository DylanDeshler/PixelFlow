#!/bin/bash
# Box 2 queue for DITO_CLASS_HANDOFF.md (class-conditioned DiTo-S, AdamW, from scratch): environment, ImageNet rebuild
# and verification, the handoff's tests, then its resumable controller. Every step skips or resumes when rerun.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/queue_logs
bash queues/box2_env.sh || exit 1
export PATH=/opt/jitenv/bin:$PATH
bash queues/box2_dataset.sh || exit 1
[ -e runs/queue_logs/dito_tests.passed ] || { python -m unittest test_dito_class test_dito_benchmark && touch runs/queue_logs/dito_tests.passed; } || exit 1
set -o pipefail
python queues/dito_class.py --tokenizer-epochs 15 --epochs 80 --execute 2>&1 | tee -a runs/queue_logs/dito_class_queue.log || exit 1
touch runs/queue_logs/box2_dito.finished
