#!/bin/bash
# adam_kv80 -> CUDA replay test -> one-vs-two-trials benchmark -> gate -> W192 Muon search v5 (12 trials).
# Every step resumes or skips when rerun after a box stop.
cd "$(dirname "$0")/.." || exit 1
python queues/adam_kv80.py || exit 1
python -m unittest test_jit_replay || exit 1
python queues/muon_bench.py || exit 1
W=$(python queues/search_gate.py); rc=$?
if [ $rc = 3 ]; then touch runs/queue_logs/kv80_bench_search.finished; exit 0; fi
[ $rc = 0 ] || exit 1
set -o pipefail
flock runs/queue_logs/gpu.lock python queues/muon_search.py --trials 12 --workers "$W" --execute 2>&1 | tee -a runs/queue_logs/muon_search_v5.log || exit 1
touch runs/queue_logs/kv80_bench_search.finished
