#!/bin/bash
# adam_kv80 (train + epoch-80 scores), then the one-vs-two-trials GPU benchmark for the W192 Muon search.
cd "$(dirname "$0")/.." || exit 1
python queues/adam_kv80.py || exit 1
python -m unittest test_jit_replay || exit 1
python queues/muon_bench.py || exit 1
touch runs/queue_logs/kv80_bench.finished
