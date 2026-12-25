#!/bin/bash
# Finish (or resume) the W192 Muon search chain, then the S-width validation of its basin.
cd "$(dirname "$0")/.." || exit 1
if [ ! -e runs/queue_logs/kv80_bench_search.finished ]; then bash queues/kv80_bench_search.sh || exit 1; fi
[ -e runs/queue_logs/kv80_bench_search.finished ] || exit 1
flock runs/queue_logs/gpu.lock python queues/muon_validate_s.py || exit 1
touch runs/queue_logs/search_then_s.finished
