#!/bin/bash
# Extra S-width point (trial 6's setting) under the S validation protocol; see queues/muon_s_extra.py.
cd "$(dirname "$0")/.." || exit 1
flock runs/queue_logs/gpu.lock python queues/muon_s_extra.py || exit 1
touch runs/queue_logs/s_extra.finished
