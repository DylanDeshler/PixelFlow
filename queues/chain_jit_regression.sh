#!/bin/bash
# Box 1's keepalive WORK from 2026-12-22: finish queues/mup_fix.sh (plateau audit, latent Muon check), then the JiT regression
# pair from GPU_HANDOFF.md (parity checks, adam_kv, adam_ic; resumable, takes runs/queue_logs/gpu.lock itself).
# FIN=jit_regression_adam_kv_adam_ic.finished
cd "$(dirname "$0")/.." || exit 1
if [ ! -e runs/queue_logs/muon_val.finished ]; then
    bash queues/mup_fix.sh || exit 1
fi
exec python queues/jit_regression.py --execute --arms adam_kv adam_ic
