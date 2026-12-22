#!/bin/bash
# Box 1's keepalive WORK from 2026-12-22 (FIN=chain_jit_regression.finished): the rest of queues/mup_fix.sh without the latent
# check (the plateau audit), the JiT regression pair from GPU_HANDOFF.md (parity checks, adam_kv, adam_ic; resumable, takes
# runs/queue_logs/gpu.lock itself), then the deferred latent S-width Muon check (mupfix_latS). Each part skips finished work.
cd "$(dirname "$0")/.." || exit 1
RUN_LATS=0 bash queues/mup_fix.sh || exit 1
python queues/jit_regression.py --execute --arms adam_kv adam_ic || exit 1
bash queues/mup_fix.sh || exit 1
touch runs/queue_logs/chain_jit_regression.finished
