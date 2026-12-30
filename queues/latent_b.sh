#!/bin/bash
# Latent B frontier cell: muon_x1 at width 768 (queues/latent_transfer.py muon_x1@768; the B-anchored rule leaves DiT's
# blr 4e-4 unscaled at B), DDP over GPUs 2-3 (freed by the W192 transfer arms). On a box with fewer GPUs it takes GPU 0.
# Resumable; touches latent_b.finished.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/queue_logs runs/latent_transfer
ngpu=$(nvidia-smi -L | wc -l)
if [ "$ngpu" -ge 4 ]; then
    export CUDA_VISIBLE_DEVICES=2,3 NPROC=2
    flock runs/queue_logs/gpu2.lock flock runs/queue_logs/gpu3.lock python queues/latent_transfer.py muon_x1@768 > runs/latent_transfer/muon_x1_w768.queue.log 2>&1 || exit 1
else
    export CUDA_VISIBLE_DEVICES=0 NPROC=1
    flock runs/queue_logs/gpu.lock python queues/latent_transfer.py muon_x1@768 > runs/latent_transfer/muon_x1_w768.queue.log 2>&1 || exit 1
fi
touch runs/queue_logs/latent_b.finished
