#!/bin/bash
# Latent W256 frontier cell: muon_x1 at width 256 (queues/latent_transfer.py muon_x1@256), single GPU on GPU 0 (freed by
# the S check), matching the pixel frontier's widths (W192, W256, S, B). Resumable; touches latent_w256.finished.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/queue_logs runs/latent_transfer
export CUDA_VISIBLE_DEVICES=0 NPROC=1
flock runs/queue_logs/gpu.lock python queues/latent_transfer.py muon_x1@256 > runs/latent_transfer/muon_x1_w256.queue.log 2>&1 || exit 1
touch runs/queue_logs/latent_w256.finished
