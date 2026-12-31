#!/bin/bash
# W192 tokenizer probes under the transferred latent recipe (queues/latent_transfer.py muon_x1@192%TOK-ITER): DiTo-S v2 at 6,250
# and 18,750 updates (31,250 is muon_x1 itself) and DiTo-B v2 at 12,500 / 31,250 / 43,750. One process per probe; each takes
# whichever GPU lock is free (gpu.lock for GPU 0, gpuK.lock otherwise), so the probes fill GPUs as the other queues release
# them. Resumable; touches latent_tok.finished.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/queue_logs runs/latent_transfer
export NPROC=1
ngpu=$(nvidia-smi -L | wc -l); [ "$ngpu" -ge 1 ] || ngpu=1
gpu_lock() { [ "$1" = 0 ] && echo runs/queue_logs/gpu.lock || echo "runs/queue_logs/gpu$1.lock"; }
probe() { # name: wait for a free GPU, run the probe on it
    local log="runs/latent_transfer/${1//[@%]/_}.queue.log" g rc
    while true; do
        for ((g = ngpu - 1; g >= 0; g--)); do
            CUDA_VISIBLE_DEVICES=$g flock -n -E 75 "$(gpu_lock $g)" python queues/latent_transfer.py "$1" >> "$log" 2>&1
            rc=$?
            [ $rc = 75 ] && continue
            return $rc
        done
        sleep 60
    done
}
pids=()
for p in muon_x1@192%Sv2-6250 muon_x1@192%Bv2-12500 muon_x1@192%Sv2-18750 muon_x1@192%Bv2-31250 muon_x1@192%Bv2-43750; do
    probe "$p" & pids+=($!)
    sleep 90 # stagger so two probes don't race for the same free lock
done
ok=1
for p in "${pids[@]}"; do wait "$p" || ok=0; done
[ $ok = 1 ] || { echo "latent_tok: a probe failed (see runs/latent_transfer/*tok*.queue.log)"; exit 1; }
touch runs/queue_logs/latent_tok.finished
