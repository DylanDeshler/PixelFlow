# JiT regression queue

The first experiment tests whether a JiT-B/16 AdamW recipe with the study's KV table still flattens. It changes the optimizer family, absolute rates, decay, warmup and EMA protocol together. Use the hybrid arm to isolate changing the block matrices to Muon while holding the AdamW side groups and schedule fixed.

## Launch

Run from the training checkout in its normal Python environment. For a checkout at the December 21 handoff commit 61a385f, apply the supplied patch once with `gzip -dc jit_regression_61a385f.patch.gz | git apply --whitespace=nowarn -`. The shared local workspace already contains the changes. Do not copy the older workspace trainer over a newer checkout.

```bash
python queues/jit_regression.py                         # preview
python queues/jit_regression.py --execute --parity-only
python queues/jit_regression.py --execute                 # parity then adam_kv
```

The last command includes the parity checks and reuses completed ones. Run it again after a restart. The queue takes the existing exclusive `runs/queue_logs/gpu.lock`. Run after the current work queue finishes. For the existing keepalive use WORK='python queues/jit_regression.py --execute' and FIN=jit_regression_adam_kv.finished. The command never provisions hardware or starts a keepalive. Keep one controller per machine.

Default data are under `$JIT_DATA_ROOT/in1k_128` or `/data/in1k_128`. Use --data-root to change the parent. The optional 256 arm requires in1k_256. Expected files include train and val metadata, images.u8 and labels.npy plus the usual FID stats. The parity job needs the torch-fidelity Inception weights. Budget roughly 46 GiB free for each new arm including transient checkpoint files. Outputs are separate from the existing study in runs/jit_regression. Use a new --root for a changed recipe. Command manifests guard against changing arguments in place. After source or environment changes, select a new root to invalidate previously passed checks.

## What runs

1. The differential harness uses the pinned MIT source in parity/upstream from [LTH14/JiT](https://github.com/LTH14/JiT/tree/cbc743a2ada5e9762697da2c83f8c4f8379e8c17). The reference model and denoiser import their own dependencies. CPU tests redirect reference .cuda() calls to CPU. The GPU test uses the real placement. A seeded synthetic image fixture exercises center crop, normalization, PNG rounding and FID arithmetic. The CUDA FP32 stage uses the Inception extractor on identical uint8 fixtures and compares the FID solver to torch-fidelity. These tiny FID numbers test arithmetic only.
2. The JiT-B/16 comparison uses upstream in-context conditioning at 128px. After checking seeded initialization, it copies common weights with nonzero modulation and readout to expose hidden discrepancies. It measures embeddings, attention/MLP/block outputs, predictions, losses, gradients, parameter updates, fixed EMA and every sampling state with identical initial noise. Each stage compares to upstream at the same precision. FP32 uses 100 small paired batches across the warmup boundary. BF16, SDPA and whole-model compile use three each. Layer hooks run eagerly. The compiled forward and backward run without hooks. Reports are under parity/STAGE/metrics.csv and check.log within the output root.
3. Shape or nonfinite failures, conflicting parameter schemas, preprocessing or metric mismatches, and excessive initial forward/gradient discrepancies stop the queue. The per-tensor gate requires both max absolute and relative L2 errors to exceed 2e-6 and 5e-4 in FP32, or .002 and .12 in BF16. FP32 also checks the first update and sampler paths. Later training drift and BF16 trajectory differences are diagnostic. This is a controlled small-batch comparison, not distributed execution parity or reproduction of paper FID.
4. Each training arm runs 65 epochs with effective batch 1024, constant LR after five epochs of warmup, no clipping or decay, noise 1, seed 0, and no predictive early stopping. The old epoch-zero replay fix is included. A resumed run reseeds from its step and seeks into a fresh permutation stream. It does not reproduce an uninterrupted run bit for bit. Keep the full ckpt.pt for resumption.
5. Every 5 epochs the existing trainer measures validation loss, unguided 10K on fixed .9999 and guided 2K on power .10. After training, snapshots at epochs 20, 35, 50 and 65 each get six independent CFG searches, one per EMA. Power .02/.05/.10 and fixed .9996/.9998/.9999 each use a six-point adaptive 2K search with seed 0, extended to a budget of ten for an edge winner. A fresh seed 1 rescores the selected CFG at 10K. An unresolved edge stops scoring with the scores preserved. The 24 searches per arm can generate about 528k images before retries. EMA .02 is scored first across all four epochs. Inspect runs/jit_regression/ARM/scaling.csv as scores arrive.
6. Compare the same EMA across epochs. Each alpha is minus the log FID ratio divided by the log training PFLOP ratio. Training PF is three times measured forward FLOPs per example times examples seen. The floor-adjusted columns subtract 3.98 at 128px only. Larger positive alpha means faster improvement. Compare fixed .9996 to power .02 and the other curves separately. Selecting the best of six held-out scores biases the result. No single-seed slope proves a causal mechanism.

## Follow-ups

Append selected arms with --arms. Jobs run in the order supplied and completed work is skipped.

```bash
# If AdamW KV scales, isolate Muon on block matrices and compare conditioning
python queues/jit_regression.py --execute --arms hybrid_kv adam_ic

# If AdamW KV stalls, restore upstream conditioning first
python queues/jit_regression.py --execute --arms adam_ic

# If both stall, test the 16x16 token grid at 128 and 256 separately
python queues/jit_regression.py --execute --arms adam_ic_p8 adam_ic_256
```

The hybrid uses .0008 before Muon shape adjustment on block matrices including adaLN. The side groups all receive .0002. The other arms use AdamW at .0002 throughout. Reference IC uses 32 tokens starting at block 4. Both 128/16 arms use two microbatches of 512. The 256-token arms use eight of 128. The spatial test changes compression as well as token count. Compare within-resolution scaling, and report FLOPs. The last two arms are substantially more expensive.

For the final independent 256px reproduction use a separate clean upstream checkout at the pinned commit, its environment including the official torch-fidelity fork, raw ImageNet ImageFolder and sufficient GPUs. Preview with `JIT_UPSTREAM=/path/to/JiT IMAGENET_PATH=/path/to/imagenet bash queues/jit_native.sh`. Append --execute to launch. It defaults to eight GPUs, 128 examples each. This optional launcher uses native DDP, native online evaluation, fixed CFG 2.9 and the official validation cadence. Compare slopes with those protocol differences disclosed. Do not run this command on a single L40S expecting the global batch to fit without accumulation.

## Local verification

```bash
python test_jit_regression.py
python jit_parity.py --tiny --device cpu --report /tmp/jit-check.csv
python jit_parity.py --device cpu --batch 2 --steps 2 --report /tmp/jit-b-check.csv
```

The test suite exercises argument parsing, a simulated interruption and resumption, edge re-search, result reuse, scaling output and the trainer's checkpoint writer. The small model is a quick code-path check. The full CPU command uses the B architecture and synthetic inputs.
