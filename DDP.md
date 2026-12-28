# Multi-GPU training for pixel JiT and latent DiT

Launch one process per GPU from the project root with the existing environment and dataset. Replace the trainer's Python launcher with torchrun. Keep the original training flags, including the batch size and learning rate. Regular python launches still run on one device. No new training config flags are needed.

## Preflight

Run on idle devices. These tests build temporary synthetic datasets and compare a four-update single-process run against two ranks interrupted after two updates and resumed. They run both actual trainers, including sampling, with stand-in Inception metrics. The CUDA test uses float32 and eager execution. The checks compare losses, network and EMA weights, power EMAs, checkpoint keys, log counts and epoch lengths. Floating point reduction order can differ.

```bash
python test_train_distributed.py
CUDA_VISIBLE_DEVICES=0,1 python test_train_distributed.py --cuda
```

## Launch

For an existing command, keep everything after train_jit.py or train_latent.py unchanged. These examples show the launch syntax with fresh example output paths. They use trainer defaults for unspecified settings. Substitute the intended experiment flags and the existing latent cache and VAE identifier. Use --init_from=resume when continuing a run.

```bash
torchrun --standalone --nproc-per-node=2 train_jit.py \
  --data_dir=/data/in1k_128 --out_dir=runs/ddp_pixel_example \
  --batch_size=1024 --gradient_accumulation_steps=1 --replay_inputs=True --wandb_log=False

torchrun --standalone --nproc-per-node=2 train_latent.py \
  --data_dir=/data/in1k_128 --out_dir=runs/ddp_latent_example \
  --recipe=sit --batch_size=1024 --gradient_accumulation_steps=1
```

For four GPUs use --nproc-per-node=4. On hosts where auto rendezvous cannot resolve the hostname, replace --standalone with --master-addr=127.0.0.1 --master-port=29500 for one node. A multi-node torchrun launch requires the same dataset, paths and shared output directory on all nodes. Only one controller should own a run. Existing study queue scripts still launch single processes unless their training command uses torchrun.

## Batch accounting

| Trainer | Global optimizer batch | Local batch per forward |
|---|---|---|
| Pixel JiT | batch_size × accumulation | batch_size / world_size |
| Latent DiT | batch_size | batch_size / (accumulation × world_size) |

For a global batch of 1024 with four ranks and two accumulation steps, set pixel batch_size to 512 and latent batch_size to 1024. Both then process 128 images per forward per GPU. Use evenly divisible batches. Worker counts are per rank. Reduce data_workers if CPU or storage becomes a bottleneck.

- DDP averages gradients on the last microstep before clipping and the optimizer update. Optimizer state, model and EMAs are replicated. Logged training loss averages every rank and accumulation step. Images/s and training FLOPs refer to the whole job. Training hours are elapsed time. Multiply by GPU count for GPU-hours for a fixed-size job.
- Rank zero handles sampling, metrics, W&B, diagnostics and checkpoint writes. Other ranks wait during evaluation. Allow GPU 0 memory for the evaluation batch and decoder. Reduce gen_batch_size if needed. Early-stop decisions propagate to all ranks. The process group timeout is six hours.
- Keep original global batch, seed and accumulation on resume. Checkpoints retain the original unwrapped model names. For reproducible image order, flips, t, label dropout and noise across rank counts use the study's --replay_inputs=True for standard pixel runs or --paired_latent=True for uniform-time zero-dropout latent runs, from the beginning. These draw global random tensors on each rank before slicing, which adds temporary memory. Ordinary training uses independent rank RNG streams and does not guarantee exact random replay after resume.
- Fixed-weight dispersion gathers features across ranks to preserve the global objective. Mean pooling reduces communication. Adaptive token_sizes and gradient balancing via disp_balance still require single-process training. This change covers the two diffusion trainers only. Tokenizer training, latent preparation and FID sampling remain single-device.
