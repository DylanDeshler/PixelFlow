"""Latent Muon transfer check (user, 2026-12-28): DiT's AdamW lr (1e-4 at batch 256 = blr 4e-4, no weight decay) has years
of tuning behind it, so the latent recipe is that lr carried over to Muon (RMS-matched updates, so the same nominal lr) and
across widths with the B-anchored rule (train_latent --mup_base_width=768 --width_init: Muon x sqrt(768/w), fan-in AdamW
groups x 768/w), not a fresh search. The old latent search (decisions/latent_lr.json) was flat from blr 4e-4 to 1.6e-3.

Four W192 runs on DiTo-S v2 latents, one per GPU, under the pixel v5 protocol (100 epochs at batch 1024, power02 FID-10K
at epochs 35/65/100 with the 2K CFG search):
  adam_dit  AdamW, blr 4e-4, no width rule: DiT's own recipe, the anchor Muon has to match
  muon_x1   Muon at the direct transfer, B-ref blr 4e-4
  muon_x05  B-ref blr 2e-4
  muon_x2   B-ref blr 8e-4
Width check (2026-12-30): ARM@W runs that arm at width W (heads W/64), e.g. muon_x1@384 for S, in runs/latent_transfer/
ARM_wW. Running x1 and x2 at S tests whether the W192 ordering holds across width; the winner doubles as the S frontier cell.
Tokenizer probes (2026-12-31): ARM@W%TOK-ITER trains on another DiTo checkpoint, runs/study/runs/tok_TOK_frac1_lr0.0001/ckpt_ITER.pt
(e.g. muon_x1@192%Bv2-12500 -> runs/latent_transfer/muon_x1_tokBv2_12500), encoding its latent cache first if missing. The
W192 probes over tokenizer size x updates feed the tokenizer law r(size, updates) of the frontier.
Usage: latent_transfer.py ARM[@W][%TOK-ITER] (one arm per process, pinned to its GPU by the caller). Resumable. Writes RUN/result.json.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jit_regression as jobs

ROOT = jobs.ROOT/'runs/latent_transfer'
DATA = '/data/in1k_128'
VAE = 'dito:runs/study/runs/tok_Sv2_frac1_lr0.0001/ckpt_31250.pt'
PER = 1251 # updates per epoch at batch 1024
MILESTONES = (35, 65, 100)
ARMS = {
    'adam_dit': dict(optimizer_type='adamw', blr=4e-4, mup_base_width=0),
    'muon_x1': dict(optimizer_type='muon', blr=4e-4, mup_base_width=768, width_init=True),
    'muon_x05': dict(optimizer_type='muon', blr=2e-4, mup_base_width=768, width_init=True),
    'muon_x2': dict(optimizer_type='muon', blr=8e-4, mup_base_width=768, width_init=True),
}


def split(name):
    name, _, tok = name.partition('%')
    arm, _, w = name.partition('@')
    return arm, int(w or 192)


def vae_of(name):
    tok = name.partition('%')[2]
    if not tok:
        return VAE
    size, it = tok.split('-')
    return f'dito:runs/study/runs/tok_{size}_frac1_lr0.0001/ckpt_{it}.pt'


def run_dir(name):
    arm, w = split(name)
    tok = name.partition('%')[2]
    return ROOT/(arm + ('' if w == 192 else f'_w{w}') + (f'_tok{tok.replace("-", "_")}' if tok else ''))


def ensure_latents(name):
    vae = vae_of(name)
    if vae == VAE:
        return
    sys.path.insert(0, str(jobs.ROOT))
    from latent_vae import short_of
    out = Path(DATA)/('latents_' + short_of(vae))
    if (out/'meta.json').exists():
        return
    # the log sits beside the run folder: jobs.claim refuses a run folder that already holds files
    jobs.run_job([jobs.PY, 'prepare_latents.py', f'--data_dir={DATA}', f'--vae={vae}'], ROOT/f'{run_dir(name).name}.prepare_latents.log')


def model_flags(run, name):
    arm, w = split(name)
    # the tuned latent W192 run's architecture and diffusion settings (tune_lat_lr0.00113), the v5 length and milestones
    return jobs.flags(
        data_dir=DATA, vae=vae_of(name), out_dir=run, recipe='sit', depth=12, hidden_size=w, num_heads=w//64, patch_size=2,
        bottleneck_dim=128, kv_prefix_len=32, kv_prefix_class_tokens=True, in_context_len=0, prediction='v',
        t_sampling='uniform', label_drop_prob=.1, batch_size=1024, gradient_accumulation_steps=1,
        aux_lr_mult=1., muon_split_fused=True, weight_decay=0., beta1=.9, beta2=.999, grad_clip=0., warmup_updates=500,
        phema_stds='0.02,0.05,0.10', phema_every_epochs=5, seed=0, **ARMS[arm])


def train_cmd(run, arm):
    return [jobs.PY, 'train_latent.py', *model_flags(run, arm), *jobs.flags(
        epochs=100, max_updates=100*PER, budget_keep='35/100,65/100', keep_ckpt_at_eval=True, eval_every_epochs=10,
        guided_eval=True, guided_eval_images=2000, guided_eval_std=.1, fid_num_images=10000, save_every_epochs=1,
        converge_tol=0., settle_tol=0.)]


def train(run, arm):
    cmd = train_cmd(run, arm)
    jobs.claim(run, cmd)
    if (run/'trained').exists():
        return
    resume = (run/'ckpt.pt').exists()
    jobs.run_job(cmd + jobs.flags(init_from='resume' if resume else 'scratch'), run/'train.log')
    conf = json.loads((run/'config.json').read_text())
    if conf.get('resolved', {}).get('max_iters') != 100*PER:
        raise RuntimeError(f'unexpected budget in {run}')
    jobs.atomic(run/'trained', '100\n')


def score(run, arm, epoch):
    """power02 EMA at the milestone: CFG chosen on 2K samples (seed 0), re-scored on 10K fresh samples (seed 1), as the
    pixel protocol (jit_regression.evaluate); widened to a 10-scale search if the optimum sits on the grid's edge."""
    for budget in (6, 10):
        out = run/'scores'/f'e{epoch}_power02_k{budget}'
        cmd = [jobs.PY, 'train_latent.py', *model_flags(run, arm), *jobs.flags(
            init_from='resume', eval_phema=.02, eval_at=epoch*PER, cfg_search=budget, fid_num_images=2000,
            eval_final_images=10000, eval_out_dir=out, gen_batch_size=256)]
        jobs.claim(out, cmd)
        done = out/'score.json'
        if done.exists():
            result = json.loads(done.read_text())
        else:
            jobs.run_job(cmd, out/'eval.log')
            result = jobs.read_score(out)
            jobs.atomic(done, json.dumps(result))
        if result[3]:
            return dict(cfg=result[0], fid2k=result[1], fid=result[2])
    raise RuntimeError(f'CFG optimum still on an edge after widening at {out}')


def main(arm):
    run = run_dir(arm)
    ROOT.mkdir(parents=True, exist_ok=True)
    ensure_latents(arm)
    result = run/'result.json'
    if result.exists():
        print(result.read_text(), flush=True)
        return
    try:
        train(run, arm)
    except subprocess.CalledProcessError:
        tail = (run/'train.log').read_text(errors='replace')[-4096:]
        if 'loss is nan' not in tail and 'loss is inf' not in tail:
            raise
        jobs.atomic(result, json.dumps({'diverged': True}))
        return
    scores = {str(e): score(run, arm, e) for e in MILESTONES}
    jobs.atomic(result, json.dumps(scores, indent=2))
    print(json.dumps(scores), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
