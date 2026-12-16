"""
Total-training-compute frontiers for the pixels-vs-DiTo-latents study (queues/study.sh): the tokenizer law, the latent model
with its tokenizer term, the pixel-vs-latent gap and crossover forecast over tokenizer x generator compute, the cost ledger,
the backtests and the frozen forecasts for B.

Input: {study}/manifest.jsonl, one line per generator run: {"id", "family" ('pixel' or 'latent'), "width", "data_frac", "run",
"tokenizer" (a DiTo checkpoint, or null), ...}. Per run: config.json (measured forward FLOPs, batch, params, training images;
latent runs' train_pflops_offset = their tokenizer's training + the dataset encoding) and its in-loop guided FID at every eval
(val/guided_fid: post-hoc EMA 0.10, small CFG search, 2K samples). A latent run's tokenizer: its checkpoint's run directory
(config.json: size, decoder params, FLOPs per training image, encode FLOPs; eval_log.jsonl: the in-loop rFID-2K by update).

Models (log-FID least squares, positive coefficients):
  tokenizer law, from every study tokenizer's in-loop rFID curve on full data:  r(P, U) = r0 + p P^-pi + q U^-kappa
      P = decoder (UNet) parameters (the encoder is the paper's f8c4 at every size), U = updates at batch 64
  pixel:   F(N, T, D)    = E + A N^-a + B T^-b + G D^-g
  latent:  F(N, T, D, r) = E + c max(0, r - r0) + A N^-a + B T^-b + G D^-g    r = the tokenizer's rFID-2K at the checkpoint used
      (a hinge: no gain from a tokenizer better than the knee r0, a cost past it; E >= the in-loop FID's floor)
Frontier at data size D and total budget C (tokenizer training + dataset encoding + generator training): pixel's envelope is
its best width; latent's is the best (tokenizer size, tokenizer updates, generator width) with the rest of C on the generator,
r from the law. Tokenizer sizes: the measured ones plus L and XL (the paper's UNet widths; params and UNet FLOPs ~ channels^2,
the encoder unchanged) unless --measured_tokenizers; generator widths: the tested ones plus wider (params, FLOPs ~ width^2, to
2048). The tokenizer law is fitted on full data and applied at every data size (tokenizer quality vs data is not modelled).

Pixel vs latent, per data size: the gap (best latent / pixel envelope) at each budget up to --extrap x the largest measured;
the crossovers, each marked measured-range or extrapolated (also with measured tokenizer sizes only); the gap's trend per decade
of compute (from the fits, and from measured latent runs against pixel's measured envelope); the infinite-compute limits
(pixel E + G D^-g, latent E + c r0 + G D^-g); the break-even tokenizer share (the largest fraction of tokenizer training compute
latent can be charged and still match pixel: 1 = ahead fully charged, 0.25 = only if a tokenizer serves >= 4 models, 0 =
never). Uncertainty: --bootstrap refits (generator runs resampled within each family, tokenizer evals resampled within each
tokenizer run): first crossover 10-90%, share without a crossover, share with latent's limit lower, bands on the gap and share.
The tokenizer is charged in full by default (tokenizers are retrained per model and within scaling studies).

Backtests: withhold the largest width, the late anchors, each data size; the tokenizer law on its late evals (fit on the first
half of each tokenizer's updates). --predict_width: forecasts for a held-out width (B = 768) at full data, pixel and latent on
each measured tokenizer size's study tokenizer, written with a sha256 before B is trained.

$ python frontier.py --study=runs/study
$ python frontier.py --study=runs/study --predict_width=768
"""

import os
import re
import glob
import json
import hashlib
import argparse

import numpy as np

import predict_fid

parser = argparse.ArgumentParser()
parser.add_argument('--study', default='runs/study')
parser.add_argument('--predict_width', type=int, default=0)
parser.add_argument('--grid', type=int, default=60, help='budgets on the log grid of the allocation table')
parser.add_argument('--extrap', type=float, default=1000, help='crossover search up to this multiple of the largest measured budget')
parser.add_argument('--bootstrap', type=int, default=200, help='bootstrap refits for the crossover uncertainty')
parser.add_argument('--measured_tokenizers', action='store_true', help='allocate over the measured tokenizer sizes only')
parser.add_argument('--latent_shift', type=float, default=0.0, help='added to every latent in-loop FID (sensitivity: the 2K-vs-10K family offset difference)')
parser.add_argument('--no_decay', action='store_true', help='fit the constant-lr curves as measured (no lr-decay adjustment)')
parser.add_argument('--gamma_extrap', action='store_true', help='extrapolate the decay model past the measured branches (default: held at their edge)')
parser.add_argument('--floor', type=float, default=-1, help="the in-loop FID's floor (real held-out images at its sample count); -1 = from the runs' data dir")
args = parser.parse_args()

TOK_BATCH = 64
UNET_C0 = {'S': 64, 'B': 128, 'L': 192, 'XL': 320} # DiTo UNet base channels (dito_model.DITO_SIZES; L, XL: the paper's configs)
GEN_EXT_WIDTHS = (512, 768, 1024, 1536, 2048)
U_GRID = np.geomspace(6250, 2e6, 28) # tokenizer updates considered by the allocation


def load_eval(d):
    fs = glob.glob(os.path.join(d, 'eval_*.json'))
    if not fs:
        return None
    r = json.load(open(fs[0]))
    f = r.get('final', {})
    re_ = [v['fid'] for k, v in f.items() if isinstance(v, dict) and 'fid' in v]
    return min(re_) if re_ else min(r['fid'].values())


# ---- tokenizers ---------------------------------------------------------------------------------------------------------------
_toks = {}
def tokenizer(ckpt):
    # the DiTo run behind a checkpoint: size, decoder params, FLOPs, its in-loop rFID curve; and the checkpoint's update and rFID
    d = os.path.dirname(os.path.abspath(ckpt))
    if d not in _toks:
        cfg = json.load(open(os.path.join(d, 'config.json')))
        res = cfg.get('resolved', {})
        log = os.path.join(d, 'eval_log.jsonl')
        curve = sorted((int(r['iter']), float(r['rfid'])) for r in map(json.loads, open(log))) if os.path.exists(log) else []
        _toks[d] = {'dir': d, 'size': res.get('size') or cfg.get('size'), 'P': float(res.get('decoder_params') or 0),
                    'train_gf': float(res.get('train_gflops_per_image') or 0), 'enc_gf': float(res.get('encode_gflops') or 0),
                    'frac': float(cfg.get('train_frac', 1.0) or 1.0), 'curve': curve}
    t = _toks[d]
    u = int(os.path.splitext(os.path.basename(ckpt))[0].split('_')[-1])
    at = [r for i, r in t['curve'] if i <= u]
    return t, u, (at[-1] if at else None)


# ---- runs and anchor points -----------------------------------------------------------------------------------------------------
runs, points = [], []
for line in open(os.path.join(args.study, 'manifest.jsonl')):
    m = json.loads(line)
    fam = 'latent' if m['family'].startswith('latent') else 'pixel'
    res = json.load(open(os.path.join(m['run'], 'config.json')))['resolved']
    fwd, batch = res['fwd_gflops'], res['effective_batch_size']
    offset = res.get('train_pflops_offset', 0.0) or 0.0
    N, D = res.get('params') or res.get('trunk_params'), res.get('train_images')
    tok, tu, r = (tokenizer(m['tokenizer']) if m.get('tokenizer') else (None, None, None))
    if fam == 'latent' and r is None:
        print(f"  {m['id']}: no rFID for its tokenizer checkpoint, skipped")
        continue
    log = os.path.join(m['run'], 'train_log.jsonl')
    hours = max((json.loads(l).get('train_hours', 0) for l in open(log)), default=0.0) if os.path.exists(log) else 0.0
    run = dict(m, family=fam, fwd_gflops=fwd, batch=batch, offset_pflops=offset, params=N, train_images=D, hours=hours, points=[],
               tok_size=tok['size'] if tok else None, tok_updates=tu, r=r)
    for e, fid in predict_fid.history(m['run'], 'val/guided_fid'):
        fid = fid + (args.latent_shift if fam == 'latent' else 0.0)
        it = int(round(e * predict_fid.FULL_TRAIN / batch))
        p = dict(run=m['id'], family=fam, width=m['width'], data_frac=m['data_frac'], N=N, T=it * batch, D=D, it=it, r=r,
                 gen_pflops=it * batch * 3 * fwd / 1e6, C=offset + it * batch * 3 * fwd / 1e6, fid=fid)
        run['points'].append(p)
        points.append(p)
    if run['points']:
        last = max(p['it'] for p in run['points'])
        for p in run['points']:
            p['late'] = p['it'] > 0.5 * last
    run['final_fid'] = load_eval(os.path.join(m['run'], 'eval_final'))
    runs.append(run)
assert points, 'no anchor evaluations yet'
families = sorted({p['family'] for p in points})
toks = list(_toks.values())
print(f"{len(runs)} runs, {len(points)} guided anchor points; families {families}; {len(toks)} tokenizer runs")


# ---- model fits ---------------------------------------------------------------------------------------------------------------
# The irreducible part is at least the in-loop FID's floor (real held-out images at the same sample count: no generator can score
# below it), so E = FLOOR + exp(e). With one data size the data term is not identified (it would only trade off against E): dropped.
FLOOR = args.floor if args.floor >= 0 else predict_fid.floor_of(runs[0]['run'])
SINGLE_D = len({p['D'] for p in points}) == 1
R_MAX = max((p['r'] for p in points if p['family'] == 'latent'), default=None) # the measured rFID range's upper end
print(f"  floor (in-loop FID of real held-out images) {FLOOR:.2f}" + ("; one data size: no data term" if SINGLE_D else ''))

# ---- lr-decay adjustment ------------------------------------------------------------------------------------------------------------
# Every run trains at a constant lr, which leaves its weights on a noise floor; a short linear decay to 0 removes most of it (a 10-epoch
# decay: pixel B -20%, pixel S -8%, latent -2..4% FID-10K), so each constant-lr point understates what its budget reaches, by an amount
# that depends on family and size. Decay branches (study/runs/cool_<src>_e<E> from a resume checkpoint, br_<src>_e<E> from a kept
# checkpoint's post-hoc EMA) measure it: gamma = (decayed - floor) / (constant - floor) at the branch's end, the constant run's in-loop
# guided FID at the same epoch (interpolated, or extrapolated by predict_fid when the constant run stopped earlier). Per family:
# log gamma = a + b log N + c log T (>= 4 pairs spanning >= 2 sizes and lengths; fewer: a + b log N, or a constant), gamma <= 1; every
# constant-lr point becomes floor + gamma (FID - floor) before the laws are fitted. The pairs are resampled in the bootstrap.
FLOOR10K = 3.98 # real held-out images' FID-10K (latent_rfid.py --real_only): the floor of the decay pairs' FID-10K

def best10k(d):
    # the best FID over every evaluation dir d or d_s<sigma> (eval_dec10k, eval_dec10k_s0.02, eval_dec10k_s0.10, ...): each side of a decay
    # pair takes its best CFG scale and post-hoc EMA; a best at the top of a CFG grid is flagged (the optimum may lie past it)
    best = None
    for dd in sorted(glob.glob(d) + glob.glob(d + '_s*')):
        for f in sorted(glob.glob(os.path.join(dd, 'eval_*.json')))[-1:]:
            r = json.load(open(f))
            fd = {k: v['fid'] for k, v in (r.get('final') or {}).items() if isinstance(v, dict) and 'fid' in v} or r.get('fid', {})
            if not fd:
                continue
            k = min(fd, key=lambda k: float(fd[k]))
            if len(fd) >= 2 and float(k) == max(map(float, fd)):
                print(f"  note: {os.path.relpath(dd, args.study)}: best CFG {k} is the top of its grid")
            if best is None or float(fd[k]) < best:
                best = float(fd[k])
    return best

def curve_at(run_dir, e):
    # the run's in-loop guided FID-2K at epoch e: interpolated inside the measured range, else its power-law fit (predict_fid.predict)
    h = sorted(predict_fid.history(run_dir, 'val/guided_fid'))
    if not h:
        return None
    xs, fs = zip(*h)
    if xs[0] <= e <= xs[-1]:
        return float(np.interp(e, xs, fs))
    return predict_fid.predict(h, e, floor=FLOOR)

def decay_pairs():
    # FID-10K pairs at matched steps: decayed (branch end, epoch E+10) vs constant lr at E+10, gamma floor-relative to FLOOR10K
    #   br_<src>_e<E>:   br/eval_dec10k vs <src>/eval_const10k_e<E+10> (both measured)
    #   cool_<src>_e<E>: cool/eval_diag_cfg vs the source's FID-10K at E (eval_diag_ema_resume / eval_diag_before), moved to E+10
    #                    along the source's own in-loop curve (floor-relative ratio), so the 10 extra epochs are not counted as decay gain
    rd = os.path.join(args.study, 'runs'); pairs = []
    for d in sorted(glob.glob(os.path.join(rd, 'br_*')) + glob.glob(os.path.join(rd, 'cool_*'))):
        m_ = re.match(r'(br|cool)_(.+)_e(\d+)$', os.path.basename(d))
        if not m_:
            continue
        kind, src, e0 = m_.group(1), os.path.join(rd, m_.group(2)), int(m_.group(3)); e_end = e0 + 10
        if not os.path.exists(os.path.join(src, 'config.json')):
            continue
        f_const, how = None, ''
        if kind == 'br':
            f_dec, f_const, how = best10k(os.path.join(d, 'eval_dec10k')), best10k(os.path.join(src, f'eval_const10k_e{e_end}')), 'measured'
        if f_const is None: # cool_ branches, and br_ branches from a run's end (study.sh decay_end): the constant side measured at E
            f_dec = best10k(os.path.join(d, 'eval_dec10k' if kind == 'br' else 'eval_diag_cfg'))
            f0 = (best10k(os.path.join(src, f'eval_const10k_e{e0}')) if kind == 'br' else
                  best10k(os.path.join(src, 'eval_diag_ema_resume')) or best10k(os.path.join(src, 'eval_diag_before')))
            g0, g1 = curve_at(src, e0), curve_at(src, e_end)
            f_const = (FLOOR10K + (f0 - FLOOR10K) * min(1.0, (g1 - FLOOR) / (g0 - FLOOR))) if None not in (f0, g0, g1) and g0 > FLOOR and g1 > FLOOR else None
            how = f'10K at {e0} = {f0:.2f}, moved by in-loop {g0:.2f}->{g1:.2f}' if f_const else ''
        if f_dec is None or f_const is None or f_const <= FLOOR10K or f_dec <= FLOOR10K:
            continue
        res_ = json.load(open(os.path.join(src, 'config.json')))['resolved']
        pairs.append({'name': os.path.basename(d), 'family': 'latent' if res_.get('latent_dir') else 'pixel', 'N': float(res_.get('params') or res_.get('trunk_params')),
                      'T': e_end * predict_fid.FULL_TRAIN, 'epochs': e_end, 'decayed': f_dec, 'constant': f_const, 'how': how, 'src': m_.group(2),
                      'gamma': min(1.0, (f_dec - FLOOR10K) / (f_const - FLOOR10K))})
    # a br_ pair supersedes a cool_ pair of the same source and epoch
    have = {(re.sub(r'^(br|cool)_', '', q['name'])) for q in pairs if q['name'].startswith('br_')}
    return [q for q in pairs if q['name'].startswith('br_') or re.sub(r'^cool_', '', q['name']) not in have]

def fit_gamma(pairs):
    # per family: coefficients of log gamma on [1, log N, log T] (unidentified terms dropped); None for a family without pairs
    gm = {}
    for fam in ('pixel', 'latent'):
        pp = [q for q in pairs if q['family'] == fam]
        if not pp:
            gm[fam] = None
            continue
        y = np.log([q['gamma'] for q in pp])
        cols = [np.ones(len(pp))]
        names = ['1']
        if len({q['N'] for q in pp}) >= 2 and len(pp) >= 2:
            cols.append(np.log([q['N'] for q in pp])); names.append('logN')
        if len({round(q['epochs']) for q in pp}) >= 2 and len(pp) >= 4 and len(cols) == 2:
            cols.append(np.log([q['T'] for q in pp])); names.append('logT')
        X = np.stack(cols, 1)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        gm[fam] = dict(zip(names, coef), _range={'N': (min(q['N'] for q in pp), max(q['N'] for q in pp)),
                                                  'T': (min(q['T'] for q in pp), max(q['T'] for q in pp))})
    return gm

def gamma_of(gm, fam, N, T):
    c = gm.get(fam) if gm else None
    if not c:
        return 1.0
    if '_range' in c and not args.gamma_extrap: # held at the measured edge: the decay effect is not extrapolated past its branches
        N, T = float(np.clip(N, *c['_range']['N'])), float(np.clip(T, *c['_range']['T']))
    v = c['1'] + c.get('logN', 0.0) * np.log(N) + c.get('logT', 0.0) * np.log(T)
    return float(min(1.0, np.exp(v)))

def adjust(pts, gm):
    return [dict(p, fid_raw=p.get('fid_raw', p['fid']), fid=(FLOOR + gamma_of(gm, p['family'], p['N'], p['T']) * (p['fid'] - FLOOR)) if p['fid'] > FLOOR else p['fid'])
            for p in pts]

DPAIRS = [] if args.no_decay else decay_pairs()
GM = fit_gamma(DPAIRS) if DPAIRS else None
if DPAIRS:
    print(f"  lr-decay adjustment from {len(DPAIRS)} decay branches (gamma = (decayed - {FLOOR10K}) / (constant - {FLOOR10K}), FID-10K at matched steps):")
    for q in DPAIRS:
        print(f"    {q['name']:<34} {q['family']:<6} epoch {q['epochs']:5.0f}: constant {q['constant']:.2f} -> decayed {q['decayed']:.2f} (FID-10K), gamma {q['gamma']:.3f}"
              f"{'  [' + q['how'] + ']' if q.get('how') and q['how'] != 'measured' else ''}"
              f" (model {gamma_of(GM, q['family'], q['N'], q['T']):.3f})")
    for fam, c in GM.items():
        print(f"    {fam}: log gamma = " + (' + '.join(f'{v:.3f} {k}' for k, v in c.items() if k != '_range') if c else 'no branches (gamma = 1)'))
    points[:] = adjust(points, GM)
elif not args.no_decay:
    print("  no decay branches found: constant-lr curves fitted as measured (they understate what a decayed run reaches)")

def hinge(x, s=0.5): # smooth max(0, x)
    return s * np.logaddexp(0.0, x / s)

def predict(theta, N, T, D, r=None):
    th = np.exp(theta)
    dterm = 0.0 if SINGLE_D else 1.0
    if len(th) == 9: # latent: E, c, r0, A, a, B, b, G, g -- the tokenizer term is a hinge c max(0, r - r0): flat while the tokenizer
        E, c, r0, A, a, B, b, G, g = th #  is good enough for the generator (rFID below the knee r0), rising past it
        return FLOOR + E + c * hinge(r - r0) + A * N ** -a + B * T ** -b + dterm * G * D ** -g
    E, A, a, B, b, G, g = th
    return FLOOR + E + A * N ** -a + B * T ** -b + dterm * G * D ** -g


def _lsq(resid, inits):
    from scipy.optimize import least_squares
    best = None
    for init in inits:
        r = least_squares(resid, np.array(init, float), method='trf', max_nfev=20000)
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(np.sqrt(np.mean(best.fun ** 2)))


def fit(pts, inits=None):
    lat = pts[0]['family'] == 'latent'
    N, T, D = (np.array([p[k] for p in pts], float) for k in ('N', 'T', 'D'))
    r = np.array([p['r'] for p in pts], float) if lat else None
    y = np.log([p['fid'] for p in pts])
    base = ([1.0, 5, -1.0, 8, -1.0, 5, -1.0], [2.0, 8, -1.5, 10, -1.2, 8, -1.5], [0.5, 3, -0.7, 6, -0.7, 3, -0.7])
    if lat: # knee initialised across the measured rFID range
        inits = inits or [[b[0], -1.0, float(np.log(k))] + b[1:] for b in base for k in np.percentile(r, [25, 50, 75])]
    inits = inits or base
    return _lsq(lambda th: np.log(np.maximum(predict(th, N, T, D, r), 1e-6)) - y, inits)


def tok_law(th, P, U):
    r0, p, pi, q, k = np.exp(th)
    return r0 + p * P ** -pi + q * U ** -k


def fit_tok(pts, inits=None):
    P, U, y = (np.array([x[i] for x in pts], float) for i in range(3))
    y = np.log(y)
    inits = inits or ([1.0, 5, -1.0, 6, -1.0], [2.0, 8, -0.5, 8, -1.5], [0.0, 3, -1.5, 4, -0.7])
    return _lsq(lambda th: np.log(np.maximum(tok_law(th, P, U), 1e-6)) - y, inits)


def tok_points(sel=None):
    # (decoder params, updates, rFID-2K) from the full-data study tokenizers' in-loop curves (first eval dropped: off the law)
    return [(t['P'], u, r) for t in (sel or toks) if t['frac'] == 1.0 and t['P'] > 0 for u, r in t['curve'][1:]]


fits = {}
for fam in families:
    pts = [p for p in points if p['family'] == fam]
    if len(pts) < 8:
        print(f"  {fam}: {len(pts)} points, too few to fit (needs >= 8)")
        continue
    th, rms = fit(pts)
    fits[fam] = th
    v = np.exp(th)
    if fam == 'latent':
        print(f"  latent: F = {FLOOR + v[0]:.2f} + {v[1]:.3f} max(0, r - {v[2]:.1f}) + {v[3]:.3g} N^-{v[4]:.3f} + {v[5]:.3g} T^-{v[6]:.3f} + {v[7]:.3g} D^-{v[8]:.3f}   (rms log err {rms:.3f}, {len(pts)} points)")
    else:
        print(f"  pixel:  F = {FLOOR + v[0]:.2f} + {v[1]:.3g} N^-{v[2]:.3f} + {v[3]:.3g} T^-{v[4]:.3f} + {v[5]:.3g} D^-{v[6]:.3f}   (rms log err {rms:.3f}, {len(pts)} points)")
tp = tok_points()
tok_th = None
if len(tp) >= 5:
    tok_th, trms = fit_tok(tp)
    v = np.exp(tok_th)
    sizes_seen = sorted({t['size'] for t in toks if t['frac'] == 1.0})
    print(f"  tokenizer law: r = {v[0]:.2f} + {v[1]:.3g} P^-{v[2]:.3f} + {v[3]:.3g} U^-{v[4]:.3f}   (rms log err {trms:.3f}, {len(tp)} evals, sizes {sizes_seen})"
          + ('  [one size: the size exponent is not identified]' if len(sizes_seen) < 2 else ''))

# generator configurations per family (tested widths, plus wider ones scaled ~ width^2)
cfgs = {}
for r_ in runs:
    cfgs.setdefault(r_['family'], {})[r_['width']] = (r_['params'], r_['fwd_gflops'], r_['batch'])
def gen_ladder(fam):
    c = dict(cfgs.get(fam, {}))
    if c:
        wref = max(c); N0, f0, b0 = c[wref]
        for w in GEN_EXT_WIDTHS:
            if w > wref:
                c[w] = (N0 * (w / wref) ** 2, f0 * (w / wref) ** 2, b0)
    return np.array(list(c.values()), float).T, list(c.keys()) # (N, fwd, batch), widths

# tokenizer configurations: the measured sizes, plus larger paper sizes scaled from the largest measured
tok_cfg = {}
for t in toks:
    if t['frac'] == 1.0 and t['P'] > 0 and t['size']:
        tok_cfg[t['size']] = (t['P'], t['train_gf'], t['enc_gf'])
measured_sizes = set(tok_cfg)
if tok_cfg and not args.measured_tokenizers:
    ref = max(tok_cfg, key=lambda z: tok_cfg[z][0]); P0, tg0, eg0 = tok_cfg[ref]
    unet0 = tg0 / 3 - eg0 # UNet forward FLOPs per image
    for z, c0 in UNET_C0.items():
        if z not in tok_cfg and ref in UNET_C0 and c0 > UNET_C0[ref]:
            s2 = (c0 / UNET_C0[ref]) ** 2
            tok_cfg[z] = (P0 * s2, 3 * (eg0 + unet0 * s2), eg0)


# ---- envelopes ------------------------------------------------------------------------------------------------------------------
def env_pixel(th, D, C):
    (N, fwd, batch), ws = gen_ladder('pixel')
    T = C * 1e6 / (3 * fwd)
    ok = T >= batch * 100
    if not ok.any():
        return None
    f = predict(th, N[ok], T[ok], D)
    i = int(np.argmin(f))
    return float(f[i]), {'width': int(np.array(ws)[ok][i]), 'presentations': float(T[ok][i])}


def env_latent(th, tth, D, C, share=1.0, sizes=None):
    # best (tokenizer size, updates, generator width) at total budget C, `share` of the tokenizer's training compute charged
    (N, fwd, batch), ws = gen_ladder('latent')
    best = None
    for z, (P, tg, eg) in tok_cfg.items():
        if sizes and z not in sizes:
            continue
        rem = C - share * U_GRID * TOK_BATCH * tg / 1e6 - 2 * D * eg / 1e6 # generator budget per tokenizer length
        T = rem[:, None] * 1e6 / (3 * fwd[None, :])
        ok = T >= batch[None, :] * 100
        if not ok.any():
            continue
        r = tok_law(tth, P, U_GRID)[:, None] * np.ones_like(T)
        if R_MAX is not None: # within the measured rFID range only (the rFID term is fitted there; worse tokenizers are extrapolation)
            ok &= r <= R_MAX * 1.001
        f = np.where(ok, predict(th, N[None, :] * np.ones_like(T), np.maximum(T, 1.0), D, r), np.inf)
        i, j = np.unravel_index(int(np.argmin(f)), f.shape)
        if np.isfinite(f[i, j]) and (best is None or f[i, j] < best[0]):
            best = (float(f[i, j]), {'tokenizer': z, 'tok_updates': float(U_GRID[i]), 'r': float(r[i, j]), 'width': int(ws[j]),
                                     'presentations': float(T[i, j])})
    return best


def gap_at(fs, tth, D, C, share=1.0, sizes=None):
    p = env_pixel(fs['pixel'], D, C)
    l = env_latent(fs['latent'], tth, D, C, share, sizes)
    return float(np.log(l[0] / p[0])) if (p and l) else None


def crossings(grid, g):
    xs = []
    for i in range(1, len(grid)):
        if g[i - 1] is not None and g[i] is not None and np.sign(g[i - 1]) != np.sign(g[i]):
            u = g[i - 1] / (g[i - 1] - g[i])
            xs.append({'C': float(np.exp(np.log(grid[i - 1]) + u * np.log(grid[i] / grid[i - 1]))), 'to': 'latent' if g[i] < 0 else 'pixel'})
    return xs


def break_even_share(fs, tth, D, C):
    p = env_pixel(fs['pixel'], D, C)
    if p is None:
        return 'undefined'
    lat = lambda sh: (env_latent(fs['latent'], tth, D, C, sh) or (np.inf,))[0]
    if lat(1.0) <= p[0]:
        return 1.0
    if lat(0.0) > p[0]:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if lat(mid) <= p[0] else (lo, mid)
    return lo


def limits(fs, tth, D):
    v = np.exp(fs['pixel']); w = np.exp(fs['latent']); dterm = 0.0 if SINGLE_D else 1.0
    return float(FLOOR + v[0] + dterm * v[5] * D ** -v[6]), float(FLOOR + w[0] + w[1] * hinge(np.exp(tth[0]) - w[2]) + dterm * w[7] * D ** -w[8])


out = {'fits': {f: np.exp(th).tolist() for f, th in fits.items()}, 'tokenizer_law': np.exp(tok_th).tolist() if tok_th is not None else None,
       'tokenizer_sizes': {z: {'decoder_params': c[0], 'train_gflops_per_image': c[1], 'encode_gflops': c[2], 'measured': z in measured_sizes}
                           for z, c in tok_cfg.items()},
       'frontier': {}, 'crossover': {}, 'backtests': {}}
ready = 'pixel' in fits and 'latent' in fits and tok_th is not None and bool(tok_cfg)

# ---- allocation table --------------------------------------------------------------------------------------------------------------
fracs = sorted({r_['data_frac'] for r_ in runs})
if ready:
    for frac in fracs:
        D = max(r_['train_images'] for r_ in runs if r_['data_frac'] == frac)
        Cs = [p['C'] for p in points if p['data_frac'] == frac]
        alloc = []
        for C in np.geomspace(min(Cs) / 2, max(Cs) * 4, args.grid):
            p = env_pixel(fits['pixel'], D, C); l = env_latent(fits['latent'], tok_th, D, C)
            if p or l:
                alloc.append({'C': float(C), 'pixel': p and {'fid': p[0], **p[1]}, 'latent': l and {'fid': l[0], **l[1]}})
        out['frontier'][str(frac)] = {'D': D, 'allocation': alloc}
        print(f"\ndata {frac:g} (D = {D:,}): fitted envelopes")
        for row in alloc[::max(1, len(alloc) // 8)]:
            p, l = row['pixel'], row['latent']
            print(f"  {row['C']:>12,.0f} PF: pixel " + (f"{p['fid']:6.2f} (W{p['width']})" if p else '   n/a      ')
                  + "  latent " + (f"{l['fid']:6.2f} (W{l['width']}, DiTo-{l['tokenizer']} {l['tok_updates'] / 1e3:,.0f}k updates, rFID {l['r']:.1f})" if l else 'n/a'))

# ---- pixel vs latent: gap, crossovers, limits, break-even share, bootstrap ----------------------------------------------------------
if ready:
    print("\npixel vs latent (gap = latent / pixel envelope; the tokenizer charged in full):")
    rng = np.random.default_rng(0)
    by_run = {f: sorted({p['run'] for p in points if p['family'] == f}) for f in fits}
    boots = []
    raw_pts = [dict(p, fid=p.get('fid_raw', p['fid'])) for p in points]
    for _ in range(args.bootstrap):
        bf = {}
        bpts = points
        if DPAIRS: # the decay pairs resampled too: gamma's uncertainty reaches the forecast
            bpairs = [DPAIRS[i] for i in rng.integers(0, len(DPAIRS), len(DPAIRS))]
            bpts = adjust(raw_pts, fit_gamma(bpairs))
        for f in fits:
            pick = rng.choice(by_run[f], size=len(by_run[f]), replace=True)
            pts = [p for r_ in pick for p in bpts if p['run'] == r_]
            if len(pts) >= 8:
                bf[f] = fit(pts, inits=[fits[f]])[0]
        tsel = []
        for t in toks: # tokenizer evals resampled within each run (keeps every size)
            if t['frac'] == 1.0 and len(t['curve']) > 1:
                c = t['curve'][1:]
                tsel.append(dict(t, curve=[t['curve'][0]] + [c[i] for i in rng.integers(0, len(c), len(c))]))
        if 'pixel' in bf and 'latent' in bf and tsel:
            boots.append((bf, fit_tok(tok_points(tsel), inits=[tok_th])[0]))
    for frac in fracs:
        D = max(r_['train_images'] for r_ in runs if r_['data_frac'] == frac)
        Cs = [p['C'] for p in points if p['data_frac'] == frac]
        cmax = max(Cs)
        grid = np.geomspace(min(Cs) / 2, cmax * args.extrap, 120)
        g = [gap_at(fits, tok_th, D, C) for C in grid]
        gm = [gap_at(fits, tok_th, D, C, sizes=measured_sizes) for C in grid]
        xs, xm = crossings(grid, g), crossings(grid, gm)
        for x in xs + xm:
            x['extrapolated'] = x['C'] > cmax
        inr = [(np.log10(C), v) for C, v in zip(grid, g) if v is not None and C <= cmax]
        trend = float(np.polyfit(*zip(*inr), 1)[0]) if len(inr) >= 3 else None
        pix = sorted((p['C'], p['fid']) for p in points if p['family'] == 'pixel' and p['data_frac'] == frac)
        mgap = []
        if pix:
            pc, pf = np.array(pix).T
            pf = np.minimum.accumulate(pf)
            for r_ in {p['run'] for p in points if p['family'] == 'latent' and p['data_frac'] == frac}:
                rp = sorted((p['C'], p['fid']) for p in points if p['run'] == r_)
                for (c, _), f in zip(rp, np.minimum.accumulate([f for _, f in rp])):
                    if pc[0] <= c <= pc[-1]:
                        mgap.append((float(np.log10(c)), float(np.log(f / np.interp(np.log(c), np.log(pc), pf)))))
        mtrend = float(np.polyfit(*zip(*mgap), 1)[0]) if len({x for x, _ in mgap}) >= 3 else None
        lp, ll = limits(fits, tok_th, D)
        sgrid = np.geomspace(min(Cs) / 2, cmax * args.extrap, 40)
        shares = [break_even_share(fits, tok_th, D, C) for C in sgrid]
        firsts, none_, lower, bands, sbands = [], 0, 0, [], []
        for bf, bt in boots:
            gb = [gap_at(bf, bt, D, C) for C in grid]
            bands.append(gb)
            xb = crossings(grid, gb)
            if xb:
                firsts.append(xb[0]['C'])
            none_ += int(not xb)
            a_, b_ = limits(bf, bt, D)
            lower += int(b_ < a_)
            sbands.append([break_even_share(bf, bt, D, C) for C in sgrid])
        pct = lambda v: [float(np.percentile(v, q)) for q in (10, 50, 90)] if len(v) >= 5 else None
        band = [pct([b[i] for b in bands if b[i] is not None]) for i in range(len(grid))]
        sband = [pct([0.0 if b[i] is None else b[i] for b in sbands if b[i] != 'undefined']) for i in range(len(sgrid))]
        nb = max(len(boots), 1)
        res = {'D': D, 'measured_max_pflops': cmax, 'grid': grid.tolist(), 'log_gap': g, 'log_gap_measured_tokenizers': gm,
               'log_gap_band_10_50_90': band, 'crossovers': xs, 'crossovers_measured_tokenizers': xm,
               'trend_log_gap_per_decade_fit': trend, 'measured_gap_points': mgap, 'trend_log_gap_per_decade_measured': mtrend,
               'limit': {'pixel': lp, 'latent': ll},
               'amortization': {'grid': sgrid.tolist(), 'break_even_share': [None if v == 'undefined' else (-1.0 if v is None else v) for v in shares],
                                'band_10_50_90': sband, 'note': '1 = ahead fully charged; -1 = behind even with a free tokenizer; models per tokenizer = 1 / share'},
               'bootstrap': {'n': len(boots), 'first_crossover_10_50_90': pct(firsts), 'share_no_crossover': none_ / nb,
                             'share_latent_limit_lower': lower / nb}}
        out['crossover'][str(frac)] = res
        lead = lambda v: f"{'latent' if v < 0 else 'pixel'} ahead by {abs(np.exp(-v) - 1) if v < 0 else np.exp(v) - 1:.0%}"
        at = [(C, v) for C, v in zip(grid, g) if v is not None and min(Cs) <= C <= cmax]
        print(f"  data {frac:g}: measured {min(Cs):,.0f}-{cmax:,.0f} PF" + (f"; at {at[0][0]:,.0f} PF {lead(at[0][1])}, at {at[-1][0]:,.0f} PF {lead(at[-1][1])}" if at else ''))
        print("    gap trend over the measured range: " + (f"{trend:+.3f}" if trend is not None else 'n/a') + " log-gap / decade (fits), "
              + (f"{mtrend:+.3f} (measured, {len(mgap)} points)" if mtrend is not None else 'n/a (measured)') + "; negative = latent gaining")
        fmt = lambda xx: ', '.join(f"{x['C']:,.0f} PF -> {x['to']}" + (' (extrapolated)' if x['extrapolated'] else '') for x in xx) or f"none up to {grid[-1]:,.0f} PF"
        print(f"    crossovers: {fmt(xs)}" + ('' if args.measured_tokenizers else f"  |  measured tokenizer sizes only: {fmt(xm)}"))
        print(f"    infinite-compute limits at this data size: pixel {lp:.2f}, latent {ll:.2f} -> "
              + ('the same (within 1%: both at or near the floor)' if abs(ll / lp - 1) < 0.01 else f"{'latent' if ll < lp else 'pixel'} ahead in the limit")
              + ('; pixel ahead at every budget searched and in the limit: no crossover under the fitted laws'
                 if not xs and ll >= lp and all(v is None or v > 0 for v in g) else ''))
        def _sh(v):
            return 'n/a' if v == 'undefined' else ('never (behind even with a free tokenizer)' if v is None else
                   ('fully charged' if v >= 1 else (f'{v:.2f} (a tokenizer serving >= {1 / v:.1f} models)' if v > 0 else 'never')))
        inr_i = [i for i, C in enumerate(sgrid) if min(Cs) <= C <= cmax]
        picks = sorted(set(inr_i[::max(1, len(inr_i) // 3)] + inr_i[-1:] + [len(sgrid) // 2, len(sgrid) - 1]))
        print("    break-even tokenizer share: " + '; '.join(f"{sgrid[i]:,.0f} PF{'' if sgrid[i] <= cmax else ' (extrap.)'}: {_sh(shares[i])}" for i in picks))
        b_ = res['bootstrap']
        print(f"    bootstrap ({b_['n']} refits): no crossover in range {b_['share_no_crossover']:.0%}, latent limit lower {b_['share_latent_limit_lower']:.0%}"
              + (f", first crossover 10/50/90% {', '.join(f'{c:,.0f}' for c in b_['first_crossover_10_50_90'])} PF" if b_['first_crossover_10_50_90'] else ''))


# ---- backtests ------------------------------------------------------------------------------------------------------------------
def backtest(name, held):
    train = [p for p in points if not held(p)]
    test = [p for p in points if held(p)]
    if not test:
        return
    ff = {}
    for f in families:
        pts = [p for p in train if p['family'] == f]
        if len(pts) >= 8:
            ff[f] = fit(pts)[0]
    errs, per_run = [], {}
    for p in test:
        if p['family'] in ff:
            e = abs(float(np.log(predict(ff[p['family']], p['N'], p['T'], p['D'], p['r'])) - np.log(p['fid'])))
            errs.append(e)
            per_run.setdefault(p['run'], []).append(e)
    r = {'n': len(errs), 'mean_abs_log_err': float(np.mean(errs)) if errs else None,
         'mean_abs_log_err_per_run': float(np.mean([np.mean(v) for v in per_run.values()])) if per_run else None}
    out['backtests'][name] = r
    print(f"  {name:<26} {r['n']:>4} points: |log err| {r['mean_abs_log_err'] or float('nan'):.3f} (per run {r['mean_abs_log_err_per_run'] or float('nan'):.3f})")

print("\nbacktests (refit without, predict):")
wmax = max((r_['width'] for r_ in runs if r_['width'] != args.predict_width), default=0)
backtest(f'withhold width {wmax}', lambda p: p['width'] == wmax)
backtest('withhold late anchors', lambda p: p.get('late', False))
if len({p['data_frac'] for p in points}) > 1: # (with one data size the data term is not identified)
    for frac in sorted({p['data_frac'] for p in points}):
        backtest(f'withhold data {frac:g}', lambda p, f=frac: p['data_frac'] == f)
if tok_th is not None: # the tokenizer law on each tokenizer's late evals, fitted on the first half of its updates
    early = [dict(t, curve=[c for c in t['curve'] if c[0] <= t['curve'][-1][0] / 2]) for t in toks if t['curve']]
    late = [(t['P'], u, r) for t in toks if t['frac'] == 1.0 and t['curve'] for u, r in t['curve'] if u > t['curve'][-1][0] / 2]
    if len(tok_points(early)) >= 5 and late:
        th_e = fit_tok(tok_points(early), inits=[tok_th])[0]
        e = [abs(float(np.log(tok_law(th_e, P, U)) - np.log(r))) for P, U, r in late]
        out['backtests']['tokenizer law: late evals'] = {'n': len(e), 'mean_abs_log_err': float(np.mean(e))}
        print(f"  {'tokenizer law: late evals':<26} {len(e):>4} points: |log err| {np.mean(e):.3f}")

# ---- in-loop FID-2K vs final FID-10K: does the 2K metric move the pixel-vs-latent picture? ----------------------------------------
# Every finished run has both at its last checkpoint (in-loop: post-hoc EMA 0.10, tracked CFG, 2K samples; final: CFG search, then
# the best EMA, 10K fresh samples). An offset that is the same for both families leaves the crossovers where they are (2K = 10K + c);
# a family difference d shifts the 2K gap by d. Flagged when d exceeds a quarter of the typical measured pixel-vs-latent gap near
# parity (or 0.5 FID): then the in-loop guided FID should use more samples (5K or 10K).
offs = {}
for r_ in runs:
    if r_['final_fid'] is not None and r_['points']:
        last = max(r_['points'], key=lambda p: p['it'])
        offs.setdefault(r_['family'], []).append((r_['id'], last['fid'], r_['final_fid'], last['fid'] - r_['final_fid']))
if len(offs) == 2:
    print("\nin-loop guided FID-2K vs final FID-10K at each finished run's last checkpoint:")
    for fam in sorted(offs):
        for i, a, b, o in offs[fam]:
            print(f"  {fam:<7} {i:<44} 2K {a:6.2f}  10K {b:6.2f}  offset {o:5.2f}")
    mo = {f: float(np.mean([o for *_, o in v])) for f, v in offs.items()}
    sd = {f: float(np.std([o for *_, o in v])) for f, v in offs.items()}
    # the offset also grows with the FID level (finite-sample bias), so the family effect is read at equal level:
    # offset = a + b FID-2K + d [pixel] (least squares); with < 4 runs, the plain difference of means
    rows = [(a, 1.0 if f == 'pixel' else 0.0, o) for f, v in offs.items() for _, a, _, o in v]
    if len(rows) >= 4 and len({x[1] for x in rows}) == 2:
        X = np.array([[1.0, a, f] for a, f, _ in rows]); y = np.array([o for *_, o in rows])
        (_, b_lvl, d), *_ = np.linalg.lstsq(X, y, rcond=None)
        d = float(d)
    else:
        b_lvl, d = None, mo['pixel'] - mo['latent']
    gaps = [abs(v) for fr in out.get('crossover', {}).values() for v in [x[1] for x in fr.get('measured_gap_points', [])]]
    typical = float(np.median(gaps)) * 25 if gaps else None # log-gap -> FID-2K units near FID ~25
    lim = max(0.5, 0.25 * typical) if typical else 0.5
    flag = abs(d) > lim
    out['fid2k_vs_10k'] = {'offsets': {f: [list(x) for x in v] for f, v in offs.items()}, 'mean_offset': mo, 'sd_offset': sd,
                           'family_difference_at_equal_level': d, 'offset_per_fid2k': b_lvl, 'limit': lim, 'flag': flag}
    print(f"  mean offset: pixel {mo['pixel']:.2f} (sd {sd['pixel']:.2f}), latent {mo['latent']:.2f} (sd {sd['latent']:.2f}); "
          + (f"offset per FID-2K point {b_lvl:+.3f}; " if b_lvl is not None else '')
          + f"family difference at equal level {d:+.2f} (limit {lim:.2f})"
          + (" -> FLAG: the 2K metric shifts the pixel-vs-latent gap; raise the in-loop guided FID to 5K or 10K" if flag else
             " -> the 2K metric leaves the picture unchanged (a shared offset)"))

# ---- ledger ---------------------------------------------------------------------------------------------------------------------
ledger = []
for r_ in runs:
    last = max(r_['points'], key=lambda p: p['it']) if r_['points'] else None
    gen_pf = last['gen_pflops'] if last else None
    vl = [v for _, v in predict_fid.history(r_['run'], 'eval/val_loss')] # held-out loss rising from its minimum = memorization
    vmin, vfin = (min(vl), vl[-1]) if vl else (None, None)
    rise = (vfin / vmin - 1) if vl else None
    if rise is not None and rise > 0.02:
        print(f"warning: {r_['id']} (data {r_['data_frac']:g}): held-out loss {vfin:.4f} is {rise:.1%} above its minimum {vmin:.4f} (memorization?)")
    ledger.append({'id': r_['id'], 'family': r_['family'], 'width': r_['width'], 'data_frac': r_['data_frac'], 'params': r_['params'],
                   'tokenizer_size': r_['tok_size'], 'tokenizer_updates': r_['tok_updates'], 'tokenizer_rfid_2k': r_['r'],
                   'val_loss_min': vmin, 'val_loss_final': vfin, 'val_loss_rise': rise, 'updates': last['it'] if last else None,
                   'generator_pflops': gen_pf, 'tokenizer_and_encoding_pflops': r_['offset_pflops'],
                   'total_training_pflops': (r_['offset_pflops'] + gen_pf) if gen_pf else None, 'train_hours': r_['hours'], 'final_fid': r_['final_fid']})
with open(os.path.join(args.study, 'ledger.csv'), 'w') as f:
    keys = list(ledger[0])
    f.write(','.join(keys) + '\n')
    for row in ledger:
        f.write(','.join('' if row[k] is None else str(row[k]) for k in keys) + '\n')
out['ledger'] = ledger
out['experiment_train_hours'] = sum(r_['hours'] for r_ in runs)

# ---- forecasts for a held-out width ---------------------------------------------------------------------------------------------
if args.predict_width and fits:
    w = args.predict_width
    D = max(r_['train_images'] for r_ in runs)
    fc = {'width': w, 'families': {}}
    Ts = np.geomspace(1e6, 1e9, 40)
    for fam, th in fits.items():
        wref = max(cfgs[fam]); N0, f0, _ = cfgs[fam][wref]
        N, fwd = N0 * (w / wref) ** 2, f0 * (w / wref) ** 2
        if fam == 'pixel':
            fc['families']['pixel'] = {'params_est': N, 'fwd_gflops_est': fwd, 'offset_pflops': 0.0,
                                       'curve': [{'presentations': float(T), 'total_pflops': T * 3 * fwd / 1e6, 'fid': float(predict(th, N, T, D))} for T in Ts]}
            continue
        for z in sorted(measured_sizes): # latent on each size's study tokenizer (its last checkpoint: the one B uses)
            lr_ = [r_ for r_ in runs if r_['family'] == 'latent' and r_['data_frac'] == 1.0 and r_['tok_size'] == z]
            if not lr_:
                continue
            ref = max(lr_, key=lambda r_: r_['tok_updates'])
            fc['families'][f'latent-{z}'] = {'params_est': N, 'fwd_gflops_est': fwd, 'offset_pflops': ref['offset_pflops'], 'r': ref['r'],
                                             'tok_updates': ref['tok_updates'],
                                             'curve': [{'presentations': float(T), 'total_pflops': ref['offset_pflops'] + T * 3 * fwd / 1e6,
                                                        'fid': float(predict(th, N, T, D, ref['r']))} for T in Ts]}
    body = json.dumps(fc, indent=1, sort_keys=True)
    path = os.path.join(args.study, f'predictions_w{w}.json')
    with open(path, 'w') as f:
        f.write(body)
    with open(path + '.sha256', 'w') as f:
        f.write(hashlib.sha256(body.encode()).hexdigest() + '\n')
    print(f"\nforecasts for width {w} written to {path} (sha256 alongside)")

with open(os.path.join(args.study, 'frontier.json'), 'w') as f:
    json.dump(out, f, indent=1)

# ---- plots ----------------------------------------------------------------------------------------------------------------------
try:
    import plot_style as ps
    plt = ps.setup()
    col = {'pixel': ps.CATEGORICAL[0], 'latent': ps.CATEGORICAL[1]}
    mk = {'pixel': ps.MARKERS[0], 'latent': ps.MARKERS[1]}
    fr = list(out['frontier'])
    if fr:
        fig, axes = plt.subplots(1, len(fr), figsize=(7.5 * len(fr), 5.4), facecolor=ps.SURFACE, squeeze=False)
        # measured points: marker = model width (the same for both families), shade = width within a family (light -> dark:
        # pixel blues, latent oranges), fill = tokenizer (latent: filled = the tuned size, hollow = larger tokenizers)
        import matplotlib.cm as cm
        wnames = {192: 'W192', 256: 'W256', 384: 'S', 512: 'W512', 768: 'B', 1024: 'L'}
        all_w = sorted({p['width'] for p in points})
        w_mark = {w: ps.MARKERS[i % len(ps.MARKERS)] for i, w in enumerate(all_w)}
        ramp = {'pixel': cm.Blues, 'latent': cm.Oranges}
        tok_of = {r_['id']: r_['tok_size'] for r_ in runs}
        small_tok = min((t for t in tok_of.values() if t), key=lambda z: UNET_C0.get(z, 0), default=None)
        for a, frac in zip(axes[0], fr):
            for fam in ('pixel', 'latent'):
                pts = [p for p in points if p['family'] == fam and str(p['data_frac']) == frac]
                ws = sorted({p['width'] for p in pts})
                for k, w in enumerate(ws):
                    shade = ramp[fam](0.45 + 0.5 * k / max(1, len(ws) - 1))
                    for tz in sorted({tok_of.get(p['run']) for p in pts if p['width'] == w}, key=lambda z: (z is None, str(z))):
                        sel = [p for p in pts if p['width'] == w and tok_of.get(p['run']) == tz]
                        hollow = fam == 'latent' and tz is not None and tz != small_tok
                        a.plot([p['C'] for p in sel], [p['fid'] for p in sel], ls='none', marker=w_mark[w], ms=5.5, mew=1.2,
                               color=shade, mfc='none' if hollow else shade, mec=shade if hollow else ps.SURFACE, alpha=0.9,
                               label=f"{fam} {wnames.get(w, f'W{w}')}" + (f' (DiTo-{tz})' if fam == 'latent' and tz else ''))
                if DPAIRS and float(frac) == 1.0: # the measured decay branches
                    dp = [q for q in DPAIRS if q['family'] == fam]
                    sel_ = []
                    for q in dp: # at the branch end's total compute, in in-loop units: FLOOR + gamma x (the constant run's FID-2K there - FLOOR)
                        r_ = next((x for x in runs if x['id'] == q['src']), None)
                        g_ = curve_at(r_['run'], q['epochs']) if r_ else None
                        if g_ is not None:
                            g_ += args.latent_shift if fam == 'latent' else 0.0
                            sel_.append((r_['offset_pflops'] + q['T'] * 3 * r_['fwd_gflops'] / 1e6, FLOOR + q['gamma'] * (g_ - FLOOR)))
                    if sel_:
                        a.plot(*zip(*sel_), ls='none', marker='*', ms=11, color=ramp[fam](0.9), mec=ps.INK, mew=0.6, label=f'{fam} decay branches (measured)')
                cur = [(r_['C'], r_[fam]['fid']) for r_ in out['frontier'][frac]['allocation'] if r_[fam]]
                if cur:
                    a.plot(*zip(*cur), color=col[fam], lw=2, label=f'{fam} envelope (fit)')
            a.set_xscale('log'); a.set_yscale('log')
            ps.style_axis(a, 'total training compute (PFLOPs: tokenizer + encoding + generator)', 'guided FID-2K' + ('' if not DPAIRS else ' (lr-decay adjusted)'), f"data {float(frac):g}")
            a.legend(fontsize=6.5, frameon=False, labelcolor=ps.INK_2, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(args.study, 'frontier.png'), dpi=130, facecolor=ps.SURFACE)
    if out['crossover']:
        fc_ = list(out['crossover'])
        fig, axes = plt.subplots(2, len(fc_), figsize=(5.6 * len(fc_), 7.6), facecolor=ps.SURFACE, squeeze=False)
        for a, frac in zip(axes[0], fc_):
            r_ = out['crossover'][frac]; G_ = np.array(r_['grid'])
            ok = [i for i, b in enumerate(r_['log_gap_band_10_50_90']) if b]
            if ok:
                bb = np.exp(np.array([r_['log_gap_band_10_50_90'][i] for i in ok]))
                a.fill_between(G_[ok], bb[:, 0], bb[:, 2], color=ps.CATEGORICAL[0], alpha=0.18, lw=0, label='bootstrap 10-90%')
            for key, ls, lab in (('log_gap', '-', 'fitted laws'), ('log_gap_measured_tokenizers', '--', 'measured tokenizer sizes only')):
                okg = [i for i, v in enumerate(r_[key]) if v is not None]
                if okg and not (key != 'log_gap' and args.measured_tokenizers):
                    a.plot(G_[okg], np.exp([r_[key][i] for i in okg]), color=ps.CATEGORICAL[0], lw=2 if ls == '-' else 1.2, ls=ls, label=lab)
            if r_['measured_gap_points']:
                mx, my = zip(*r_['measured_gap_points'])
                a.plot(10 ** np.array(mx), np.exp(my), ls='none', marker='o', ms=4, color=ps.CATEGORICAL[1], alpha=0.7, label='measured latent runs')
            a.axhline(1.0, color=ps.INK_2, lw=1)
            a.axvspan(G_[0], r_['measured_max_pflops'], color=ps.INK_2, alpha=0.06, lw=0)
            a.set_xscale('log'); a.set_yscale('log')
            vals = np.exp([v for v in r_['log_gap'] if v is not None] + [y for _, y in r_['measured_gap_points']])
            if len(vals):
                a.set_ylim(max(vals.min() * 0.9, 1 / 3), min(vals.max() * 1.1, 3.0))
            ps.style_axis(a, 'total training compute (PFLOPs, tokenizer charged in full)', 'latent FID / pixel FID',
                          f"data {float(frac):g}: above 1 = pixel ahead (shaded: measured range)")
            a.legend(fontsize=7, frameon=False, labelcolor=ps.INK_2)
        for a, frac in zip(axes[1], fc_):
            am = out['crossover'][frac]['amortization']; G_ = np.array(am['grid'])
            okb = [i for i, b in enumerate(am['band_10_50_90']) if b]
            if okb:
                bb = np.array([am['band_10_50_90'][i] for i in okb])
                a.fill_between(G_[okb], bb[:, 0], bb[:, 2], color=ps.CATEGORICAL[0], alpha=0.18, lw=0, label='bootstrap 10-90%')
            oks = [i for i, v in enumerate(am['break_even_share']) if v is not None]
            a.plot(G_[oks], [max(am['break_even_share'][i], 0.0) for i in oks], color=ps.CATEGORICAL[0], lw=2, label='fitted laws')
            a.axvspan(G_[0], out['crossover'][frac]['measured_max_pflops'], color=ps.INK_2, alpha=0.06, lw=0)
            a.set_xscale('log'); a.set_ylim(-0.03, 1.05)
            sec = a.secondary_yaxis('right', functions=(lambda x: 1 / np.maximum(x, 1e-3), lambda y: 1 / np.maximum(y, 1e-3)))
            sec.set_ticks([1, 2, 4, 10]); sec.set_ylabel('models sharing the tokenizer', color=ps.INK_2, fontsize=8)
            ps.style_axis(a, 'total training compute (PFLOPs)', 'tokenizer share chargeable',
                          f"data {float(frac):g}: break-even tokenizer share (0 = never)")
            a.legend(fontsize=7, frameon=False, labelcolor=ps.INK_2)
        fig.tight_layout()
        fig.savefig(os.path.join(args.study, 'crossover.png'), dpi=130, facecolor=ps.SURFACE)
    print(f"wrote {args.study}/frontier.json, frontier.png, crossover.png, ledger.csv")
except Exception as e: # plotting never blocks the numbers
    print(f"(plot skipped: {type(e).__name__}: {e}); wrote {args.study}/frontier.json, ledger.csv")
