"""
Total-training-compute frontiers for the pixels-vs-DiTo-latents allocation study (queues/study.sh), the cost ledger, the
backtests and the frozen forecasts for B.

Input: {study}/manifest.jsonl, one line per generator run: {"id", "family" ('pixel' or 'latent-<tokenizer level>'),
"width", "data_frac", "run" (run directory), "tokenizer" (checkpoint or null), "tokenizer_pflops", "encode_pflops"}. For every
run it reads config.json (measured forward FLOPs, batch, trunk params, training images; latent runs' train_pflops_offset =
tokenizer training + dataset encoding) and its in-loop guided FID at every eval (val/guided_fid: post-hoc EMA 0.10 with a
small CFG search, the same sample count everywhere; {run}/eval_final holds the finished run's final evaluation, reported in the
ledger). A point = (family, trunk params N, presentations T, training images D, total training compute C = offset + T x 3 x
forward FLOPs, guided FID).

Model, per family (fitted in log-FID, least squares, positive coefficients):
    F(N, T, D) = E + A N^-a + B T^-b + G D^-g
the irreducible part E, a size term, a training-length term and a data term (the latent families' E absorbs their
tokenizer's floor). Frontier at data size D and total budget C: for every family and every candidate width (the tested ones,
or --widths), T = (C - offset_family(D)) / (3 x forward FLOPs(N)); the family's envelope is the best width, the overall
choice the best family. Reported: the allocation (family, width, duration) at each budget on a log grid, the budgets where
the winning family changes (the inflection points), and the measured lower envelope for coverage.

Backtests (refit without some points, predict them): withholding S (the largest width), the late anchors (> half of each
run), and each data size in turn; reported as mean |log FID error| and whether the predicted winner at each withheld
point's budget matches the measured one. Checkpoints of one run are correlated: errors are also averaged per run first.

Pixel vs latent (the study's question), per data size: the gap = best latent family's envelope / pixel's envelope at each total
budget, with widths beyond the tested ones allowed (params and FLOPs scaled as width^2 from the largest tested, up to 2048) so the
envelopes keep improving past the measured range; budgets up to --extrap x the largest measured. Reported: the crossovers (where
the gap changes sign), each marked measured-range or extrapolated; the gap's trend (change of log gap per decade of compute, from
the fits over the measured range, and from the measured points: each latent run's best FID against pixel's measured envelope at
the same budget); the asymptotes at this data size (N, T -> infinity: E + G D^-g per family): if latent's is not below pixel's,
the fitted laws have pixel ahead at every compute (no crossover). Uncertainty: --bootstrap refits, resampling whole runs within
each family (a run's checkpoints are correlated): the first crossover's 10-90% interval, the share of refits with none in the
search range, the share with latent's asymptote lower. The tokenizer is charged in full to every latent run (in practice
tokenizers are retrained per model and within scaling studies). Amortization, for the reader to judge: at each budget, the
break-even share = the largest fraction of the tokenizer's training compute latent can be charged and still match pixel (1 = ahead
fully charged; 0.25 = only if the tokenizer serves >= 4 models; never = behind even with a free tokenizer), with its bootstrap
band. crossover.png: the gap (top) and the break-even share (bottom), measured range shaded.

--predict_width: forecast curves for a held-out width (B = 768) for every family at the full data size, written with a
sha256 to {study}/predictions_w{width}.json before B is trained (study.sh freezes it; later runs compare against it).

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

parser = argparse.ArgumentParser()
parser.add_argument('--study', default='runs/study')
parser.add_argument('--widths', default='', help='candidate widths for the allocation (default: the tested ones)')
parser.add_argument('--predict_width', type=int, default=0)
parser.add_argument('--grid', type=int, default=60, help='budgets on the log grid')
parser.add_argument('--extrap', type=float, default=1000, help='crossover search up to this multiple of the largest measured budget')
parser.add_argument('--bootstrap', type=int, default=200, help='run-level bootstrap refits for the crossover uncertainty')
args = parser.parse_args()


def load_eval(d):
    fs = glob.glob(os.path.join(d, 'eval_*.json'))
    if not fs:
        return None
    r = json.load(open(fs[0]))
    f = r.get('final', {})
    re_ = [v['fid'] for k, v in f.items() if isinstance(v, dict) and 'fid' in v]
    return min(re_) if re_ else min(r['fid'].values())


runs, points = [], []
for line in open(os.path.join(args.study, 'manifest.jsonl')):
    m = json.loads(line)
    cfg = json.load(open(os.path.join(m['run'], 'config.json')))
    res = cfg['resolved']
    fwd, batch = res['fwd_gflops'], res['effective_batch_size']
    offset = res.get('train_pflops_offset', 0.0) or 0.0
    N = res.get('params') or res.get('trunk_params')
    D = res.get('train_images')
    hours = 0.0
    log = os.path.join(m['run'], 'train_log.jsonl')
    if os.path.exists(log):
        rows = [json.loads(l) for l in open(log)]
        hours = max((r.get('train_hours', 0) for r in rows), default=0.0)
    run = dict(m, fwd_gflops=fwd, batch=batch, offset_pflops=offset, params=N, train_images=D, hours=hours, points=[])
    import predict_fid
    for e, fid in predict_fid.history(m['run'], 'val/guided_fid'): # the in-loop guided curve (post-hoc EMA 0.10, small CFG search)
        it = int(round(e * predict_fid.FULL_TRAIN / batch))
        p = dict(run=m['id'], family=m['family'], width=m['width'], data_frac=m['data_frac'], N=N, T=it * batch, D=D, it=it,
                 gen_pflops=it * batch * 3 * fwd / 1e6, C=offset + it * batch * 3 * fwd / 1e6, fid=fid)
        run['points'].append(p)
        points.append(p)
    if run['points']:
        last = max(run['points'], key=lambda p: p['it'])
        for p in run['points']:
            p['late'] = p['it'] > 0.5 * last['it']
    run['final_fid'] = load_eval(os.path.join(m['run'], 'eval_final'))
    runs.append(run)
assert points, 'no anchor evaluations yet'
families = sorted({p['family'] for p in points})
print(f"{len(runs)} runs, {len(points)} guided anchor points; families {families}")

# ---- the model ------------------------------------------------------------------------------------------------------------
def predict(theta, N, T, D):
    E, A, a, B, b, G, g = np.exp(theta)
    return E + A * N ** -a + B * T ** -b + G * D ** -g

def fit(pts, inits=None):
    N = np.array([p['N'] for p in pts], float); T = np.array([p['T'] for p in pts], float)
    D = np.array([p['D'] for p in pts], float); y = np.log([p['fid'] for p in pts])
    def resid(th):
        return np.log(np.maximum(predict(th, N, T, D), 1e-6)) - y
    best = None
    try:
        from scipy.optimize import least_squares
        for init in (inits or ([1.0, 5, -1.0, 8, -1.0, 5, -1.0], [2.0, 8, -1.5, 10, -1.2, 8, -1.5], [0.5, 3, -0.7, 6, -0.7, 3, -0.7])):
            r = least_squares(resid, np.array(init), method='trf', max_nfev=20000)
            if best is None or r.cost < best.cost:
                best = r
        return best.x, float(np.sqrt(np.mean(best.fun ** 2)))
    except ImportError: # coarse fallback: random search
        rng = np.random.default_rng(0)
        cand = rng.normal([1, 5, -1, 8, -1, 5, -1], 1.5, size=(20000, 7))
        errs = [np.mean(resid(c) ** 2) for c in cand]
        c = cand[int(np.argmin(errs))]
        return c, float(np.sqrt(min(errs)))

fits = {}
for fam in families:
    pts = [p for p in points if p['family'] == fam]
    if len(pts) < 8:
        print(f"  {fam}: {len(pts)} points, too few to fit (needs >= 8)")
        continue
    th, rms = fit(pts)
    fits[fam] = th
    E, A, a, B, b, G, g = np.exp(th)
    print(f"  {fam}: F = {E:.2f} + {A:.3g} N^-{a:.3f} + {B:.3g} T^-{b:.3f} + {G:.3g} D^-{g:.3f}   (rms log err {rms:.3f}, {len(pts)} points)")

# per family and width: forward FLOPs and params (the tested configurations); per family and data size: the offset
cfgs = {}
for r in runs:
    cfgs.setdefault(r['family'], {})[r['width']] = (r['params'], r['fwd_gflops'], r['batch'])
offsets, tok_pf = {}, {}
for r in runs:
    offsets[(r['family'], r['data_frac'])] = r['offset_pflops']
    # the tokenizer-training part of the offset (the dataset encoding is always charged)
    tok_pf[(r['family'], r['data_frac'])] = min(r.get('tokenizer_pflops') or max(r['offset_pflops'] - (r.get('encode_pflops') or 0.0), 0.0), r['offset_pflops'])

def allocation(fam_fits, data_frac, D, C, widths=None):
    # best (family, width, T, predicted FID) at total budget C
    best = None
    for fam, th in fam_fits.items():
        off = offsets.get((fam, data_frac))
        if off is None or C <= off:
            continue
        for w, (N, fwd, batch) in cfgs.get(fam, {}).items():
            if widths and w not in widths:
                continue
            T = (C - off) * 1e6 / (3 * fwd)
            if T < batch * 100:
                continue
            f = float(predict(th, N, T, D))
            if best is None or f < best[3]:
                best = (fam, w, T, f)
    return best

widths = [int(w) for w in args.widths.split(',')] if args.widths else None
out = {'fits': {f: np.exp(th).tolist() for f, th in fits.items()}, 'frontier': {}, 'backtests': {}}
for frac in sorted({r['data_frac'] for r in runs}):
    D = max(r['train_images'] for r in runs if r['data_frac'] == frac)
    Cs = [p['C'] for p in points if p['data_frac'] == frac]
    if not Cs or not fits:
        continue
    grid = np.geomspace(min(Cs) / 2, max(Cs) * 4, args.grid)
    alloc, switches, prev = [], [], None
    for C in grid:
        a_ = allocation(fits, frac, D, C, widths)
        if a_ is None:
            continue
        per_family = {}
        for fam in fits:
            b_ = allocation({fam: fits[fam]}, frac, D, C, widths)
            if b_:
                per_family[fam] = {'width': b_[1], 'presentations': b_[2], 'fid': b_[3]}
        alloc.append({'C': float(C), 'family': a_[0], 'width': a_[1], 'presentations': a_[2], 'fid': a_[3], 'per_family': per_family})
        if prev and a_[0] != prev:
            switches.append({'C': float(C), 'from': prev, 'to': a_[0]})
        prev = a_[0]
    # measured envelope: the best measured FID at or below each budget, per family
    meas = {}
    for fam in families:
        pts = sorted((p['C'], p['fid']) for p in points if p['family'] == fam and p['data_frac'] == frac)
        env, best = [], float('inf')
        for c, f in pts:
            best = min(best, f)
            env.append((c, best))
        meas[fam] = env
    out['frontier'][str(frac)] = {'D': D, 'allocation': alloc, 'switches': switches, 'measured_envelope': meas}
    print(f"\ndata {frac:g} (D = {D:,}): winning family changes at " + (', '.join(f"{s['C']:,.0f} PF ({s['from']} -> {s['to']})" for s in switches) or 'no budget in range'))
    for row in alloc[::max(1, len(alloc) // 8)]:
        print(f"  {row['C']:>12,.0f} PF: {row['family']:<14} width {row['width']:>4}  {row['presentations'] / 1e6:8.1f}M images  FID {row['fid']:.2f}")

# ---- pixel vs latent: gap, crossovers, asymptotes, bootstrap -----------------------------------------------------------------
EXT_WIDTHS = (512, 768, 1024, 1536, 2048)

def ladder(fam):
    # tested configurations plus wider ones (params, FLOPs ~ width^2 from the largest tested): the envelope keeps scaling past S
    c = dict(cfgs.get(fam, {}))
    if c:
        wref = max(c); N0, f0, b0 = c[wref]
        for w in EXT_WIDTHS:
            if w > wref:
                c[w] = (N0 * (w / wref) ** 2, f0 * (w / wref) ** 2, b0)
    return c

_ladders = {}
def envelope(th, fam, frac, D, C, share=1.0):
    # best FID over the width ladder at total budget C, with `share` of the tokenizer's training compute charged
    off = offsets.get((fam, frac))
    if off is None:
        return None
    off = off - (1.0 - share) * tok_pf.get((fam, frac), 0.0)
    if C <= off:
        return None
    if fam not in _ladders:
        _ladders[fam] = np.array(list(ladder(fam).values()), float).T # N, fwd, batch
    N, fwd, batch = _ladders[fam]
    T = (C - off) * 1e6 / (3 * fwd)
    ok = T >= batch * 100
    return float(np.min(predict(th, N[ok], T[ok], D))) if ok.any() else None

def break_even_share(fam_fits, frac, D, C):
    # the largest share of the tokenizer's training compute latent can be charged at budget C and still match pixel's envelope:
    # 1.0 = latent ahead fully charged; None = behind even with a free tokenizer; the tokenizer must serve >= 1 / share models
    p = envelope(fam_fits['pixel'], 'pixel', frac, D, C) if 'pixel' in fam_fits else None
    lat = [f for f in fam_fits if f.startswith('latent')]
    if p is None or not lat:
        return 'undefined'
    def lat_at(sh):
        v = [x for x in (envelope(fam_fits[f], f, frac, D, C, sh) for f in lat) if x is not None]
        return min(v) if v else float('inf')
    if lat_at(1.0) <= p:
        return 1.0
    if lat_at(0.0) > p:
        return None
    lo, hi = 0.0, 1.0 # lat_at(lo) <= p < lat_at(hi); latent's FID rises with the charged share
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if lat_at(mid) <= p else (lo, mid)
    return lo

def gap_curve(fam_fits, frac, D, grid):
    # log(best latent / pixel) at each budget (None where a side is undefined)
    lat = [f for f in fam_fits if f.startswith('latent')]
    out_ = []
    for C in grid:
        p = envelope(fam_fits['pixel'], 'pixel', frac, D, C) if 'pixel' in fam_fits else None
        ls = [v for v in (envelope(fam_fits[f], f, frac, D, C) for f in lat) if v is not None]
        out_.append(float(np.log(min(ls) / p)) if (p and ls) else None)
    return out_

def crossings(grid, g):
    xs = []
    for i in range(1, len(grid)):
        if g[i - 1] is not None and g[i] is not None and np.sign(g[i - 1]) != np.sign(g[i]):
            u = g[i - 1] / (g[i - 1] - g[i]) # linear in log C between the bracketing budgets
            xs.append({'C': float(np.exp(np.log(grid[i - 1]) + u * np.log(grid[i] / grid[i - 1]))), 'to': 'latent' if g[i] < 0 else 'pixel'})
    return xs

def asymptote(th, D):
    E, A, a, B, b, G, g = np.exp(th)
    return float(E + G * D ** -g)

out['crossover'] = {}
lat_fams = [f for f in fits if f.startswith('latent')]
if 'pixel' in fits and lat_fams:
    print("\npixel vs latent (gap = best latent / pixel, tokenizer charged in full):")
    by_fam_runs = {f: sorted({p['run'] for p in points if p['family'] == f}) for f in fits}
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(args.bootstrap): # run-level resampling within each family, warm-started at the full fit
        bf = {}
        for f in fits:
            pick = rng.choice(by_fam_runs[f], size=len(by_fam_runs[f]), replace=True)
            pts = [p for r_ in pick for p in points if p['run'] == r_]
            if len(pts) >= 8:
                bf[f] = fit(pts, inits=[fits[f]])[0]
        if 'pixel' in bf and any(f.startswith('latent') for f in bf):
            boots.append(bf)
    for frac in sorted({r['data_frac'] for r in runs}):
        D = max(r['train_images'] for r in runs if r['data_frac'] == frac)
        Cs = [p['C'] for p in points if p['data_frac'] == frac]
        if not Cs:
            continue
        cmax = max(Cs)
        grid = np.geomspace(min(Cs) / 2, cmax * args.extrap, 200)
        g = gap_curve(fits, frac, D, grid)
        xs = crossings(grid, g)
        for x in xs:
            x['extrapolated'] = x['C'] > cmax
        inr = [(np.log10(C), v) for C, v in zip(grid, g) if v is not None and C <= cmax]
        trend = float(np.polyfit(*zip(*inr), 1)[0]) if len(inr) >= 3 else None
        # measured: each latent run's best FID so far vs pixel's measured envelope at the same budget (inside pixel's range only)
        pix = sorted((p['C'], p['fid']) for p in points if p['family'] == 'pixel' and p['data_frac'] == frac)
        mgap = []
        if pix:
            pc, pf = np.array(pix).T
            pf = np.minimum.accumulate(pf)
            for r_ in {p['run'] for p in points if p['family'].startswith('latent') and p['data_frac'] == frac}:
                rp = sorted((p['C'], p['fid']) for p in points if p['run'] == r_)
                best = np.minimum.accumulate([f for _, f in rp])
                for (c, _), f in zip(rp, best):
                    if pc[0] <= c <= pc[-1]:
                        mgap.append((np.log10(c), float(np.log(f / np.interp(np.log(c), np.log(pc), pf)))))
        mtrend = float(np.polyfit(*zip(*mgap), 1)[0]) if len(set(x for x, _ in mgap)) >= 3 else None
        asy = {f: asymptote(th, D) for f, th in fits.items()}
        lat_asy = min(asy[f] for f in lat_fams)
        # bootstrap: first crossover, none-in-range share, latent-asymptote-lower share, the gap band
        firsts, none_, lower, bands = [], 0, 0, []
        for bf in boots:
            gb = gap_curve(bf, frac, D, grid)
            bands.append(gb)
            xb = crossings(grid, gb)
            if xb:
                firsts.append(xb[0]['C'])
            else:
                none_ += 1
            la = [asymptote(bf[f], D) for f in bf if f.startswith('latent')]
            lower += int(min(la) < asymptote(bf['pixel'], D))
        band = []
        for i in range(len(grid)):
            v = [b_[i] for b_ in bands if b_[i] is not None]
            band.append([float(np.percentile(v, 10)), float(np.percentile(v, 50)), float(np.percentile(v, 90))] if len(v) >= 5 else None)
        nb = max(len(boots), 1)
        # break-even tokenizer share on a coarser grid (main fit, and the bootstrap's 10/50/90%; None counted as 0 = no share suffices)
        sgrid = np.geomspace(min(Cs) / 2, cmax * args.extrap, 50)
        shares = [break_even_share(fits, frac, D, C) for C in sgrid]
        sband = []
        bsh = [[break_even_share(bf, frac, D, C) for C in sgrid] for bf in boots]
        for i in range(len(sgrid)):
            v = [0.0 if b_[i] is None else b_[i] for b_ in bsh if b_[i] != 'undefined']
            sband.append([float(np.percentile(v, q)) for q in (10, 50, 90)] if len(v) >= 5 else None)
        res = {'D': D, 'measured_max_pflops': cmax, 'grid': grid.tolist(), 'log_gap': g, 'log_gap_band_10_50_90': band,
               'crossovers': xs, 'trend_log_gap_per_decade_fit': trend, 'measured_gap_points': mgap,
               'trend_log_gap_per_decade_measured': mtrend, 'asymptote': asy, 'latent_asymptote_lower': lat_asy < asy['pixel'],
               'amortization': {'grid': sgrid.tolist(), 'break_even_share': [None if v == 'undefined' else (-1.0 if v is None else v) for v in shares],
                                'band_10_50_90': sband, 'note': 'share of tokenizer training compute chargeable while matching pixel; 1 = wins fully charged; '
                                                                '-1 = loses even with a free tokenizer; models per tokenizer needed = 1 / share'},
               'bootstrap': {'n': len(boots), 'first_crossover_10_50_90': [float(np.percentile(firsts, q)) for q in (10, 50, 90)] if firsts else None,
                             'share_no_crossover': none_ / nb, 'share_latent_asymptote_lower': lower / nb}}
        out['crossover'][str(frac)] = res
        lead = lambda v: f"{'latent' if v < 0 else 'pixel'} ahead by {abs(np.exp(v) - 1) if v < 0 else np.exp(v) - 1:.0%}"
        at = [(C, v) for C, v in zip(grid, g) if v is not None]
        first_m = next(((C, v) for C, v in at if C >= min(Cs)), None); last_m = [(C, v) for C, v in at if C <= cmax][-1:] or [None]
        print(f"  data {frac:g}: measured {min(Cs):,.0f}-{cmax:,.0f} PF; " + (f"at {first_m[0]:,.0f} PF {lead(first_m[1])}, " if first_m else '')
              + (f"at {last_m[0][0]:,.0f} PF {lead(last_m[0][1])}" if last_m[0] else ''))
        print(f"    gap trend over the measured range: " + (f"{trend:+.3f}" if trend is not None else 'n/a') + " log-gap / decade (fits), "
              + (f"{mtrend:+.3f} (measured, {len(mgap)} points)" if mtrend is not None else 'n/a (measured: too few latent points inside pixel\'s range)')
              + "; negative = latent gaining")
        print("    crossovers: " + (', '.join(f"{x['C']:,.0f} PF -> {x['to']}" + (' (extrapolated)' if x['extrapolated'] else '') for x in xs)
                                    or f"none up to {grid[-1]:,.0f} PF ({args.extrap:g}x measured)"))
        print(f"    infinite-compute limit at this data size (N, T -> inf): pixel {asy['pixel']:.2f}, latent {lat_asy:.2f} -> "
              + ('latent' if lat_asy < asy['pixel'] else 'pixel') + " ahead in the limit"
              + ('' if xs or (lat_asy < asy['pixel']) != all(v is None or v > 0 for v in g) else '')
              + ('; pixel ahead at every budget searched and in the limit: no crossover under the fitted laws'
                 if not xs and lat_asy >= asy['pixel'] and all(v is None or v > 0 for v in g) else ''))
        def _sh(v):
            return 'n/a' if v == 'undefined' else ('never (free tokenizer still behind)' if v is None else ('fully charged' if v >= 1 else f'{v:.2f} (tokenizer shared by >= {1 / v:.1f} models)' if v > 0 else 'never'))
        inr_i = [i for i, C in enumerate(sgrid) if min(Cs) <= C <= cmax]
        picks = sorted(set(inr_i[::max(1, len(inr_i) // 4)] + inr_i[-1:] + [len(sgrid) - 1]))
        print("    break-even tokenizer share: " + '; '.join(f"{sgrid[i]:,.0f} PF{'' if sgrid[i] <= cmax else ' (extrap.)'}: {_sh(shares[i])}" for i in picks))
        b_ = res['bootstrap']
        print(f"    bootstrap ({b_['n']} refits): no crossover in range {b_['share_no_crossover']:.0%}, latent asymptote lower {b_['share_latent_asymptote_lower']:.0%}"
              + (f", first crossover 10/50/90% {', '.join(f'{c:,.0f}' for c in b_['first_crossover_10_50_90'])} PF" if b_['first_crossover_10_50_90'] else ''))

# ---- backtests --------------------------------------------------------------------------------------------------------------
def backtest(name, held):
    train = [p for p in points if not held(p)]
    test = [p for p in points if held(p)]
    if not test:
        return
    errs, per_run, agree = [], {}, []
    fam_fits = {}
    for fam in families:
        pts = [p for p in train if p['family'] == fam]
        if len(pts) >= 8:
            fam_fits[fam] = fit(pts)[0]
    for p in test:
        if p['family'] not in fam_fits:
            continue
        e = float(np.log(predict(fam_fits[p['family']], p['N'], p['T'], p['D'])) - np.log(p['fid']))
        errs.append(abs(e))
        per_run.setdefault(p['run'], []).append(abs(e))
    # decision agreement: at each withheld point's budget, the predicted winning family vs the best measured family there
    for p in test:
        a_ = allocation(fam_fits, p['data_frac'], p['D'], p['C'])
        near = [q for q in points if q['data_frac'] == p['data_frac'] and abs(np.log(q['C'] / p['C'])) < 0.15]
        if a_ and near:
            agree.append(a_[0] == min(near, key=lambda q: q['fid'])['family'])
    r = {'n': len(errs), 'mean_abs_log_err': float(np.mean(errs)) if errs else None,
         'mean_abs_log_err_per_run': float(np.mean([np.mean(v) for v in per_run.values()])) if per_run else None,
         'decision_agreement': float(np.mean(agree)) if agree else None}
    out['backtests'][name] = r
    print(f"  {name:<22} {r['n']:>4} points: |log err| {r['mean_abs_log_err'] or float('nan'):.3f} (per run {r['mean_abs_log_err_per_run'] or float('nan'):.3f}), "
          f"winner agreement {r['decision_agreement'] if r['decision_agreement'] is not None else float('nan'):.2f}")

print("\nbacktests (refit without, predict):")
wmax = max(r['width'] for r in runs if r['width'] != args.predict_width) if runs else 0
backtest(f'withhold width {wmax}', lambda p: p['width'] == wmax)
backtest('withhold late anchors', lambda p: p.get('late', False))
for frac in sorted({p['data_frac'] for p in points}):
    backtest(f'withhold data {frac:g}', lambda p, f=frac: p['data_frac'] == f)

# ---- ledger --------------------------------------------------------------------------------------------------------------
ledger = []
for r in runs:
    last = max(r['points'], key=lambda p: p['it']) if r['points'] else None
    gen_pf = last['gen_pflops'] if last else None
    import predict_fid
    vl = [v for _, v in predict_fid.history(r['run'], 'eval/val_loss')] # held-out loss: rising from its minimum = memorization
    vmin, vfin = (min(vl), vl[-1]) if vl else (None, None)
    rise = (vfin / vmin - 1) if vl else None
    if rise is not None and rise > 0.02:
        print(f"warning: {r['id']} (data {r['data_frac']:g}): held-out loss {vfin:.4f} is {rise:.1%} above its minimum {vmin:.4f} (memorization?)")
    ledger.append({'id': r['id'], 'family': r['family'], 'width': r['width'], 'data_frac': r['data_frac'], 'params': r['params'],
                   'val_loss_min': vmin, 'val_loss_final': vfin, 'val_loss_rise': rise,
                   'updates': last['it'] if last else None, 'generator_pflops': gen_pf, 'tokenizer_pflops': r.get('tokenizer_pflops', 0),
                   'encode_pflops': r.get('encode_pflops', 0), 'total_training_pflops': (r['offset_pflops'] + gen_pf) if gen_pf else None,
                   'train_hours': r['hours'], 'final_fid': r['final_fid']})
with open(os.path.join(args.study, 'ledger.csv'), 'w') as f:
    keys = list(ledger[0])
    f.write(','.join(keys) + '\n')
    for row in ledger:
        f.write(','.join('' if row[k] is None else str(row[k]) for k in keys) + '\n')
out['ledger'] = ledger
out['experiment_train_hours'] = sum(r['hours'] for r in runs)

# ---- forecasts for a held-out width ----------------------------------------------------------------------------------------
if args.predict_width:
    w = args.predict_width
    fc = {'width': w, 'families': {}}
    D = max(r['train_images'] for r in runs)
    for fam, th in fits.items():
        ref = cfgs[fam][max(cfgs[fam])] # the largest tested configuration: params and FLOPs scaled to the new width
        wref = max(cfgs[fam])
        N = ref[0] * (w / wref) ** 2
        fwd = ref[1] * (w / wref) ** 2
        Ts = np.geomspace(1e6, 1e9, 40)
        fc['families'][fam] = {'params_est': N, 'fwd_gflops_est': fwd, 'offset_pflops': offsets.get((fam, 1.0), 0.0),
                               'curve': [{'presentations': float(T), 'total_pflops': offsets.get((fam, 1.0), 0.0) + T * 3 * fwd / 1e6,
                                          'fid': float(predict(th, N, T, D))} for T in Ts]}
    body = json.dumps(fc, indent=1, sort_keys=True)
    path = os.path.join(args.study, f'predictions_w{w}.json')
    with open(path, 'w') as f:
        f.write(body)
    with open(path + '.sha256', 'w') as f:
        f.write(hashlib.sha256(body.encode()).hexdigest() + '\n')
    print(f"\nforecasts for width {w} written to {path} (sha256 alongside)")

with open(os.path.join(args.study, 'frontier.json'), 'w') as f:
    json.dump(out, f, indent=1)

# ---- plots ---------------------------------------------------------------------------------------------------------------
try:
    import plot_style as ps
    plt = ps.setup()
    fracs = list(out['frontier'])
    fig, axes = plt.subplots(1, len(fracs), figsize=(5.6 * len(fracs), 4.4), facecolor=ps.SURFACE, squeeze=False)
    fam_color = {f: ps.CATEGORICAL[i % len(ps.CATEGORICAL)] for i, f in enumerate(families)}
    fam_marker = {f: ps.MARKERS[i % len(ps.MARKERS)] for i, f in enumerate(families)}
    for a, frac in zip(axes[0], fracs):
        fr = out['frontier'][frac]
        for fam in families:
            pts = [p for p in points if p['family'] == fam and str(p['data_frac']) == frac]
            if pts:
                a.plot([p['C'] for p in pts], [p['fid'] for p in pts], ls='none', marker=fam_marker[fam], ms=6, color=fam_color[fam],
                       mec=ps.SURFACE, mew=1.5, alpha=0.8, label=f'{fam} (measured)')
            cur = [(r_['C'], r_['per_family'][fam]['fid']) for r_ in fr['allocation'] if fam in r_['per_family']]
            if cur:
                a.plot(*zip(*cur), color=fam_color[fam], lw=2)
        for s in fr['switches']:
            a.axvline(s['C'], color=ps.INK_2, lw=1, ls=':')
        a.set_xscale('log'); a.set_yscale('log')
        ps.style_axis(a, 'total training compute (PFLOPs: tokenizer + encoding + generator)', 'guided FID',
                      f"data {float(frac):g}: fitted envelopes (lines), switches (dotted)")
        a.legend(fontsize=7, frameon=False, labelcolor=ps.INK_2)
    fig.tight_layout()
    fig.savefig(os.path.join(args.study, 'frontier.png'), dpi=130, facecolor=ps.SURFACE)
    if out['crossover']:
        fracs = list(out['crossover'])
        fig, axes = plt.subplots(2, len(fracs), figsize=(5.6 * len(fracs), 7.6), facecolor=ps.SURFACE, squeeze=False)
        for a, frac in zip(axes[1], fracs): # break-even tokenizer share
            am = out['crossover'][frac]['amortization']
            G_ = np.array(am['grid'])
            okb = [i for i, b_ in enumerate(am['band_10_50_90']) if b_]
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
                          f"data {float(frac):g}: latent matches pixel if at most this share is charged (0 = never)")
            a.legend(fontsize=7, frameon=False, labelcolor=ps.INK_2)
        for a, frac in zip(axes[0], fracs):
            r_ = out['crossover'][frac]
            G_ = np.array(r_['grid'])
            ok = [i for i, b_ in enumerate(r_['log_gap_band_10_50_90']) if b_]
            if ok:
                bb = np.exp(np.array([r_['log_gap_band_10_50_90'][i] for i in ok]))
                a.fill_between(G_[ok], bb[:, 0], bb[:, 2], color=ps.CATEGORICAL[0], alpha=0.18, lw=0, label='bootstrap 10-90%')
            okg = [i for i, v in enumerate(r_['log_gap']) if v is not None]
            a.plot(G_[okg], np.exp([r_['log_gap'][i] for i in okg]), color=ps.CATEGORICAL[0], lw=2, label='fitted laws')
            if r_['measured_gap_points']:
                mx, my = zip(*r_['measured_gap_points'])
                a.plot(10 ** np.array(mx), np.exp(my), ls='none', marker='o', ms=4, color=ps.CATEGORICAL[1], alpha=0.7, label='measured latent runs')
            a.axhline(1.0, color=ps.INK_2, lw=1)
            a.axvspan(G_[0], r_['measured_max_pflops'], color=ps.INK_2, alpha=0.06, lw=0)
            a.set_xscale('log'); a.set_yscale('log')
            vals = np.exp([v for v in r_['log_gap'] if v is not None] + [y for _, y in r_['measured_gap_points']])
            if len(vals): # budgets that barely cover the tokenizer send the ratio to infinity: keep the region around 1 readable
                a.set_ylim(max(vals.min() * 0.9, 1 / 3), min(vals.max() * 1.1, 3.0))
            ps.style_axis(a, 'total training compute (PFLOPs, tokenizer charged in full)', 'latent FID / pixel FID',
                          f"data {float(frac):g}: above 1 = pixel ahead (shaded: measured range)")
            a.legend(fontsize=7, frameon=False, labelcolor=ps.INK_2)
        fig.tight_layout()
        fig.savefig(os.path.join(args.study, 'crossover.png'), dpi=130, facecolor=ps.SURFACE)
    print(f"wrote {args.study}/frontier.json, frontier.png, crossover.png, ledger.csv")
except Exception as e: # plotting never blocks the numbers
    print(f"(plot skipped: {type(e).__name__}: {e}); wrote {args.study}/frontier.json, ledger.csv")
