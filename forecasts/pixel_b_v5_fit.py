import numpy as np
from scipy.optimize import least_squares
P = {192: 14.79, 256: 23.26, 384: 45.62}; NB = 155.72
fid = {192: [36.91, 27.26, 23.90], 256: [26.22, 18.48, 16.01], 384: [17.27, 14.05, 13.49]}
E_ = [35, 65, 100]
pts = [(P[w], e, fid[w][j]) for w in P for j, e in enumerate(E_)]
N, T, y = (np.array(x, float) for x in zip(*pts))
forms = {
 'additive  E+A N^-a+B T^-b':        (lambda t, N, T: t[0] + t[1]*N**-t[2] + t[3]*T**-t[4], 5),
 'mult      E+A N^-a T^-b':          (lambda t, N, T: t[0] + t[1]*N**-t[2]*T**-t[3], 4),
 'mixed     E+A N^-a+B N^-c T^-b':   (lambda t, N, T: t[0] + t[1]*N**-t[2] + t[3]*N**-t[5]*T**-t[4], 6),
 'eff-time  E+A N^-a+B (T N^c)^-b':  (lambda t, N, T: t[0] + t[1]*N**-t[2] + t[3]*(T*N**t[5])**-t[4], 6),
}
rng = np.random.default_rng(0)
def fit(f, k, N, T, y):
    best = None
    for _ in range(60):
        init = rng.uniform(-1, 3, k)
        try: r = least_squares(lambda th: np.log(np.maximum(f(np.exp(th), N, T), 1e-6)) - np.log(y), init, max_nfev=5000)
        except Exception: continue
        if best is None or r.cost < best.cost: best = r
    return np.exp(best.x), np.sqrt(np.mean(best.fun**2))
for name, (f, k) in forms.items():
    t, rms = fit(f, k, N, T, y)
    line = f"{name:34s} rms {rms:.3f}  B e35/65/100: " + ' '.join(f"{f(t, NB, e):6.2f}" for e in E_) + f"  E={t[0]:.2f}"
    m = N != P[384]; t2, _ = fit(f, k, N[m], T[m], y[m])
    line += "  | hold-out S: " + ' '.join(f"{f(t2, P[384], e):.2f}" for e in E_) + f" (actual {fid[384]})"
    print(line)
