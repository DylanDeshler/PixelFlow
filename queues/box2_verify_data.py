"""Check box 2's rebuilt /data/in1k_128 against box 1's copy (fingerprints taken 2026-12-25 on box 1):
sha256 of 256 evenly spaced images, labels.npy and meta.json for train and val. With --stats, also compare
the FID reference stats' summary numbers. Exits 1 on any mismatch."""
import hashlib, json, sys
import numpy as np

EXPECT = {
    '/data/in1k_128': (1281167, '53cb1c6e64eb2e9201e7d815567967bdf7b35e4d731133db8afa6ef1506e5122',
                       '3dc9918db9759c63bd4785879c82b4458dbd476de2c3001a7668aa846eb192a8', '294e975fdf2b9fe0'),
    '/data/in1k_128/val': (50000, '65910371089eb982cb698feb3f65af6b3182f2aa55ae36f1859a825e4f109233',
                           '300f91e51692b006e9e00438b5f857cb9e85d2e4c32b7a2c3b393dab4f488736', '5f3d8cf086592b47'),
}
STATS_SHA = '2965c8fb3ad3163552b3832ddebb3182aa2eb5948a973f53ee434ba2656fc07c'
STATS = [512.617369197309, 11.638092930517432, 183.84767862200403, 12.798207685905126]  # sum mu, |mu|, tr S, |S|_F
ok = True
for path, (n, img, lab, meta) in EXPECT.items():
    m = json.load(open(path + '/meta.json'))
    im = np.memmap(path + '/images.u8', dtype=np.uint8, mode='r', shape=(m['n'], 128, 128, 3))
    rows = np.linspace(0, m['n'] - 1, 256, dtype=int)
    got = (m['n'], hashlib.sha256(np.ascontiguousarray(im[rows]).tobytes()).hexdigest(),
           hashlib.sha256(open(path + '/labels.npy', 'rb').read()).hexdigest(),
           hashlib.sha256(open(path + '/meta.json', 'rb').read()).hexdigest()[:16])
    match = got == (n, img, lab, meta)
    ok &= match
    print(path, 'MATCH' if match else f'MISMATCH {got}')
if '--stats' in sys.argv:
    raw = open('/data/in1k_128/fid_stats.npz', 'rb').read()
    s = np.load('/data/in1k_128/fid_stats.npz')
    mu, sig = s['mu'].astype(np.float64), s['sigma'].astype(np.float64)
    got = [float(mu.sum()), float(np.linalg.norm(mu)), float(np.trace(sig)), float(np.linalg.norm(sig))]
    rel = max(abs(a - b) / abs(b) for a, b in zip(got, STATS))
    same = hashlib.sha256(raw).hexdigest() == STATS_SHA
    print('fid_stats', 'identical file' if same else f'max relative difference {rel:.2e}', got)
    ok &= same or rel < 1e-4
sys.exit(0 if ok else 1)
