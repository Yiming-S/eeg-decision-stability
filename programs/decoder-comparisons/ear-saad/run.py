"""Ear-SAAD: is subset averaging still more stable once the joint decoder is tuned? See protocol.zh-CN.md.
Stages: prep (second moments of the 20 Hz recordings), part K N (every N-th layout), check (reproduce scores already on file), analyse.
DATA: exported recordings; TMPS: scratch folder; OUT: results; FAKE=1: made-up recordings, nothing on file to reproduce."""
import os, sys, csv, json, math, itertools, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent; OLD = D.parent / '2026-12-22-earsaad-formula-test'; SPLIT = D.parent / '2026-12-12-earsaad-nested-extensions' / 'tables' / 'splits.csv'; OUT = Path(os.environ.get('OUT', D)); TMPS = Path(os.environ.get('TMPS', D)); FAKE = bool(os.environ.get('FAKE'))
NP, NL, NT, NW = 9, 9, 12000, 1200; SUB, L14, L16 = (list(itertools.combinations(range(NP), m)) for m in (4, 7, 8)); LAY = SUB + L14 + L16; J14, J16 = slice(126, 162), slice(162, 171)
LAM = 10.0 ** np.arange(-6, 2.01, .5); K = len(LAM); PIPE = ('own', 'shared'); SEED, DRAWS, BOOT = 2026122220, 1000000, 100000
weights = lambda P: (lambda W: W / W.sum(1, keepdims=True))(np.array([[set(s) <= set(l) for s in SUB] for l in P], float)); W14, W16 = weights(L14), weights(L16)
swaps = lambda P, d: np.nonzero(np.array([[len(set(a) - set(b)) == d for b in P] for a in P])); A14, B14 = swaps(L14, 2); A16, B16 = swaps(L16, 1)      # directed swaps: 14 channels with 4 contacts replaced; 16 channels with 2

# ---------- folds ----------
def folds():                             # outer: archived double hold-out; inner: one training listener and one of that listener's training trials, without that trial's speech in the remaining training trials
    F, sp = {}, {}
    for r in csv.DictReader(open(SPLIT, encoding='utf-8-sig')): k = int(r['test_participant']) - 1, int(r['test_trial']) - 1; F.setdefault(k, {})[int(r['train_participant']) - 1] = tuple(int(t) - 1 for t in r['train_trials'].split()); sp[k] = set(r['test_speech'].split())
    assert len(F) == 90 and all(len(f) == 14 and k[0] not in f and all(len(set(t)) == 4 and all(not sp[s, u] & sp[k] for u in t) for s, t in f.items()) for k, f in F.items()); I = {}
    for k, f in sorted(F.items()): I[k] = [((q, u), {s: tuple(t for t in tr if not sp[s, t] & sp[q, u]) for s, tr in sorted(f.items()) if s != q}) for q in sorted(f) for u in f[q]]
    I = {k: [(h, {s: t for s, t in g.items() if t}) for h, g in v] for k, v in I.items()}; return dict(sorted(F.items())), I

# ---------- decoding from second moments ----------
def prep():
    z = np.load(os.environ['DATA'])
    for pipe in PIPE:
        X = z['raw' if pipe == 'own' else 'shared']; env, att = z['env'], z['att']; o = dict(s=np.zeros((90, 162)), G=np.zeros((90, 162, 162)), c=np.zeros((90, 162)), k=np.zeros((90, 18, 18)), Gw=np.zeros((900, 162, 162)), b=np.zeros((900, 162)))
        for i in range(90):
            p, t = divmod(i, 6); x = X[p, t][:, :18]; Z = np.zeros((NT, 18, NL)); [Z.__setitem__((slice(0, NT - l), slice(None), l), x[l:]) for l in range(NL)]; Z = Z.reshape(NT, -1); a = att[p, t]; o['s'][i], o['G'][i], o['c'][i], o['k'][i] = Z.sum(0), Z.T @ Z, Z.T @ env[p, t, :, a], x.T @ x
            for w in range(10): q = slice(NW * w, NW * w + NW); R = Z[q] - Z[q].mean(0); y = env[p, t][q][:, [a, 1 - a]]; y = y - y.mean(0); y = y / np.linalg.norm(y, axis=0); o['Gw'][10 * i + w] = R.T @ R; o['b'][10 * i + w] = R.T @ (y[:, 0] - y[:, 1])
        for k, v in o.items(): np.save(TMPS / f'{pipe}_{k}.npy', v)
    print('moments saved')
def moments(l, pipe):                    # the layout's own moments: reference and scale within the layout (own), or columns of the shared preprocessing
    M = np.eye(18)[[*l, *[9 + i for i in l]]]; M = M - M.mean(0) if pipe == 'own' else M; P = np.kron(M, np.eye(NL)); m = {k: np.load(TMPS / f'{pipe}_{k}.npy', mmap_mode='r') for k in ('s', 'G', 'c', 'k', 'Gw', 'b')}
    v = np.einsum('ij,tjk,ik->t', M, m['k'], M) if pipe == 'own' else np.ones(90); return m['s'] @ P.T / np.sqrt(v)[:, None], P @ m['G'] @ P.T / v[:, None, None], m['c'] @ P.T / np.sqrt(v)[:, None], P @ m['Gw'] @ P.T, m['b'] @ P.T
def layout(l, pipe, F, I, inner=True):   # target minus rival correlation: outer [15, 6, 10, K], inner [90, 56, 10, K]
    s, G, c, Gw, b = moments(l, pipe); p = s.shape[1]; memo = {}; out = np.zeros((90, 10, K)); inn = np.zeros((90, 56, 10, K), np.float32)
    def listener(q, tr):
        if (q, tr) not in memo: i = [6 * q + t for t in tr]; n = NT * len(tr); m = s[i].sum(0) / n; S = (G[i].sum(0) - n * np.outer(m, m)) / (n - 1); memo[q, tr] = S, np.trace(S) / p, c[i].sum(0)
        return memo[q, tr]
    def score(train, test):
        S, v, x = (sum(a) / len(train) for a in zip(*[listener(q, tr) for q, tr in train.items()])); w, V = np.linalg.eigh(S); w = w.clip(min=0); W = V @ ((V.T @ x)[:, None] / (w[:, None] + LAM * v)); g = slice(10 * test, 10 * test + 10); return b[g] @ W / np.sqrt(((Gw[g] @ W) * W).sum(1))
    for f, (k, tr) in enumerate(F.items()):
        out[f] = score(tr, 6 * k[0] + k[1])
        if inner:
            for i, ((q, u), g) in enumerate(I[k]): inn[f, i] = score(g, 6 * q + u)
    return out, inn
def filed(l, pipe):                      # scores already on file from the formula test, target minus rival [90, 10, 8]: Ledoit-Wolf, then ridge 1e-4 to 1e2
    ALL = [c for m in range(4, 9) for c in itertools.combinations(range(NP), m)]; q = np.load(OLD / 'scores.npz', mmap_mode='r')[pipe][ALL.index(l)].astype(float); return (q[..., 0] - q[..., 1]).reshape(90, 10, 8)
SAME = [int(np.argmin(abs(LAM - 10.0 ** e))) for e in range(-4, 3)]
def agree(l, pipe, o): return abs(o[..., SAME] - filed(l, pipe)[..., 1:]).max()
def check():                             # before the lock: only the difference from scores already on file is shown
    F, I = folds(); n = [len(g) for v in I.values() for _, g in v]; t = [len(t) for v in I.values() for _, g in v for t in g.values()]; print('inner folds', len(n), '; training listeners per inner fold', min(n), 'to', max(n), '; trials per listener', {int(a): int(b) for a, b in zip(*np.unique(t, return_counts=True))})
    for pipe in PIPE: print(pipe, 'largest difference from the scores on file %.1e' % max(agree(LAY[i], pipe, layout(LAY[i], pipe, F, I, False)[0]) for i in (0, 77, 130, 170)))
def part():
    k, n = int(sys.argv[2]), int(sys.argv[3]); F, I = folds(); o, big = {}, 0
    for i in range(k, len(LAY), n):
        for pipe in PIPE:
            a, b = layout(LAY[i], pipe, F, I); assert np.isfinite(a).all() and np.isfinite(b).all(); np.save(TMPS / f'inner_{pipe}_{i:03d}.npy', b); o[f'{pipe}_{i}'] = a
            if not FAKE: big = max(big, agree(LAY[i], pipe, a)); assert big < 2e-7, (LAY[i], pipe, big)                                                       # stop unless the scores on file are reproduced (stored in single precision)
    np.savez(TMPS / f'outer_{k:02d}.npz', **o); print('part', k, 'done, largest difference from the scores on file %.1e' % big, flush=True)

# ---------- analysis ----------
last = lambda c: len(c) - 1 - int(np.argmax(c[::-1]))                                                                                                     # largest count, ties to the stronger ridge
def choose(a):                           # one outer fold: counts of correct inner decisions per ridge, for joint, joint at both ends of a swap, averaging; 14 channels, then 16
    pipe, f = a; Q = np.stack([np.load(TMPS / f'inner_{pipe}_{i:03d}.npy', mmap_mode='r')[f] for i in range(len(LAY))]).astype(float); o = []
    for J, W, A, B in ((J14, W14, A14, B14), (J16, W16, A16, B16)): j = Q[J] > 0; t = np.tensordot(W, Q[:126], 1) > 0; o += [j.sum((0, 1, 2)), (j[A] & j[B]).sum((0, 1, 2)), t.sum((0, 1, 2))]
    return np.array(o)
def swap(a, b, A, B): s = a[:, A] & b[:, A]; return 100 * (s & ~a[:, B]).sum() / s.sum(), 100 * (s & ~b[:, B]).sum() / s.sum()                               # post-swap error of both from common correct starts; a, b [windows, layouts]
def formula(x, A, B): n = np.sqrt((x ** 2).sum(0)); return 100 * np.mean(np.arccos(np.clip((x.T @ x / n / n[:, None])[A, B], -1, 1))) / math.pi              # locked pairwise formula, two candidates
def family(M):                           # M [people, contrasts]: simultaneous 95% intervals, multivariate t with n - 1 degrees of freedom; percentile bootstrap for comparison
    n = len(M); mu = M.mean(0); se = M.std(0, ddof=1) / math.sqrt(n); R = np.corrcoef(M.T) if M.shape[1] > 1 else np.ones((1, 1)); w, V = np.linalg.eigh(R); g = np.random.default_rng(SEED); Z = g.standard_normal((DRAWS, len(mu))) @ (V * np.sqrt(w.clip(0))).T; c = np.quantile(abs(Z).max(1) / np.sqrt(g.chisquare(n - 1, DRAWS) / (n - 1)), .95)
    d = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, BOOT) / n; lo, hi = np.quantile(d @ M, [.025, .975], axis=0); return dict(mean=mu.tolist(), sim_lo=(mu - c * se).tolist(), sim_hi=(mu + c * se).tolist(), boot_lo=lo.tolist(), boot_hi=hi.tolist(), critical=float(c), above_zero=(M > 0).sum(0).tolist())
def rule(f, j): s = [(f['sim_lo'][4 * v + j], f['sim_hi'][4 * v + j]) for v in (0, 1)]; return 'averaging more stable' if all(a > 0 for a, _ in s) else 'joint more stable' if all(b < 0 for _, b in s) else 'not separated'
def save(name, rows):
    with open(OUT / name, 'w', newline='') as h: w = csv.DictWriter(h, rows[0].keys()); w.writeheader(); w.writerows(rows)
PAIR = (('J', 'T'), ('Jt', 'T'), ('Jt', 'Tt'), ('Js', 'T'), ('Js', 'Tt'), ('J', 'Jt'))
def analyse():
    from concurrent.futures import ProcessPoolExecutor
    S, per, rid, R = {}, [], [], {}
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 12))) as ex: tab = np.array(list(ex.map(choose, [(v, f) for v in PIPE for f in range(90)], chunksize=6))).reshape(2, 90, 6, K)
    parts = [np.load(f) for f in sorted(TMPS.glob('outer_*.npz'))]
    for v, name in enumerate(PIPE):
        d = {k: q[k] for q in parts for k in q.files if k.startswith(name)}; O = np.stack([d[f'{name}_{i}'] for i in range(len(LAY))]); lw = O[..., 8] if FAKE else np.stack([filed(l, name)[..., 0] for l in LAY]); pick = np.array([[last(c) for c in t] for t in tab[v]]); at = lambda j: O[:, np.arange(90), :, pick[:, j]].transpose(1, 0, 2); S |= {f'{name}_pick': pick, f'{name}_counts': tab[v]}
        for size, J, W, A, B, o in ((14, J14, W14, A14, B14, 0), (16, J16, W16, A16, B16, 3)):
            X = dict(J=lw[J], T=np.tensordot(W, lw[:126], 1), Jt=at(o)[J], Js=at(o + 1)[J], Tt=np.tensordot(W, at(o + 2)[:126], 1)); X = {m: x.reshape(len(x), 15, 60).transpose(1, 2, 0) for m, x in X.items()}; S |= {f'{name}_{size}_{m}': x for m, x in X.items()}
            for p in range(15):
                c = {m: x[p] > 0 for m, x in X.items()}; row = dict(version=name, channels=size, listener=p + 1, **{f'accuracy_{m}': 100 * x.mean() for m, x in c.items()}, **{f'change_{m}': 100 * (x[:, A] != x[:, B]).mean() for m, x in c.items()}, **{f'formula_{m}': formula(x[p], A, B) for m, x in X.items()}, **{f'both_correct_{m}': 100 * (x[:, A] & x[:, B]).mean() for m, x in c.items()})
                for a, b in PAIR: row[f'error_{a}_vs_{b}'], row[f'error_{b}_vs_{a}'] = swap(c[a], c[b], A, B)
                per.append(row)
            if size == 14:
                for k in range(K):
                    for m, x in (('joint', O[J][..., k]), ('mean', np.tensordot(W, O[:126][..., k], 1))):
                        x = x.reshape(-1, 15, 60).transpose(1, 2, 0) > 0
                        for p in range(15): s = x[p][:, A]; rid.append(dict(version=name, listener=p + 1, method=m, ridge=LAM[k], accuracy=100 * x[p].mean(), change=100 * (s != x[p][:, B]).mean(), own_start_error=100 * (s & ~x[p][:, B]).sum() / s.sum()))
    get = lambda v, n: [r for r in per if r['version'] == v and r['channels'] == n]; e = lambda a, b: lambda r: r[f'error_{a}_vs_{b}'] - r[f'error_{b}_vs_{a}']; q = lambda k, a, b: lambda r: r[f'{k}_{a}'] - r[f'{k}_{b}']
    FAM = dict(tuned=[('error Jt-T', e('Jt', 'T')), ('error Jt-Tt', e('Jt', 'Tt')), ('accuracy T-Jt', q('accuracy', 'T', 'Jt')), ('accuracy Tt-Jt', q('accuracy', 'Tt', 'Jt'))], archived=[('error J-T', e('J', 'T')), ('accuracy T-J', q('accuracy', 'T', 'J'))],
        secondary=[('error Js-T', e('Js', 'T')), ('error Js-Tt', e('Js', 'Tt')), ('error J-Jt', e('J', 'Jt')), ('accuracy Jt-J', q('accuracy', 'Jt', 'J')), ('gap closed by tuning, (J-T)-(Jt-T)', lambda r: e('J', 'T')(r) - e('Jt', 'T')(r))], both=[('correct at both ends T-Jt', q('both_correct', 'T', 'Jt')), ('correct at both ends Tt-Jt', q('both_correct', 'Tt', 'Jt'))])
    for size in (14, 16):
        for n, G in FAM.items(): R[f'{n}_{size}'] = dict(contrasts=[f'{a}, {v}' for v in PIPE for a, _ in G], **family(np.array([[g(r) for r in get(v, size)] for v in PIPE for _, g in G]).T))
        for v in PIPE: m = get(v, size); R[f'means_{v}_{size}'] = {k: float(np.mean([r[k] for r in m])) for k in m[0] if k not in ('version', 'channels', 'listener')}
    R['decision_tuned'] = rule(R['tuned_14'], 0); R['decision_same_tuning'] = rule(R['tuned_14'], 1); R['ridge'] = {f'{v}, {n}': np.bincount(S[f'{v}_pick'][:, j], minlength=K).tolist() for v in PIPE for j, n in enumerate(('Jt', 'Js', 'Tt', 'Jt 16', 'Js 16', 'Tt 16'))}
    np.savez_compressed(OUT / 'scores.npz', **S); save('listeners.csv', per); save('ridge_path.csv', rid); json.dump(R, open(OUT / 'results.json', 'w'), indent=1); print('analysis done')
if __name__ == '__main__': dict(prep=prep, check=check, part=part, analyse=analyse)[sys.argv[1]]()
