"""Do learned position weights help on average and hurt in the worst swap? Motor imagery (2a) and two-talker attention (Ear-SAAD). See protocol.zh-CN.md.
Stages: inner K N (training scores of the two-talker data for every N-th subset; needs DATA, the recordings from export.py), learn, analyse.
TMPS: scratch folder; OUT: results; WORKERS: processes; ONLY='motor imagery': that dataset alone, for description and without verdicts. FAKE=1: made-up data, motor imagery scores in MI, nothing on file to reproduce."""
import os, sys, csv, json, hashlib, itertools, numpy as np
from math import comb
from pathlib import Path
from types import SimpleNamespace
from scipy.optimize import linprog
from scipy.special import logsumexp, ndtr, owens_t
from scipy.stats import t as student
D = Path(__file__).resolve().parent; E = Path(os.environ.get('EXPERIMENTS', D.parent)); OUT = Path(os.environ.get('OUT', D)); TMPS = Path(os.environ.get('TMPS', D)); FAKE = bool(os.environ.get('FAKE')); WORKERS = int(os.environ.get('WORKERS', 8))
MI = Path(os.environ.get('MI', E / '2026-12-22-bci2a-decision-stability' / 'scores.npz')); EAR = E / '2026-12-22-earsaad-formula-test' / 'scores.npz'; SPLIT = E / '2026-12-12-earsaad-nested-extensions' / 'tables' / 'splits.csv'
INPUTS = {MI: '0974b2d4e9866985ae4fb8a9ba086fb962f589997fc3706239ccea9de2e21fbb', EAR: 'eb9bc48d34fe4b9ab57b5273abff94e0658fb99cdb060514baf7898ad0be00e8', SPLIT: '35b31dd73e1395b723a0800989389f99fec9504fe704c3c7ba8d9a8962bb047a'}; RECORDINGS = 'bda9aac770ece7f2300ac6ad0138d6bc63683761959dd551e643635638ad54b5'
assert not FAKE or 'MI' in os.environ and MI.resolve() != (E / '2026-12-22-bci2a-decision-stability' / 'scores.npz').resolve(), 'a rehearsal must not touch the real scores'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def locked(): assert FAKE or all(sha(p) == h for p, h in INPUTS.items()), 'an input differs from the locked one'
VERSIONS = {'motor imagery': ('all', 'clean'), 'two-talker': ('own', 'shared')}; SIZE = {'motor imagery': (10, 8), 'two-talker': (9, 7)}   # first version is the primary one; positions, positions per layout
VERSIONS = {q: v for q, v in VERSIONS.items() if os.environ.get('ONLY', q) == q}
k, d, LAM, KAPPA, LIMITS, RMS = 4, 2, .001, 1.33, (.35, .20, .50), .21; HALVES, TURNS, FLIPS, SEED = 1000, 3, 200000, 2026122301                                        # positions per subset, positions replaced; penalty, temperature in units of the score spread, limits on the departure of a weight from equal (first is primary), size of the arbitrary weights

# ---------- layouts, subsets, swaps ----------
def geometry(N, m):
    S = list(itertools.combinations(range(N), k)); P = list(itertools.combinations(range(N), m)); IN = np.array([[S.index(s) for s in itertools.combinations(l, k)] for l in P]); i, j = np.array([(a, b) for a, b in itertools.combinations(range(len(P)), 2) if len(set(P[a]) & set(P[b])) == m - d]).T
    pos = np.array([[p in S[s] for p in range(N)] for r in IN for s in r], float); C = pos - np.repeat(pos.reshape(len(P), -1, N).mean(1), IN.shape[1], 0); U, s, V = np.linalg.svd(C, full_matrices=False); T = V[:N - 1].T / s[:N - 1] * np.sqrt(len(C)); has = np.array([[p in l for p in range(N)] for l in P])
    return SimpleNamespace(N=N, m=m, S=S, P=P, IN=IN, i=i, j=j, n=IN.shape[1], T=T, X=(C @ T).reshape(len(P), -1, N - 1), C=C.reshape(len(P), -1, N), pos=pos.reshape(len(P), -1, N), gone=has[i] & ~has[j], new=has[j] & ~has[i])
GEO = {q: geometry(*v) for q, v in SIZE.items()}
def excess(b, g): h = np.einsum('ls,lsp->lp', (1 + g.C @ b) / g.n, g.pos) / k; return ((h[g.i] * g.gone).sum(1) + (h[g.j] * g.new).sum(1)) / 2 - d / g.m          # share of the weight on the replaced positions minus its value under equal weights, mean of the two ends of the swap

# ---------- learning: one coefficient per position, as in Supplementary Section S7.2 of the paper ----------
def learn(F, w, y, g, rho):              # F [windows, subsets, K] training scores, w weights of the windows, y target; returns the coefficients b: the weight of subset S in layout M is (1 + sum of b over S - k/m sum of b over M) / n
    n, _, K = F.shape; L, q = len(g.P), g.N - 1; w = w / w.sum(); Y = F[:, g.IN].transpose(1, 0, 3, 2); Y = Y - Y.mean(2, keepdims=True)                              # layouts, windows, candidates, subsets
    B = np.concatenate([Y.mean(-1)[..., None], (Y.reshape(L, n * K, -1) @ g.X / g.n).reshape(L, n, K, q)], -1); s = np.sqrt(w @ (B[..., 0] ** 2).sum(-1).mean(0) / (K - 1)); B = B / s                  # equal weights, then one column per coefficient, in units of the spread s of the equally weighted scores
    e = ((B[g.i] - B[g.j]) * np.sqrt(w)[:, None, None]).reshape(-1, q + 1); G = e.T @ e / len(g.i); h, A = G[1:, 0], G[1:, 1:]                                        # mean squared change over swaps: [1, x] G [1, x]
    Z = (B - B[:, np.arange(n), y][:, :, None]) / KAPPA; z0, Z = Z[..., 0], Z[..., 1:].reshape(-1, q); X = g.X.reshape(-1, q); v = np.repeat(w[None], L, 0) / L
    def f(x):                            # cross-entropy and penalty: value, gradient, second derivatives
        z = z0 + (Z @ x).reshape(z0.shape); l = logsumexp(z, -1); r = (v[..., None] * np.exp(z - l[..., None])).ravel(); R = Z * r[:, None]; U = R.reshape(L * n, K, q).sum(1); return (v * l).sum() + LAM / 2 * x @ x, R.sum(0) + LAM * x, R.T @ Z - (U / v.reshape(-1, 1)).T @ U + LAM * np.eye(q)
    c = 1 / np.linalg.norm(h); dr = lambda x: (2 * h + A @ x) @ x; dg = lambda x: 2 * (h + A @ x); room = lambda x: np.r_[rho - X @ x, rho + X @ x, -c * dr(x)]              # limits: these must not be negative
    x = np.zeros(q); o = np.maximum(room(x), rho / 10); l = .01 / o; far = lambda a, b: min(1, .995 / max((-b / a).max(), 1e-300))
    for _ in range(200):                 # primal-dual interior-point steps with slacks o and multipliers l; everything is convex
        J = np.r_[-X, X, -c * dg(x)[None]]; _, g0, H = f(x); e = room(x) - o
        if o @ l < 1e-10 and abs(g0 - J.T @ l).max() < 1e-10 and abs(e).max() < 1e-12: break
        u = o @ l / len(o) / 10; p = np.linalg.solve(H + 2 * c * l[-1] * A + J.T @ (J * (l / o)[:, None]), J.T @ (u / o - l / o * e) - g0); ds = e + J @ p; dl = (u - l * ds) / o - l; t = min(far(o, ds), far(l, dl)); x, o, l = x + t * p, o + t * ds, l + t * dl
    x = x * min(1, rho / max(abs(X @ x).max(), 1e-12)); x = x if dr(x) <= 0 else x * max(0, -2 * (h @ x) / (x @ A @ x))
    f0, (f1, g0, _) = f(np.zeros(q))[0], f(x); lp = linprog(g0 * 1e4, A_ub=np.r_[X, -X, c * dg(x)[None]], b_ub=np.r_[np.full(2 * len(X), rho), c * (dg(x) @ x - dr(x))], bounds=(None, None), method='highs'); gap = g0 @ x - lp.fun / 1e4; assert gap < 1e-7, gap       # no allowed weights lower the objective by more than the gap
    return g.T @ x, dict(gap=gap, spread=s, loss=f0, gain=f0 - f1, change=dr(x) / G[0, 0], size=np.sqrt(x @ x), largest=abs(X @ x).max())

# ---------- two-talker training scores: Ledoit-Wolf decoders as in the paper ----------
NL, NT, NW = 9, 12000, 1200
def folds():                             # outer: archived double hold-out; inner: one training listener and one of that listener's training trials, without that trial's speech in the remaining training trials
    F, sp = {}, {}
    for r in csv.DictReader(open(SPLIT, encoding='utf-8-sig')): q = int(r['test_participant']) - 1, int(r['test_trial']) - 1; F.setdefault(q, {})[int(r['train_participant']) - 1] = tuple(int(t) - 1 for t in r['train_trials'].split()); sp[q] = set(r['test_speech'].split())
    F = dict(sorted(F.items())); assert len(F) == 90 and all(len(f) == 14 and q[0] not in f and all(len(set(t)) == 4 and all(not sp[s, u] & sp[q] for u in t) for s, t in f.items()) for q, f in F.items())
    I = {q: [((a, u), {s: tuple(t for t in tr if not sp[s, t] & sp[a, u]) for s, tr in sorted(f.items()) if s != a}) for a in sorted(f) for u in f[a]] for q, f in F.items()}; return F, {q: [(h, {s: t for s, t in r.items() if t}) for h, r in v] for q, v in I.items()}
def scores(z, pipe, l, F, I):            # one subset: target minus rival correlation, outer [90, 10], inner [90, 56, 10]
    ch = [*l, *[9 + a for a in l]]; stat, own = {}, {}
    for s in range(15):
        for t in range(6):
            x = z['raw' if pipe == 'own' else 'shared'][s, t][:, ch]; a = z['att'][s, t]
            if pipe == 'own': x = x - x.mean(1, keepdims=True); x = x / np.sqrt((x ** 2).sum())
            Z = np.zeros((*x.shape, NL)); [Z.__setitem__((slice(0, NT - q), slice(None), q), x[q:]) for q in range(NL)]; Z = Z.reshape(NT, -1); e = (Z ** 2).sum(1); R = Z.reshape(10, NW, -1); R = R - R.mean(1, keepdims=True); y = z['env'][s, t][:, [a, 1 - a]].reshape(10, NW, 2); y = y - y.mean(1, keepdims=True); y = y / np.linalg.norm(y, axis=1, keepdims=True)
            stat[s, t] = Z.sum(0), Z.T @ Z, e @ e, e @ Z, Z.T @ z['env'][s, t][:, a], R.transpose(0, 2, 1) @ R, np.einsum('wsp,ws->wp', R, y[..., 0] - y[..., 1])
    def listener(s, tr):                 # Ledoit-Wolf covariance and cross-product of one listener's training trials
        if (s, tr) not in own:
            u, G, m4, v3, c = (sum(a) for a in zip(*[stat[s, t][:5] for t in tr])); n = NT * len(tr); p = len(u); mu = u / n; g = G - n * np.outer(mu, mu); S = g / (n - 1); v = np.trace(S) / p; r = mu @ mu; b4 = m4 + 4 * mu @ G @ mu - 4 * mu @ v3 + 2 * r * np.trace(G) - 3 * n * r * r
            b = min(1., max(0., (b4 - 2 * (S * g).sum() + n * (S ** 2).sum()) / (p * n * n) / (((S ** 2).sum() - p * v * v) / p))); own[s, tr] = (1 - b) * S + b * v * np.eye(p), c
        return own[s, tr]
    def score(jobs):                     # jobs: (test trial, training trials of every listener)
        R, c = (np.array(a) for a in zip(*[[sum(a) for a in zip(*[listener(s, t) for s, t in tr.items()])] for _, tr in jobs])); W = np.linalg.solve(R, c[..., None])[..., 0]; o = []
        for (h, _), w in zip(jobs, W): Gw, b = stat[h][5:]; o.append(b @ w / np.sqrt(np.einsum('p,wpq,q->w', w, Gw, w)))
        return np.array(o)
    q = [score([(f, F[f]), *I[f]]) for f in F]; return np.array([a[0] for a in q]), np.array([a[1:] for a in q])
def filed(pipe): z = np.load(EAR)[pipe][:, :, :, :, 0].astype(float); four = [a for a, c in enumerate(c for m in range(4, 9) for c in itertools.combinations(range(9), m)) if len(c) == 4]; return (z[four, ..., 0] - z[four, ..., 1]).reshape(126, 90, 10)   # archived test scores of the 126 subsets, target minus rival
def inner():
    locked(); assert FAKE or sha(os.environ['DATA']) == RECORDINGS, 'other recordings'; a, n = int(sys.argv[2]), int(sys.argv[3]); z = dict(np.load(os.environ['DATA'])); F, I = folds(); S = GEO['two-talker'].S; big = 0.
    for pipe in VERSIONS['two-talker']:
        old = None if FAKE else filed(pipe)
        for u in range(a, 126, n):
            o, q = scores(z, pipe, S[u], F, I); assert np.isfinite(o).all() and np.isfinite(q).all()
            if not FAKE: big = max(big, abs(o - old[u]).max()); assert big < 2e-7, (pipe, u, big)                                                                          # stop unless the test scores on file are reproduced (stored in single precision)
            np.savez(TMPS / f'inner_{pipe}_{u:03d}.npz', outer=o, inner=q)
    print('part', a, 'of', n, 'done, largest difference from the test scores on file %.1e' % big, flush=True)

# ---------- fits ----------
two = lambda x: np.stack([x, 0 * x], -1)  # target minus rival as scores of two candidates, target first
def training(data, v):                   # training sets in the order of the units: people of 2a (own first day), then the other eight people's first days; outer folds of Ear-SAAD
    if data == 'two-talker': q = np.load(OUT / 'training.npz')[v].astype(float); return [([f], two(x), np.ones(560), np.zeros(560, int)) for f, x in enumerate(q)]
    z = np.load(MI); T = [(z[f'{v}_{p}_day1'][:, :210].astype(float), z[f'{v}_{p}_day1_y'].astype(int)) for p in range(1, 10)]; own = [([p], F, np.ones(len(F)), y) for p, (F, y) in enumerate(T)]
    def unit(F): Y = F[:, GEO[data].IN].mean(2); Y = Y - Y.mean(-1, keepdims=True); return F / np.sqrt((Y ** 2).sum(-1).mean() / 3)                                       # each person's scores in units of their own spread
    U = [unit(F) for F, _ in T]; return own + [(['others', p], np.concatenate([U[q] for q in range(9) if q != p]), np.concatenate([np.full(len(U[q]), 1 / len(U[q])) for q in range(9) if q != p]), np.concatenate([T[q][1] for q in range(9) if q != p])) for p in range(9)]
def fit(a): data, v, unit, F, w, y = a; return data, v, unit, [learn(F, w, y, GEO[data], r) for r in (LIMITS if len(unit) == 1 else LIMITS[:1])]
def learn_all():
    from concurrent.futures import ProcessPoolExecutor
    locked()
    if 'two-talker' in VERSIONS:
        part = lambda v, q: np.stack([np.load(TMPS / f'inner_{v}_{u:03d}.npz')[q] for u in range(126)], -1); big = 0. if FAKE else max(abs(part(v, 'outer') - filed(v).transpose(1, 2, 0)).max() for v in VERSIONS['two-talker']); assert big < 2e-7, big      # the scratch files must belong to the test scores on file
        np.savez_compressed(OUT / 'training.npz', **{v: part(v, 'inner').reshape(90, 560, 126).astype(np.float32) for v in VERSIONS['two-talker']}, **{f'{v}_test': part(v, 'outer').astype(np.float32) for v in VERSIONS['two-talker']})
    out, rows = {}, []
    with ProcessPoolExecutor(WORKERS) as ex:
        for data, vs in VERSIONS.items():
            for v in vs:
                for _, _, unit, R in ex.map(fit, [(data, v, *a) for a in training(data, v)], chunksize=3):
                    name = f'{v}_others' if len(unit) == 2 else v; out.setdefault(name, []).append([b for b, _ in R]); rows += [dict(dataset=data, version=v, learned_from='others' if len(unit) == 2 else 'training data of the decoder', unit=unit[-1] + 1, limit=r, **q) for r, (_, q) in zip(LIMITS, R)]
    np.savez(OUT / 'weights.npz', **{q: np.array(b) for q, b in out.items()}); save('fits.csv', rows); print('fits done', len(rows), 'largest certified gap %.1e' % max(r['gap'] for r in rows))

# ---------- measures ----------
def test(data, v):                       # test windows of every person: scores [windows, subsets, K], target, unit of the weights of each window
    if data == 'motor imagery': z = np.load(MI); return [(z[f'{v}_{p}_day2'][:, :210].astype(float), z[f'{v}_{p}_day2_y'].astype(int), np.full(len(z[f'{v}_{p}_day2_y']), p - 1)) for p in range(1, 10)]
    q = np.load(OUT / 'training.npz')[f'{v}_test'].astype(float).transpose(2, 0, 1) if FAKE else filed(v); return [(two(q[:, 6 * p:6 * p + 6].reshape(126, 60).T), np.zeros(60, int), np.repeat(6 * p + np.arange(6), 10)) for p in range(15)]
def choices(F, b, g): return np.einsum('ls,wlsc->wlc', (1 + g.C @ b) / g.n, F[:, g.IN], optimize=True).argmax(-1)
def fifth(x):                            # share with which each swap belongs to the fifth with the largest x; swaps within 1e-6 of the border value count as tied and share what is left (weights that reach a limit make many swaps equal up to the accuracy of the fit)
    n = len(x) / 5; c = np.sort(x)[::-1][int(np.ceil(n)) - 1]; up, tie = x > c + 1e-6, abs(x - c) <= 1e-6; return up + tie * (n - up.sum()) / tie.sum()
def worst(ch, H):                        # choose the worst swap in one half of the windows (ties averaged), measure it in the other, both directions, mean over the splits H [splits, windows]
    o = []
    for A in (H, ~H): f, r = A.astype(float) @ ch, (~A).astype(float) @ ch / (~A).sum(1, keepdims=True); k_ = f == f.max(1, keepdims=True); o.append((r * k_).sum(1) / k_.sum(1))
    return 100 * np.mean(o)
def worst_error(ok, a, b, H):            # the same for the share of the rule's own correct starts that is lost; only swaps with at least five correct starts can be chosen
    st = ok[:, a].astype(float); ls = st * ~ok[:, b]; o = []
    for A in (H, ~H): A = A.astype(float); n0, l0, n1, l1 = A @ st, A @ ls, (1 - A) @ st, (1 - A) @ ls; r = np.where(n0 >= 5, l0 / np.maximum(n0, 1), -1); k_ = (r == r.max(1, keepdims=True)) & (n0 >= 5); s = (n1 * k_).sum(1); o.append(np.where(s > 0, (l1 * k_).sum(1) / np.maximum(s, 1), np.nan))
    return 100 * np.nanmean(o)
def measures(c, y, g, up, low, H, alt):  # c choices [windows, layouts]; up, low [windows, swaps]: membership in the fifths with the most and the least weight on the replaced positions
    i, j = g.i, g.j; ok = c == y[:, None]; ch = c[:, i] != c[:, j]; st = ok[:, i] * 1. + ok[:, j]; ls = (ok[:, i] != ok[:, j]) * 1.; a, b = np.r_[i, j], np.r_[j, i]; f = ch * 1.
    return dict(accuracy=100 * ok.mean(), changed=100 * ch.mean(), changed_up=100 * (up * f).sum() / up.sum(), up_extra=100 * ((up * f).sum() / up.sum() - f.mean()), changed_low=100 * (low * f).sum() / low.sum(), changed_worst=worst(f, H), changed_worst_alternate=worst(f, alt), changed_worst_same=100 * f.mean(0).max(), error=100 * ls.sum() / st.sum(), error_up=100 * (up * ls).sum() / (up * st).sum(), error_low=100 * (low * ls).sum() / (low * st).sum(), error_worst=worst_error(ok, a, b, H))
def slope(c, e, x, g): f = (c[:, g.i] != c[:, g.j]) * 1. - (e[:, g.i] != e[:, g.j]); return (x * f).sum() / (x * x).sum()                                            # extra rate of changed choices per unit of extra weight on the replaced positions; x averages to zero over swaps
def person(a):
    data, v, p, (F, y, unit), W, name = a; g = GEO[data]; n = len(F); r = np.random.default_rng([SEED, p]); H = np.array([r.permutation(n) < n // 2 for _ in range(HALVES)]); alt = (np.arange(n) % 2 == 0)[None]; e = choices(F, np.zeros(g.N), g); c = np.zeros_like(e); x = np.zeros((n, len(g.i)))
    for u in np.unique(unit): w = unit == u; c[w] = choices(F[w], W[u], g); x[w] = excess(W[u], g)
    up, low = (np.array([fifth(s * q) for q in x]) for s in (1, -1)); L, Q = (measures(q, y, g, up, low, H, alt) for q in (c, e)); return dict(dataset=data, version=v, person=p + 1, rule=name, **{f'learned_{q}': L[q] for q in L}, **{f'equal_{q}': Q[q] for q in Q}, slope=slope(c, e, x, g), x_up=100 * (up * x).sum() / up.sum())
# ---------- the model of Theorem 2: slope expected from equal-weight scores only ----------
def moved(K, a, r):                      # chance that the choice changes, target ahead of every rival by the standardized lead a, correlation r
    t, w = np.polynomial.hermite_e.hermegauss(40); w = w / w.sum(); U, W = np.meshgrid(t, t, indexing='ij'); V = r * U + np.sqrt(1 - r * r) * W
    def both(h, q): h, q = (np.where(z == 0, 1e-200, z) for z in (h, q)); s = np.sqrt(1 - r * r); return (ndtr(h) + ndtr(q) - ((h > 0) != (q > 0))) / 2 - owens_t(h, (q - r * h) / (h * s)) - owens_t(q, (h - r * q) / (q * s))
    return 1 - w @ (both(U + a, V + a) ** (K - 1) + (K - 1) * both(U - a, V - a) * both(U, V) ** (K - 2)) @ w
def expected(F, y, g):                   # variance of the terms of every order from the overlap of the subsets, then the first-order effect of uneven position weights on the change rate
    n, _, K = F.shape; t = F[np.arange(n), :, y]; lead = (t - (F.sum(2) - t) / (K - 1)).mean(); M = np.full((n, 1, K), -lead / K); M[np.arange(n), 0, y] += lead; X = (F - F.mean(2, keepdims=True) - M).transpose(1, 0, 2).reshape(len(g.S), -1) / np.sqrt(n * (K - 1)); C = X @ X.T; H = np.array([[len(set(a) & set(b)) for b in g.S] for a in g.S]); q = [C[H == h].mean() for h in range(k + 1)]
    v = [sum((-1) ** (o - h) * comb(o, h) * q[h] for h in range(o + 1)) for o in range(k + 1)]; m = g.m; c = [comb(k, o) / comb(m, o) for o in range(k + 1)]; V = sum(v[o] * c[o] ** 2 * comb(m, o) for o in range(k + 1)); r = sum(v[o] * c[o] ** 2 * comb(m - d, o) for o in range(k + 1)) / V
    fall = sum(v[o] * c[o] * comb(m - o - 1, k - o) * comb(m - d - 1, o - 1) for o in range(1, k + 1)) * 2 * k / comb(m - 2, k - 1) / V; u = 1e-4; return fall * (moved(K, lead / np.sqrt(V), r - u) - moved(K, lead / np.sqrt(V), r + u)) / (2 * u)
def any_slope(a):                        # slope averaged over all directions of position weights (three random orthonormal sets of coefficients that sum to zero, both signs) at the size of the learned four-talker weights, and the slope the model expects
    data, v, p, (F, y, _) = a; g = GEO[data]; e = choices(F, np.zeros(g.N), g); o = []
    for q in range(TURNS):
        B = np.linalg.qr(np.c_[np.ones(g.N), np.random.default_rng([SEED, g.N, q]).normal(size=(g.N, g.N - 1))])[0][:, 1:].T
        for b in np.r_[B, -B]: z = g.C @ b; b = b * min(RMS / np.sqrt((z ** 2).mean()), LIMITS[0] / abs(z).max()); o.append(slope(choices(F, b, g), e, np.repeat(excess(b, g)[None], len(F), 0), g))
    return dict(dataset=data, version=v, person=p + 1, any_slope=np.mean(o), expected_slope=expected(F, y, g))

# ---------- statistics ----------
PRIMARY = ('accuracy', 'changed_up', 'changed_worst')
def combined(groups):                    # groups: arrays [people, contrasts], one per dataset; mean of the dataset means, half the width of its 95% interval, degrees of freedom, two-sided p (Welch)
    n = len(groups); a = np.array([M.var(0, ddof=1) / len(M) / n ** 2 for M in groups]); mean = np.mean([M.mean(0) for M in groups], 0); se = np.sqrt(a.sum(0)); df = a.sum(0) ** 2 / sum(v ** 2 / (len(M) - 1) for v, M in zip(a, groups)); return mean, student.ppf(.975, df) * se, df, 2 * student.sf(abs(mean / se), df)
def primary(groups):                     # Holm correction over the three contrasts; an item whose dataset means differ in sign is not extended; sign flips for comparison
    mean, h, df, p = combined(groups); o = np.argsort(p); holm = np.empty(len(p)); holm[o] = np.minimum(1, np.maximum.accumulate(p[o] * np.arange(len(p), 0, -1))); same = np.ptp([np.sign(M.mean(0)) for M in groups], 0) == 0
    r = np.random.default_rng(SEED); flip = sum((abs(sum(r.choice([-1., 1.], (FLIPS // 20, len(M))) @ M / len(M) for M in groups) / len(groups)) >= abs(mean) - 1e-12).sum(0) for _ in range(20)); own = np.array([[point(q)[:3] for q in M.T] for M in groups])                       # own: every dataset by itself, mean and 95% interval
    return dict(contrasts=PRIMARY, mean=mean.tolist(), lo=(mean - h).tolist(), hi=(mean + h).tolist(), df=df.tolist(), p=p.tolist(), p_holm=holm.tolist(), p_flip=((flip + 1) / (FLIPS + 1)).tolist(), verdict=['not separated' if q >= .05 else 'datasets disagree' if not s else 'above zero' if m > 0 else 'below zero' for q, m, s in zip(holm, mean, same)],
                datasets=own.tolist(), above_zero_in_each_dataset=(own[..., 1] > 0).all(0).tolist(), dataset_sd=[M.std(0, ddof=1).tolist() for M in groups], people_above_zero=[(M > 0).sum(0).tolist() for M in groups])
def point(x): x = np.array(x, float); x = x[~np.isnan(x)]; q = student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return [float(x.mean()), float(x.mean() - q), float(x.mean() + q), int((x > 0).sum()), len(x)]                                                # single comparison, for description
def save(name, rows):
    with open(OUT / name, 'w', newline='') as h: w = csv.DictWriter(h, rows[0].keys()); w.writeheader(); w.writerows(rows)
def analyse():
    from concurrent.futures import ProcessPoolExecutor
    locked(); W = np.load(OUT / 'weights.npz'); jobs, rnd = [], []
    for data, vs in VERSIONS.items():
        for v in vs:
            Q = test(data, v); rnd += [(data, v, p, q) for p, q in enumerate(Q)]
            for name, b in [('learned' if i == 0 else f'learned, limit {r:.2f}', W[v][:, i]) for i, r in enumerate(LIMITS)] + ([('learned from others', W[f'{v}_others'][:, 0])] if data == 'motor imagery' else []): jobs += [(data, v, p, q, b, name) for p, q in enumerate(Q)]
    with ProcessPoolExecutor(WORKERS) as ex: rows, slopes = list(ex.map(person, jobs)), list(ex.map(any_slope, rnd))
    save('people.csv', rows); save('slopes.csv', slopes); R = {'run': dict(made_up=FAKE, datasets=list(VERSIONS), inputs={} if FAKE else {str(p.relative_to(E)): h for p, h in INPUTS.items()}, weights=sha(OUT / 'weights.npz'))}; get = lambda data, v, name, q: np.array([r[f'learned_{q}'] - r[f'equal_{q}'] if q not in ('slope', 'x_up') else r[q] for r in rows if (r['dataset'], r['version'], r['rule']) == (data, v, name)])
    for i, name in enumerate(('primary', 'second') if len(VERSIONS) == 2 else ()):                                                                                               # verdicts only with both datasets
        two = lambda q: [np.array([get(data, vs[i], 'learned', z) for z in q]).T for data, vs in VERSIONS.items()]; R[name] = dict(versions=[vs[i] for vs in VERSIONS.values()], **primary(two(PRIMARY))); mean, h, _, _ = combined(two(('up_extra',))); R[name]['up_extra'] = [float(mean[0]), float(mean[0] - h[0]), float(mean[0] + h[0])]
    R['description'] = {f'{data}, {v}, {name}': {q: point(get(data, v, name, q)) for q in [z[8:] for z in rows[0] if z.startswith('learned_')] + ['slope', 'x_up']} for data, v, name in dict.fromkeys((r['dataset'], r['version'], r['rule']) for r in rows)}
    R['equal'] = {f'{data}, {v}': {z[6:]: float(np.nanmean([r[z] for r in rows if (r['dataset'], r['version'], r['rule']) == (data, v, 'learned')])) for z in rows[0] if z.startswith('equal_')} for data, vs in VERSIONS.items() for v in vs}
    pred = lambda data, v, q: point([a['expected_slope'] * b for a, b in zip(q, get(data, v, 'learned', 'x_up'))])                                                                 # T that the model expects for the learned weights
    R['slopes'] = {f'{data}, {v}': dict(expected=point([r['expected_slope'] for r in q]), any=point([r['any_slope'] for r in q]), difference=point([r['any_slope'] - r['expected_slope'] for r in q]), expected_up=pred(data, v, q), ratio=float(np.mean([r['any_slope'] for r in q]) / np.mean([r['expected_slope'] for r in q])), correlation=float(np.corrcoef([r['any_slope'] for r in q], [r['expected_slope'] for r in q])[0, 1])) for data, vs in VERSIONS.items() for v in vs for q in [[r for r in slopes if (r['dataset'], r['version']) == (data, v)]]}
    for q in R['slopes'].values(): q['within'] = bool(.75 <= q['ratio'] <= 1.25)
    json.dump(R, open(OUT / 'results.json', 'w'), indent=1); print('analysis done, made-up data' if FAKE else 'analysis done'); [print('slope,', q, 'expected %.3f, observed %.3f, ratio %.2f, within limits: %s' % (v['expected'][0], v['any'][0], v['ratio'], v['within'])) for q, v in R['slopes'].items()]
    if len(VERSIONS) < 2: return print('one dataset only: description, no verdicts')
    for q in ('primary', 'second'): print(q, *('%s %+.2f [%.2f, %.2f] p %.4f, %s;' % z for z in zip(PRIMARY, *(R[q][u] for u in ('mean', 'lo', 'hi', 'p_holm', 'verdict')))), 'changed_up beyond the average swap %+.2f [%.2f, %.2f]' % tuple(R[q]['up_extra']))
if __name__ == '__main__': dict(inner=inner, learn=learn_all, analyse=analyse)[sys.argv[1]]()
