"""First independent test of the change-rate formula: Ear-SAAD, two talkers, 15 listeners. See protocol.zh-CN.md.
Stages: part K N (every N-th layout), analyse. DATA: exported 20 Hz recordings; TMPS: scratch folder for the parts; OUT: results."""
import os, sys, csv, json, math, itertools, numpy as np
from pathlib import Path
from core import *
D = Path(__file__).resolve().parent; E = D.parent; OLD = E / '2026-12-12-earsaad-nested-extensions'; OUT = Path(os.environ.get('OUT', D)); TMPS = Path(os.environ.get('TMPS', D))
NP, NL, NT, NW = 9, 9, 12000, 1200; LAY = [c for m in range(4, 9) for c in itertools.combinations(range(NP), m)]; LAM = [10.0 ** k for k in range(-4, 3)]; DEC = ['LW'] + [f'{l:.0e}' for l in LAM]; PIPE = ('own', 'shared')
SEED, BOOT = 2026122219, 100000; OVERLAP = (1.17968954, -0.65945991); LIM, LIMD, FEW, REPS = 1.5, 1.5, (5, 10, 20), 200

# ---------- decoding ----------
def channels(l): return [*l, *[9 + i for i in l]]                                                        # pair i: left contact i+1 and right contact i+1; right contact 10 is unused
def signals(x, ch, pipe):                                                                                # x [trials, samples, 19]; own: reference and scale within the layout; shared: cleaned, referenced and scaled on all 19 contacts beforehand
    x = x[..., ch]
    if pipe == 'own': x = x - x.mean(-1, keepdims=True); x = x / np.sqrt((x ** 2).sum((-2, -1), keepdims=True))
    return x
def lagged(x): Z = np.zeros((*x.shape, NL)); [Z.__setitem__((slice(0, NT - k), slice(None), k), x[k:]) for k in range(NL)]; return Z.reshape(NT, -1)
def folds():                                                                                             # archived split: test listener and trial, then four training trials per other listener without the test speech
    f = {}
    for r in csv.DictReader(open(OLD / 'tables' / 'splits.csv', encoding='utf-8-sig')): f.setdefault((int(r['test_participant']) - 1, int(r['test_trial']) - 1), {})[int(r['train_participant']) - 1] = tuple(int(t) - 1 for t in r['train_trials'].split())
    assert len(f) == 90 and all(len(v) == 14 and k[0] not in v and all(len(set(t)) == 4 for t in v.values()) for k, v in f.items()); return dict(sorted(f.items()))
def moments(q):                                                                                          # one listener's training trials: sample covariance, its Ledoit-Wolf version, mean variance, cross-product
    s, G, m4, v3, c = (sum(a) for a in zip(*q)); n = NT * len(q); p = len(s); mu = s / n; g = G - n * np.outer(mu, mu); S = g / (n - 1); v = np.trace(S) / p; u = mu @ mu; b4 = m4 + 4 * mu @ G @ mu - 4 * mu @ v3 + 2 * u * np.trace(G) - 3 * n * u * u
    de = ((S ** 2).sum() - p * v * v) / p; b = min(1., max(0., (b4 - 2 * (S * g).sum() + n * (S ** 2).sum()) / (p * n * n) / de)); return S, (1 - b) * S + b * v * np.eye(p), v, c
def layout(l, pipe, z, F):                                                                               # correlations [15, 6, 10 windows, decoders, (attended, other)]
    ch = channels(l); out = np.zeros((15, 6, 10, len(DEC), 2)); st, Z = {}, {}; need = {(s, t) for f in F.values() for s, t in f.items()}
    for s in range(15):
        x = signals(z['raw' if pipe == 'own' else 'shared'][s], ch, pipe)
        for t in range(6): A = lagged(x[t]); e = (A ** 2).sum(1); Z[s, t] = A; st[s, t] = (A.sum(0), A.T @ A, e @ e, e @ A, A.T @ z['env'][s, t, :, z['att'][s, t]])
    mo = {k: moments([st[k[0], t] for t in k[1]]) for k in need}
    for (p, t), f in F.items():
        S, R, v, c = (sum(a) / 14 for a in zip(*[mo[s, i] for s, i in f.items()])); w, V = np.linalg.eigh(S); W = np.column_stack([np.linalg.solve(R, c)] + [V @ ((V.T @ c) / (w + lam * v)) for lam in LAM])
        r = (Z[p, t] @ W).reshape(10, NW, -1); r = r - r.mean(1, keepdims=True); a = z['att'][p, t]; y = z['env'][p, t][:, [a, 1 - a]].reshape(10, NW, 2); y = y - y.mean(1, keepdims=True)
        out[p, t] = np.einsum('wsd,wsc->wdc', r, y) / (np.linalg.norm(r, axis=1)[..., None] * np.linalg.norm(y, axis=1)[:, None])
    return out
def archived(name): R = [r for r in csv.DictReader(open(OLD / 'scores' / f'{name}.csv', encoding='utf-8-sig'))]; R.sort(key=lambda r: (int(r['participant']), int(r['held_trial']), int(r['start_sample']))); return np.array([[float(r['corr_attended']), float(r['corr_unattended'])] for r in R]).reshape(15, 6, 10, 2)
def part():
    k, n = int(sys.argv[2]), int(sys.argv[3]); z = dict(np.load(os.environ['DATA'])); F = folds(); ls = list(range(k, len(LAY), n)); o = {}
    for pipe in PIPE:
        o[pipe] = np.stack([layout(LAY[i], pipe, z, F) for i in ls])
        for name, l in (('fixed19_S01', (0, 1, 2, 3)), ('fixed19_C16', tuple(range(8)))):               # stop unless the archived correlations of the two shared layouts are reproduced
            if pipe == 'shared' and LAY.index(l) in ls and not os.environ.get('FAKE'): e = abs(o[pipe][ls.index(LAY.index(l)), ..., 0, :] - archived(name)).max(); print(name, 'archived correlations reproduced, largest difference %.1e' % e, flush=True); assert e < 1e-8
    np.savez(TMPS / f'part_{k:02d}.npz', ls=ls, **o); print('part', k, 'done', flush=True)

# ---------- analysis ----------
DES = list(designs(NP, 4, (5, 6, 7, 8))); IX = {m: [LAY.index(c) for c in itertools.combinations(range(NP), m)] for m in range(4, 9)}; WT = {m: weights(NP, 4, list(itertools.combinations(range(NP), m))) for m in range(4, 9)}
ov = np.array([100 * (OVERLAP[0] * d / m + OVERLAP[1] * (d / m) ** 2) for _, m, d, *_ in DES]); MAIN = [next(k for k, q in enumerate(DES) if q[:3] == (kind, 7, 2)) for kind in ('joint', 'mean')]
def scores(S, kind, m): return S[:, IX[m]] if kind == 'joint' else np.einsum('ps,tsc->tpc', WT[m], S[:, IX[4]])      # S [windows, layouts, 2]
def person(S):                                                                                           # per design: observed, four versions, the four-talker curve at the same angles, accuracy
    c, o = {}, []
    for kind, m, d, P, i, j in DES:
        if (kind, m) not in c: X = scores(S, kind, m); c[kind, m] = parts(X), 100 * (X[..., 0] > X[..., 1]).mean()
        q, acc = c[kind, m]; g = np.diag(q[1]); o.append([*predict(q, i, j), 100 * change(4, q[1][i, j] / np.sqrt(g[i] * g[j]), 0.).mean(), acc])
    return np.array(o)
def few(S, kind, n, seed):                                                                               # squared error against the untouched windows: counting, formula
    _, m, _, _, i, j = DES[MAIN[0 if kind == 'joint' else 1]]; X = scores(S, kind, m); X = X - X.mean(-1, keepdims=True); c = X.argmax(-1); d = c[:, i] != c[:, j]; p, a, b = (X[:, i] * X[:, j]).sum(-1), (X[:, i] ** 2).sum(-1), (X[:, j] ** 2).sum(-1); g = np.random.default_rng(seed); o = np.zeros(2)
    for _ in range(REPS): t = g.permutation(len(X)); u, v = t[:n], t[n:]; r = d[v].mean(0); f = change(2, p[u].sum(0) / np.sqrt(a[u].sum(0) * b[u].sum(0)), 0.); o += np.array([((d[u].mean(0) - r) ** 2).mean(), ((f - r) ** 2).mean()]) / REPS
    return o * 1e4
def job(a): S, w = a; return person(S) if w is None else few(S, *w)
def analyse():
    from concurrent.futures import ProcessPoolExecutor
    f = sorted(TMPS.glob('part_*.npz'))
    if f: q = [np.load(x) for x in f]; ls = np.concatenate([x['ls'] for x in q]); assert sorted(ls) == list(range(len(LAY))); o = np.argsort(ls); np.savez_compressed(OUT / 'scores.npz', **{k: np.concatenate([x[k] for x in q])[o].astype(np.float32) for k in PIPE})
    z = np.load(OUT / 'scores.npz'); draw = np.random.default_rng(SEED).multinomial(15, np.ones(15) / 15, BOOT) / 15; ci = lambda x: [float(np.mean(x))] + np.quantile(draw @ x, [.025, .975]).tolist(); R, rows = {}, []; table(2); table(4)
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 12))) as ex:
        for pipe in PIPE:
            A = z[pipe].astype(float); assert np.isfinite(A).all(); G = lambda p, k: A[:, p, :, :, k].transpose(1, 2, 0, 3).reshape(60, len(LAY), 2); r = {}
            Q = np.array(list(ex.map(job, [(G(p, k), None) for k in range(len(DEC)) for p in range(15)]))).reshape(len(DEC), 15, len(DES), 7)
            for k, dec in enumerate(DEC):
                m = Q[k].mean(0); e = m[:, 1:5] - m[:, :1]; x = Q[k]; obs, pre = (x[:, MAIN[0], c] - x[:, MAIN[1], c] for c in (0, 3)); r[dec] = dict(mae=dict(zip(VAR, abs(e).mean(0).tolist())), bias=dict(zip(VAR, e.mean(0).tolist())), largest=dict(zip(VAR, abs(e).max(0).tolist())), bias_ci=ci((x[..., 3] - x[..., 0]).mean(1)), four_talker_curve=float(abs(m[:, 5] - m[:, 0]).mean()), overlap_only=float(abs(ov - m[:, 0]).mean()), person_mae=float(abs(x[..., 3] - x[..., 0]).mean()),
                    difference_observed=ci(obs), difference_formula=ci(pre), difference_gap=ci(pre - obs), change_joint=m[MAIN[0], [0, 3]].tolist(), change_mean=m[MAIN[1], [0, 3]].tolist(), accuracy_joint=float(m[MAIN[0], 6]), accuracy_mean=float(m[MAIN[1], 6]), accuracy_8=float(m[0, 6]))
                rows += [dict(pipeline=pipe, decoder=dec, kind=q[0], channels=2 * q[1], replaced=2 * q[2], observed=m[i, 0], formula=m[i, 3], pooled=m[i, 1], pooled_lead=m[i, 2], pairwise_lead=m[i, 4], four_talker_curve=m[i, 5], overlap_only=ov[i], accuracy=m[i, 6]) for i, q in enumerate(DES)]
            for kind in ('joint', 'mean'):
                for n in FEW: w = np.array(list(ex.map(job, [(G(p, 0), (kind, n, SEED + p)) for p in range(15)]))); r[f'few, {kind}, {n}'] = dict(rmse_count=float(w[:, 0].mean() ** .5), rmse_formula=float(w[:, 1].mean() ** .5), mse_formula_minus_count=ci(w[:, 1] - w[:, 0]), better=int((w[:, 1] < w[:, 0]).sum()))
            v = VAR[2]; L = r['LW']; r['C1'] = L['mae'][v] <= LIM; r['C2'] = all(r[d]['mae'][v] <= LIM for d in DEC[1:]); r['C3'] = L['mae'][v] < min(L['four_talker_curve'], L['overlap_only']); r['C4'] = abs(L['difference_gap'][0]) <= LIMD; r['C5'] = all(r[f'few, {k}, 10']['mse_formula_minus_count'][2] < 0 for k in ('joint', 'mean')); R[pipe] = r
    with open(OUT / 'designs.csv', 'w', newline='') as h: w = csv.DictWriter(h, rows[0].keys()); w.writeheader(); w.writerows(rows)
    json.dump(R, open(OUT / 'results.json', 'w'), indent=1); print({p: {k: R[p][k] for k in ('C1', 'C2', 'C3', 'C4', 'C5')} for p in PIPE})
if __name__ == '__main__': {'part': part, 'analyse': analyse}[sys.argv[1]]()
