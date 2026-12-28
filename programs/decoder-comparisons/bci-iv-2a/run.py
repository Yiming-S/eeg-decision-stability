"""Tuned joint decoder against subset averaging on BCI Competition IV 2a. See protocol.zh-CN.md.
Stages: part P V (one participant, version all or clean), analyse. MAT: folder with the .mat files; TMP: scratch folder for the full ridge paths."""
import sys, os, json, csv, math, importlib.util, numpy as np, torch
from pathlib import Path
from scipy.stats import norm
D = Path(__file__).resolve().parent; B = Path(os.environ.get('BASE', D.parent / '2026-12-22-bci2a-decision-stability')); TMP = Path(os.environ.get('TMP2A', D)); OUT = Path(os.environ.get('OUT2A', D))
s_ = importlib.util.spec_from_file_location('base', B / 'run.py'); base = importlib.util.module_from_spec(s_); s_.loader.exec_module(base)   # locked decoder of the earlier experiment
LAM = 10.0 ** np.arange(-4, 3.01, .5); K = len(LAM); VER = ('all', 'clean'); SEED, DRAWS = 2026122217, 1_000_000                                 # ridge relative to the mean eigenvalue

# ---------- decoding ----------
def path(Z, y, Q):                       # Z training and Q test tangent vectors [L, n, q]; discriminant scores [n_test, L, K, 4] with covariance S + lambda * mean eigenvalue * I
    mu = torch.stack([Z[:, y == c].mean(1) for c in range(4)], 1); X = Z - mu[:, y]; S = X.mT @ X / X.shape[1]; a = S.diagonal(dim1=1, dim2=2).mean(1); w, V = torch.linalg.eigh(S); w = w.clamp(min=0); m = mu @ V; q = Q @ V; o = []
    for lam in LAM: P = m / (w + lam * a[:, None])[:, None]; o.append(q @ P.mT - .5 * (P * m).sum(-1)[:, None])
    return torch.stack(o, 2).transpose(0, 1)
def fit(C, y, tr, te):                   # archived scores [n_test, 255, 4] and the ridge path [n_test, 255, K, 4]
    A0, P0 = [], []
    for sets in (base.SUB, base.PAR):
        H = base.contrasts(sets)[:, None]; A = H @ C[tr] @ H.mT; M = base.karcher(A); Z = base.tangent(A, M); Q = base.tangent(H @ C[te] @ H.mT, M); W, b = base.lda(Z, y[tr]); A0.append((Q @ W.mT + b[:, None]).transpose(0, 1)); P0.append(path(Z, y[tr], Q))
    return torch.cat(A0, 1).numpy(), torch.cat(P0, 1).numpy()
def part(p, v):
    torch.set_num_threads(int(os.environ.get('THREADS', 1))); M = Path(os.environ['MAT']); T, E = base.load(M / f'A0{p}T.mat'), base.load(M / f'A0{p}E.mat'); kT, kE = (T[2] == 0, E[2] == 0) if v == 'clean' else (T[2] >= 0, E[2] >= 0); z = np.load(B / 'scores.npz')
    n = len(T[1]); f = lambda q: q.nonzero()[:, 0]; a2, p2 = fit(torch.cat([T[0], E[0]]), torch.cat([T[1], E[1]]), f(kT), n + f(kE)); r = [fit(T[0], T[1], f(kT & (T[3] != k)), f(kT & (T[3] == k))) for k in range(6)]; a1, p1 = (np.concatenate([q[i] for q in r]) for i in (0, 1))
    e = [abs(a - z[f'{v}_{p}_{d}']).max() / abs(a).max() for a, d in ((a1, 'day1'), (a2, 'day2'))]; assert max(e) < 1e-8, e                       # stop unless the archived scores are reproduced
    np.savez(TMP / f'path_{v}_{p}.npz', day1=p1, day2=p2); print('participant', p, v, 'archived scores reproduced, relative difference %.1e' % max(e), flush=True)

# ---------- analysis ----------
W70 = np.array([[set(s) <= set(q) for s in base.SUB] for q in base.PAR], float) / 70; AB = np.array([[len(set(a) - set(b)) for b in base.PAR] for a in base.PAR]); EA, EB = np.nonzero(AB == 2); mean16 = lambda F: np.einsum('ps,ts...->tp...', W70, F)
def right(S, y): return S.argmax(-1) == y.reshape(-1, *[1] * (S.ndim - 2))
def swap(a, b): s = a[:, EA] & b[:, EA]; return 100 * (s & ~a[:, EB]).sum() / s.sum(), 100 * (s & ~b[:, EB]).sum() / s.sum()                                # post-swap error of both from common correct starts
last = lambda c: len(c) - 1 - int(np.argmax(c[::-1]))                                                                                                     # largest count, ties to the stronger ridge
def pick(P, y):                          # day-1 cross-validated scores: ridge by accuracy (joint), by being correct at both ends of a swap (joint), by accuracy (averaging)
    j = right(P[:, 210:], y); t = right(mean16(P[:, :210]), y); return last(j.sum((0, 1))), last(np.array([(j[:, EA, k] & j[:, EB, k]).sum() for k in range(K)])), last(t.sum((0, 1)))
def family(M):                           # M [9 people, contrasts]: simultaneous 95% intervals from the multivariate t distribution with n - 1 degrees of freedom
    n = len(M); mu = M.mean(0); se = M.std(0, ddof=1) / math.sqrt(n); R = np.corrcoef(M.T); w, V = np.linalg.eigh(R); g = np.random.default_rng(SEED); Z = g.standard_normal((DRAWS, len(mu))) @ (V * np.sqrt(w.clip(0))).T; c = np.quantile(abs(Z).max(1) / np.sqrt(g.chisquare(n - 1, DRAWS) / (n - 1)), .95)
    d = np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, 100000) / n; lo, hi = np.quantile(d @ M, [.025, .975], axis=0); return dict(mean=mu.tolist(), sim_lo=(mu - c * se).tolist(), sim_hi=(mu + c * se).tolist(), boot_lo=lo.tolist(), boot_hi=hi.tolist(), critical=float(c), better=(M > 0).sum(0).tolist())
def curve():                             # P(choice changes) for a relative score change x: 1 - 4 * integral of phi2 * Phi2^3
    t = np.linspace(-7, 7, 1401); dt = t[1] - t[0]; xs = np.linspace(0, 2 ** .5, 142); o = [0.]
    for x in xs[1:]: r = 1 - x * x / 2; s = math.sqrt(1 - r * r); u = (t[None] - r * t[:, None]) / s; k = norm.cdf(u) * norm.pdf(t)[:, None]; F = np.cumsum(k, 0) * dt - k * dt / 2; o.append(1 - 4 * (norm.pdf(t)[:, None] * norm.pdf(u) / s * F ** 3).sum() * dt * dt)
    return lambda x: np.interp(x, xs, o)
def rule(f, j): s = [(f['sim_lo'][4 * v + j], f['sim_hi'][4 * v + j]) for v in (0, 1)]; return 'averaging more stable' if all(a > 0 for a, _ in s) else 'joint more stable' if all(b < 0 for _, b in s) else 'not separated'
def save(name, rows):
    with open(OUT / name, 'w', newline='') as h: w = csv.DictWriter(h, rows[0].keys()); w.writeheader(); w.writerows(rows)
def analyse():
    z = np.load(B / 'scores.npz'); S, per, rid, R = {}, [], [], {}; g = curve(); form = {(v, k): [] for v in VER for k in ('archived', 'tuned')}
    for v in VER:
        for p in range(1, 10):
            q = np.load(TMP / f'path_{v}_{p}.npz'); y1, y = z[f'{v}_{p}_day1_y'], z[f'{v}_{p}_day2_y']; P1, P2 = q['day1'], q['day2']; k = pick(P1, y1); A = z[f'{v}_{p}_day2']; F = dict(J=A[:, 210:], T=A[:, :210], Jt=P2[:, 210:, k[0]], Js=P2[:, 210:, k[1]], Tt=P2[:, :210, k[2]]); S |= {f'{v}_{p}_Jt': F['Jt'], f'{v}_{p}_Js': F['Js'], f'{v}_{p}_Ft': F['Tt'], f'{v}_{p}_pick': np.array(k)}
            X = {m: mean16(x) if m[0] == 'T' else x for m, x in F.items()}; c = {m: right(x, y) for m, x in X.items()}; ch = {m: x.argmax(-1) for m, x in X.items()}
            row = dict(version=v, person=p, trials=len(y), ridge_Jt=LAM[k[0]], ridge_Js=LAM[k[1]], ridge_Tt=LAM[k[2]], **{f'accuracy_{m}': 100 * x.mean() for m, x in c.items()}, **{f'disagreement_{m}': 100 * (x[:, EA] != x[:, EB]).mean() for m, x in ch.items()})
            for a, b in (('J', 'T'), ('Jt', 'T'), ('Jt', 'Tt'), ('Js', 'T'), ('Js', 'Tt'), ('J', 'Jt')): row[f'error_{a}_vs_{b}'], row[f'error_{b}_vs_{a}'] = swap(c[a], c[b])
            per.append(row)
            for i in range(K):
                for m, x in (('joint', P2[:, 210:, i]), ('mean', mean16(P2[:, :210, i]))): d = right(x, y); e = x.argmax(-1); s = d[:, EA]; rid.append(dict(version=v, person=p, method=m, ridge=LAM[i], accuracy=100 * d.mean(), disagreement=100 * (e[:, EA] != e[:, EB]).mean(), own_start_error=100 * (s & ~d[:, EB]).sum() / s.sum()))
            for n, a, b in (('archived', 'T', 'J'), ('tuned', 'Tt', 'Jt')): fa, jo, _ = base.target_first(np.concatenate([F[a], F[b]], 1), y); t = base.tables(fa, jo); form[v, n].append(np.c_[t[:, 1], g(t[:, 0])] * 100)
    f = lambda v, a, b: [r[f'error_{a}_vs_{b}'] - r[f'error_{b}_vs_{a}'] for r in per if r['version'] == v]; h = lambda v, a, b: [r[f'accuracy_{a}'] - r[f'accuracy_{b}'] for r in per if r['version'] == v]
    for n, G in (('tuned', [('error Jt-T', f, 'Jt', 'T'), ('error Jt-Tt', f, 'Jt', 'Tt'), ('accuracy T-Jt', h, 'T', 'Jt'), ('accuracy Tt-Jt', h, 'Tt', 'Jt')]), ('secondary', [('error Js-T', f, 'Js', 'T'), ('error Js-Tt', f, 'Js', 'Tt'), ('error J-Jt', f, 'J', 'Jt'), ('accuracy Jt-J', h, 'Jt', 'J')]), ('archived', [('error J-T', f, 'J', 'T'), ('accuracy T-J', h, 'T', 'J')])): R[n] = dict(contrasts=[f'{a}, {v}' for v in VER for a, *_ in G], **family(np.array([q(v, a, b) for v in VER for _, q, a, b in G]).T))
    R['decision_tuned'] = rule(R['tuned'], 0); R['decision_same_tuning'] = rule(R['tuned'], 1)
    for v in VER: m = [r for r in per if r['version'] == v]; R[f'means_{v}'] = {k: float(np.mean([r[k] for r in m])) for k in m[0] if k not in ('version', 'person') and not k.startswith('ridge')}
    R['formula'] = {f'{v}, {n}': (lambda t: dict(mae=float(abs(t[:, 1] - t[:, 0]).mean()), bias=float((t[:, 1] - t[:, 0]).mean()), max=float(abs(t[:, 1] - t[:, 0]).max()), averaging_16_4=t[17].tolist(), joint_16_4=t[20].tolist()))(np.mean(x, 0)) for (v, n), x in form.items()}
    np.savez_compressed(OUT / 'scores.npz', **S); save('people.csv', per); save('ridge_path.csv', rid); json.dump(R, open(OUT / 'results.json', 'w'), indent=1); print('analysis done')
if __name__ == '__main__': part(int(sys.argv[2]), sys.argv[3]) if sys.argv[1] == 'part' else analyse()
