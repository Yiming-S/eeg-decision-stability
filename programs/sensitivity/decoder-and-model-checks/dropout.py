"""Part B. One decoder for every layout, trained with pairs of contacts left out at random, against averaging and against the tuned joint decoder of each layout. See protocol.zh-CN.md.
Training minimizes the expected loss over the random layouts. For both decoders this needs only sums over all layouts, each weighted by its probability, so no layouts have to be drawn.

python -I -B dropout.py two       two talkers (Ear-SAAD), on the GPU, computed twice -> dropout_two.npz
python -I -B dropout.py motor     motor imagery (BCI Competition IV 2a), on the GPU, computed twice -> dropout_motor.npz
python -I -B dropout.py results   comparison with the stored scores of averaging and of the tuned joint decoders -> dropout.json
python -I -B dropout.py cost      memory, multiplications and time on one core of ys -> cost.json"""
import os, sys, json, time, itertools
from math import comb
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared as Z

TWO, MOTOR = '2026-12-22-earsaad-joint-tuning', '2026-12-22-bci2a-joint-tuning'
RATES = (0., .1, .2, .3, .5)                                             # probability that a pair is left out of a training window; at least four pairs stay; zero: trained with all pairs only
layouts = lambda n: [c for m in range(4, n + 1) for c in itertools.combinations(range(n), m)]


def share(L, n):
    """Probability of every layout for every rate [rates, layouts]: each pair is left out independently, given that at least four stay."""
    w = np.array([[(1 - p) ** len(l) * p ** (n - len(l)) for l in L] for p in RATES]); return w / w.sum(1, keepdims=True)


def choose(count):
    """Rate and ridge with the most correct decisions in the inner folds [rates, ridges]; ties go to the stronger ridge, then to the lower rate."""
    k = max(j for j in range(count.shape[1]) if count[:, j].max() == count.max()); return int(np.argmax(count[:, k])), k


def tuned(name):
    """The programs that tuned the joint decoders: same folds, ridges and statistics."""
    os.environ.setdefault('BASE', str(Z.E / '2026-12-22-bci2a-decision-stability')); return Z.module(f'{name}/run.py')


# ---------------------------------------------------------------- two talkers: linear decoder, missing contacts are zero
def recordings(pipe, order, cuda):
    """Second moments of the lagged EEG of every recording: sum, products, products with the attended envelope, products of the contacts; and of every centered window: products, products with the difference of both normalized envelopes."""
    import torch
    z = np.load(Z.DATA / 'saad.npz'); X = cuda(z['raw' if pipe == 'own' else 'shared'][..., :18].reshape(90, 12000, 18)); a = z['att'].reshape(90); env = z['env'].reshape(90, 12000, 2); Y = cuda(np.stack([env[np.arange(90), :, a], env[np.arange(90), :, 1 - a]], 2))
    s, G, c, k, Gw, b = (torch.zeros(q, device='cuda') for q in ((90, 162), (90, 162, 162), (90, 162), (90, 18, 18), (90, 10, 162, 162), (90, 10, 162)))
    for i in order:
        L = torch.zeros(12000, 18, 9, device='cuda')
        for l in range(9): L[:12000 - l, :, l] = X[i, l:]
        L = L.reshape(12000, 162); s[i], G[i], c[i], k[i] = L.sum(0), L.T @ L, L.T @ Y[i, :, 0], X[i].T @ X[i]; R = L.reshape(10, 1200, 162); R = R - R.mean(1, keepdim=True); y = Y[i].reshape(10, 1200, 2); y = y - y.mean(1, keepdim=True); y = y / y.norm(dim=1, keepdim=True); Gw[i] = R.mT @ R; b[i] = torch.einsum('wtp,wt->wp', R, y[..., 0] - y[..., 1])
    return s, G, c, k, Gw, b


def one_pass(pipe, back, J, L, pi, ends, lam, B, A, test):
    """All fits for one version. Correlation with the attended minus that with the other talker for the tested recordings [90, rates, ridges, 10 windows, layouts], and the number of correct decisions in every inner fold [90, rates, 56, ridges]. back: everything in another order."""
    import torch
    cuda = lambda x: torch.as_tensor(x, device='cuda'); one = torch.eye(162, device='cuda'); n = 12000 * B.sum(1); sets, Q = len(B), len(RATES); turn = lambda x: list(x)[::-1] if back else list(x); s, G, c, K, Gw, b = recordings(pipe, turn(range(90)), cuda); P = []
    for l in L:                                                          # the layout as a map of all 18 contacts: reference to the mean of its own contacts (own), then zero for the missing ones
        e = torch.eye(18, device='cuda')[[*l, *[9 + i for i in l]]]; M = e - e.mean(0) if pipe == 'own' else e; P.append(e.T @ M)
    P = torch.stack(P); v = torch.einsum('lij,tjk,lik->lt', P, K, P) if pipe == 'own' else torch.ones(len(L), 90, device='cuda'); wide = lambda l: torch.kron(P[l], torch.eye(9, device='cuda'))      # v: power of a recording in the layout, to which the paper scales it
    second, x, m = torch.zeros(Q, 90, 162, 162, device='cuda'), torch.zeros(Q, 90, 162, device='cuda'), torch.zeros(len(L), sets, 162, device='cuda')
    for l in turn(range(len(L))):
        w = wide(l); u = v[l].sqrt()[:, None]; m[l] = B @ (s @ w.T / u); x += pi[:, l][:, None, None] * (c @ w.T / u); g = w @ G @ w.T / v[l][:, None, None]
        for r in range(Q): second[r] += pi[r, l] * g
        if l % 40 == 0: time.sleep(.01)
    del G, g; x = B @ x; ends_ = torch.stack([wide(l) for l in ends]); count = np.zeros((90, Q, 56, len(lam)), int); last = np.zeros((90, Q, len(lam), 10, len(ends)))
    for r in turn(range(Q)):                                             # S: covariance of every training listener, expected over the random layouts [sets, 162, 162]
        S = ((B @ second[r].reshape(90, -1)).reshape(-1, 162, 162) - (m * pi[r][:, None, None]).permute(1, 2, 0) @ m.permute(1, 0, 2) / n[:, None, None]) / (n - 1)[:, None, None]; tr = S.diagonal(dim1=1, dim2=2).mean(1)
        for f in turn(range(90)):
            C = (A[f] @ S.reshape(sets, -1)).reshape(57, 1, 162, 162) + (A[f] @ tr)[:, None, None, None] * lam[None, :, None, None] * one; U, bad = torch.linalg.cholesky_ex(C); assert not bad.any(); w = torch.cholesky_solve((A[f] @ x[r])[:, None, :, None].expand(57, len(lam), 162, 1), U)[..., 0]
            w = torch.einsum('jka,lab->jklb', w, ends_).reshape(57, -1, 162); h, y = Gw[test[f]], b[test[f]]; o = torch.stack([torch.einsum('jqa,ja->jq', w, y[:, i]) / ((w @ h[:, i]) * w).sum(2).sqrt() for i in range(10)], 1).reshape(57, 10, len(lam), len(ends)).permute(0, 2, 1, 3)
            assert bool(torch.isfinite(o).all()); count[f, r], last[f, r] = (o[:56] > 0).sum((2, 3)).cpu().numpy(), o[56].cpu().numpy(); time.sleep(.01)
    Z.say(f'随机去掉触点训练：双人对话，{pipe}，第 {1 + back} 遍完成'); return last, count


def two():
    import torch
    torch.set_default_dtype(torch.float64); J = tuned(TWO); F, I = J.folds(); L = layouts(9); pi = torch.as_tensor(share(L, 9), device='cuda'); lam = torch.as_tensor(J.LAM, device='cuda'); ends = [L.index(l) for l in J.L14]; out = {}
    keys = sorted({q for f in F.values() for q in f.items()} | {q for v in I.values() for _, g in v for q in g.items()}); at = {q: i for i, q in enumerate(keys)}; B = np.zeros((len(keys), 90)); A = np.zeros((90, 57, len(keys))); test = np.zeros((90, 57), int)      # recordings of every training listener; training listeners of every fit, who count alike; recording that is scored
    for i, (q, tr) in enumerate(keys): B[i, [6 * q + t for t in tr]] = 1
    for f, k in enumerate(F):
        assert len(I[k]) == 56
        for j, ((q, u), g) in enumerate([*I[k], (k, F[k])]): test[f, j] = 6 * q + u; A[f, j, [at[x] for x in g.items()]] = 1 / len(g)
    B, A = (torch.as_tensor(q, device='cuda') for q in (B, A))
    for pipe in J.PIPE:
        (o, inner), (o2, inner2) = (one_pass(pipe, back, J, L, pi, ends, lam, B, A, test) for back in (False, True)); far = float(abs(o - o2).max()); assert far < 1e-9 and np.array_equal(inner, inner2), ('the two calculations differ', far); count = inner.sum(2)
        pick = np.array([choose(q) for q in count]); best = np.array([[J.last(q) for q in c] for c in count]); out |= {f'{pipe}_scores': np.stack([o[f, r, k] for f, (r, k) in enumerate(pick)]).reshape(15, 60, len(ends)), f'{pipe}_pick': pick, f'{pipe}_count': count, f'{pipe}_inner': np.array([inner[f, r, :, k] for f, (r, k) in enumerate(pick)]), f'{pipe}_twice': far,
                f'{pipe}_by_rate': np.stack([np.stack([o[f, r, best[f, r]] for f in range(90)]).reshape(15, 60, len(ends)) for r in range(len(RATES))])}      # by_rate: every rate with its own best ridge, for description
    np.savez_compressed(Z.OUT / 'dropout_two.npz', **out); Z.say('随机去掉触点训练：双人对话算完')


# ---------------------------------------------------------------- motor imagery: covariance decoder, missing contacts are filled in by regression
def complete(M, sets, B, full):
    """What makes a covariance of all ten pairs from that of a layout [layouts, 19, 19] each: the contrasts that the layout does not have are replaced by their best linear prediction from those it has, and the variance that the prediction lacks is added. M: mean covariance of the training trials."""
    import torch
    R = B.contrasts(sets) @ full.T; K = torch.linalg.solve(R @ M @ R.mT, R @ M).mT; T = K @ R; return T, M - T @ M


def tangent(C, T, rest, G, B): return B.tangent(T[:, None] @ C[None] @ T.mT[:, None] + rest[:, None], G.expand(len(T), -1, -1))


def fit(C, y, D, B, J, L, pi, ends, full, back):
    """Training covariances C with classes y, test covariances D, all in the 19 contrasts of the ten pairs. Discriminant scores of the test trials [rates, trials, layouts of eight pairs, ridges, classes]."""
    import torch
    M = C.mean(0); G = B.karcher(C[None])[0]; n = len(y); q = 190; second, first = torch.zeros(len(RATES), q, q, device='cuda'), torch.zeros(len(RATES), 4, q, device='cuda'); groups = {}; size = 5 if back else 7
    for l, s in enumerate(L): groups.setdefault(len(s), []).append(l)
    for g in (list(groups.values())[::-1] if back else groups.values()):
        for i in range(0, len(g), size):
            l = g[i:i + size]; X = tangent(C, *complete(M, [L[j] for j in l], B, full), G, B); w = pi[:, l]
            for r in range(len(RATES)):
                if float(w[r].sum()) > 0: second[r] += (X * w[r][:, None, None]).reshape(-1, q).T @ X.reshape(-1, q) / n; first[r] += torch.stack([(w[r][:, None] * X[:, y == c].mean(1)).sum(0) for c in range(4)])
        time.sleep(.01)
    part = torch.stack([(y == c).double().mean() for c in range(4)]); S = second - torch.einsum('c,rca,rcb->rab', part, first, first); a = S.diagonal(dim1=1, dim2=2).mean(1); w, V = torch.linalg.eigh((S + S.mT) / 2); w = w.clamp(min=0); X = tangent(D, *complete(M, ends, B, full), G, B); out = []
    for r in range(len(RATES)):
        m, x = first[r] @ V[r], X @ V[r]; out.append(torch.stack([x @ (p := m / (w[r] + lam * a[r])).T - .5 * (p * m).sum(1) for lam in J.LAM], 2).transpose(0, 1))
    return torch.stack(out)


def motor():
    import torch
    J = tuned(MOTOR); B = J.base; folder = Path(os.environ.get('MOTOR', '/mnt/data1/raw/NEMAR/nm000139/sourcedata')); L = layouts(10); pi = torch.as_tensor(share(L, 10), device='cuda'); full = B.contrasts([tuple(range(10))])[0]; out = {}; few = int(os.environ.get('FEW', 9)) if Z.FAKE else 9
    if not Z.FAKE:
        for h, f in (q.split() for q in (Z.E / '2026-12-22-bci2a-decision-stability' / 'data.sha256').read_text().splitlines()): assert Z.sha(folder / f) == h, f
    for p in range(1, few + 1):
        T, E = (B.load(folder / f'A0{p}{q}.mat') for q in 'TE'); CT, CE = (full @ q[0] @ full.T for q in (T, E))
        for v in J.VER:
            kT, kE = ((q[2] == 0) | (v == 'all') for q in (T, E)); done = []
            for back in (False, True):
                count = np.zeros((6, len(RATES), len(J.LAM)), int)
                for k in range(6)[::-1 if back else 1]:                  # ridge and rate: one run of day 1 left out at a time, all layouts of eight pairs
                    a, b = kT & (T[3] != k), kT & (T[3] == k); s = fit(CT[a], T[1][a], CT[b], B, J, L, pi, B.PAR, full, back); count[k] = (s.argmax(-1) == T[1][b][None, :, None, None]).sum((1, 2)).cpu().numpy()
                done.append((fit(CT[kT], T[1][kT], CE[kE], B, J, L, pi, B.PAR, full, back).cpu().numpy(), count))
            far = float(abs(done[0][0] - done[1][0]).max() / abs(done[0][0]).max()); assert far < 1e-9 and np.array_equal(done[0][1], done[1][1]), ('the two calculations differ', far)
            o, runs = done[0]; count = runs.sum(0); r, k = choose(count); out |= {f'{v}_{p}': o[r, :, :, k], f'{v}_{p}_pick': np.array((r, k)), f'{v}_{p}_count': count, f'{v}_{p}_runs': runs[:, r, k], f'{v}_{p}_by_rate': np.stack([o[i, :, :, J.last(count[i])] for i in range(len(RATES))]), f'{v}_{p}_y': E[1][kE].cpu().numpy()}
        Z.say(f'随机去掉触点训练：运动想象，第 {p} 人完成，两遍一致')
    np.savez_compressed(Z.OUT / 'dropout_motor.npz', **out); Z.say('随机去掉触点训练：运动想象算完')


# ---------------------------------------------------------------- comparison
CONTRASTS = (('error D-T', lambda r: r['error_D_vs_T'] - r['error_T_vs_D']), ('accuracy T-D', lambda r: r['accuracy_T'] - r['accuracy_D']), ('error D-Jt', lambda r: r['error_D_vs_Jt'] - r['error_Jt_vs_D']), ('accuracy D-Jt', lambda r: r['accuracy_D'] - r['accuracy_Jt']))


def rows(data, J):
    """For every version and person: accuracy, changed choices when two pairs are replaced, and post-swap errors from starts that both decoders get right. T: averaging, Jt: joint decoder of each layout with tuned ridge, D: one decoder trained with pairs left out."""
    out = []
    if data == 'two-talker':
        d, z = np.load(Z.OUT / 'dropout_two.npz'), np.load(Z.earlier(f'{TWO}/scores.npz') if not Z.FAKE else Z.DATA / 'joint_two.npz'); A, B = J.A14, J.B14
        for v in J.PIPE:
            for p in range(15):
                X = {'T': z[f'{v}_14_T'][p], 'Jt': z[f'{v}_14_Jt'][p], 'D': d[f'{v}_scores'][p]} | {f'D {q}': d[f'{v}_by_rate'][i][p] for i, q in enumerate(RATES)}; out.append((v, p + 1, {m: x > 0 for m, x in X.items()}, {m: x > 0 for m, x in X.items()}))
        swap = lambda a, b: J.swap(a, b, A, B)
    else:
        d, z, f = np.load(Z.OUT / 'dropout_motor.npz'), np.load(Z.earlier(f'{MOTOR}/scores.npz') if not Z.FAKE else Z.DATA / 'joint_motor.npz'), np.load(Z.DATA / 'mi_scores.npz'); A, B, swap = J.EA, J.EB, J.swap
        for v in J.VER:
            for p in range(1, 10):
                if f'{v}_{p}' not in d.files: assert Z.FAKE; continue
                y = f[f'{v}_{p}_day2_y']; assert np.array_equal(y, d[f'{v}_{p}_y']); X = {'T': J.mean16(f[f'{v}_{p}_day2'][:, :210]), 'Jt': z[f'{v}_{p}_Jt'], 'D': d[f'{v}_{p}']} | {f'D {q}': d[f'{v}_{p}_by_rate'][i] for i, q in enumerate(RATES)}; c = {m: x.argmax(-1) for m, x in X.items()}; out.append((v, p, c, {m: x == y[:, None] for m, x in c.items()}))
    R = []
    for v, p, c, ok in out:
        r = dict(version=v, person=p, **{f'accuracy_{m}': 100 * x.mean() for m, x in ok.items()}, **{f'changed_{m}': 100 * (x[:, A] != x[:, B]).mean() for m, x in c.items()}, **{f'lost_{m}': 100 * (x[:, A] & ~x[:, B]).mean() for m, x in ok.items()})
        for a, b in (('D', 'T'), ('D', 'Jt'), ('Jt', 'T')): r[f'error_{a}_vs_{b}'], r[f'error_{b}_vs_{a}'] = swap(ok[a], ok[b])
        R.append({q: x if isinstance(x, (str, int)) else float(x) for q, x in r.items()})
    return R


def results():
    S = {}
    for data, J in (('two-talker', tuned(TWO)), ('motor imagery', tuned(MOTOR))):
        R = rows(data, J); V = J.PIPE if data == 'two-talker' else J.VER; get = lambda v: [r for r in R if r['version'] == v]; f = J.family(np.array([[g(r) for r in get(v)] for v in V for _, g in CONTRASTS]).T); word = lambda j, up, down: (lambda s: up if all(a > 0 for a, _ in s) else down if all(b < 0 for _, b in s) else 'not separated')([(f['sim_lo'][4 * i + j], f['sim_hi'][4 * i + j]) for i in (0, 1)])
        S[data] = dict(contrasts=[f'{n}, {v}' for v in V for n, _ in CONTRASTS], **f, verdict=dict(error_against_averaging=word(0, 'averaging lower', 'one decoder lower'), accuracy_against_averaging=word(1, 'averaging higher', 'one decoder higher'), error_against_tuned=word(2, 'tuned joint lower', 'one decoder lower'), accuracy_against_tuned=word(3, 'one decoder higher', 'tuned joint higher')),
                       means={v: {q: float(np.mean([r[q] for r in get(v)])) for q in R[0] if q not in ('version', 'person')} for v in V}, changed={v: {f'{a}-{b}': Z.point([r[f'changed_{a}'] - r[f'changed_{b}'] for r in get(v)]) for a, b in (('D', 'T'), ('D', 'Jt'), ('Jt', 'T'))} for v in V}, people=R)
    for data, f, V in (('two-talker', 'dropout_two.npz', ('own', 'shared')), ('motor imagery', 'dropout_motor.npz', ('all', 'clean'))):
        d = np.load(Z.OUT / f); S[data]['picked'] = {v: np.array(d[f'{v}_pick'] if data == 'two-talker' else [d[f'{v}_{p}_pick'] for p in range(1, 10) if f'{v}_{p}' in d.files]).tolist() for v in V}
    Z.save('dropout.json', S)
    for data, x in S.items():
        print(data, x['verdict']); [print('   %-24s %+.2f [%+.2f, %+.2f]' % q) for q in zip(x['contrasts'], x['mean'], x['sim_lo'], x['sim_hi'])]
        for v, m in x['means'].items(): print('  ', v, {q: round(m[q], 2) for q in m if q.split('_')[-1] in ('T', 'Jt', 'D') or q[:8] in ('accuracy', 'changed_')}); print('   changed', {q: '%.2f [%.2f, %.2f]' % (u['mean'], u['lo'], u['hi']) for q, u in x['changed'][v].items()}); print('   rate and ridge', sorted(map(tuple, x['picked'][v])))
    Z.say('随机去掉触点训练：统计完成')


# ---------------------------------------------------------------- cost
def cost():
    """One window decoded again as a whole, in single precision, on one core. The averaging decoder computes every subset of four pairs, with the features shared between subsets."""
    g = np.random.default_rng(0); f4 = lambda *s: g.standard_normal(s).astype(np.float32); out = {}
    def clock(f, repeat=400): [f() for _ in range(20)]; t = []; [(a := time.perf_counter(), f(), t.append(time.perf_counter() - a)) for _ in range(repeat)]; return 1000 * float(np.median(t))
    def linear(n, pairs, lags, K):
        contacts = 2 * pairs; x, Y = f4(n, contacts), f4(n, K); Y -= Y.mean(0); Y /= np.linalg.norm(Y, axis=0); S = list(itertools.combinations(range(pairs), 4)); W = np.zeros((contacts * lags, len(S)), np.float32)
        for j, s in enumerate(S): c = [*s, *[pairs + i for i in s]]; at = np.array([lags * i + l for i in c for l in range(lags)]); W[at, j] = f4(len(at))
        def score(W):
            L = np.zeros((n, contacts, lags), np.float32)
            for l in range(lags): L[:n - l, :, l] = x[l:]
            r = L.reshape(n, -1) @ W; r -= r.mean(0); r /= np.sqrt((r * r).sum(0)); return (Y.T @ r).mean(1).argmax()
        one = f4(contacts * lags, 1); coef = 8 * lags; return dict(subsets=len(S), averaging=dict(coefficients=len(S) * coef, multiplications=n * len(S) * (coef + K), ms=clock(lambda: score(W))), joint=dict(coefficients=contacts * lags, multiplications=n * (contacts * lags + K), ms=clock(lambda: score(one))))
    def covariance(pairs, K=4, n=500):
        contacts = 2 * pairs; x = f4(n, contacts); S = list(itertools.combinations(range(pairs), 4))
        def make(sets):                                                  # whitening of the contrasts of a layout [q, contacts], weights and offsets of the classes
            c = np.array([[*s, *[pairs + i for i in s]] for s in sets]); q = c.shape[1] - 1; H = np.linalg.qr(np.c_[np.ones(q + 1), g.standard_normal((q + 1, q))])[0][:, 1:].T; A = np.stack([f4(q, q) @ H.astype(np.float32) for _ in sets]); return c, A, f4(len(sets), K, q * (q + 1) // 2), f4(len(sets), K), np.triu_indices(q)
        def score(c, A, W, b, t):
            z = x - x.mean(0); C = z.T @ z; w, V = np.linalg.eigh(A @ C[c[:, :, None], c[:, None]] @ A.transpose(0, 2, 1)); X = ((V * np.log(np.maximum(w, 1e-6))[:, None]) @ V.transpose(0, 2, 1))[:, t[0], t[1]]; return ((W @ X[:, :, None])[..., 0] + b).mean(0).argmax()
        def count(m, sets): q = 2 * m - 1; f = q * (q + 1) // 2; return dict(coefficients=sets * (q * 2 * m + K * (f + 1)), multiplications=sets * (q * (2 * m) ** 2 + q * q * 2 * m + 9 * q ** 3 + q * q * (q + 1) // 2 + K * f) + n * contacts * (contacts + 1) // 2)      # eigenvectors: about 9 q^3
        a, b = make(S), make([tuple(range(pairs))]); return dict(subsets=len(S), averaging=dict(count(4, len(S)), ms=clock(lambda: score(*a))), joint=dict(count(pairs, 1), ms=clock(lambda: score(*b))))
    for name, f, n, per, window in (('two-talker', lambda: linear(1200, 7, 9, 2), 9, lambda m: 18 * m, 60.), ('four-talker', lambda: linear(3840, 8, 33, 4), 10, lambda m: 66 * m, 60.), ('motor imagery', lambda: covariance(8), 10, lambda m: (2 * m - 1) * 2 * m + 4 * ((2 * m - 1) * m + 1), 2.)):
        x = f(); L = layouts(n); x['window_seconds'] = window; x['all_layouts'] = dict(layouts=len(L), subset_decoders=comb(n, 4), averaging=comb(n, 4) * per(4), joint_of_each_layout=sum(per(len(l)) for l in L), one_decoder=per(n) + (190 if name == 'motor imagery' else 0)); out[name] = x      # motor imagery also keeps the mean covariance that fills in missing contacts
        for q in ('averaging', 'joint'): x[q]['kB'] = 4 * x[q]['coefficients'] / 1000
        x['all_layouts']['kB'] = {q: 4 * x['all_layouts'][q] / 1000 for q in ('averaging', 'joint_of_each_layout', 'one_decoder')}; print(name, json.dumps(x))
    out['machine'] = dict(threads=os.environ.get('OMP_NUM_THREADS'), processor=next((q.split(':')[1].strip() for q in open('/proc/cpuinfo') if q.startswith('model name')), '') if Path('/proc/cpuinfo').exists() else '', precision='single', program='numpy'); Z.save('cost.json', out); Z.say('内存和耗时量完')


if __name__ == '__main__':
    what = sys.argv[1]
    if what in ('two', 'motor'): Z.locked()
    dict(two=two, motor=motor, results=results, cost=cost)[what]()
