"""Part D. How far may positions and candidates differ before equal weights are no longer the best choice in the model? Simulation only. See protocol.zh-CN.md.
Every person of the paper enters with the variances and the mean lead of the stored equal-weight scores. Two assumptions of the model are then broken in steps:
  positions   half of the positions get R times the noise (standard deviation) of the others, with the mean variance unchanged; the target leads by the same amount on every position
  candidates  with four candidates the noise of the target and one rival, and of the two other rivals, is correlated

python -I -B sensitivity.py run       -> sensitivity.json (weights are learned on one core, windows are drawn on the GPU)
python -I -B sensitivity.py report    tables on the screen"""
import os, sys, json, time, itertools
from math import comb
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared as Z

SETS = {'four-talker': dict(version='original', N=10, m=8, K=4, train=450), 'two-talker': dict(version='own', N=9, m=7, K=2, train=560), 'motor imagery': dict(version='all', N=10, m=8, K=4, train=288)}      # first analyses; windows for learning weights as in the paper
RATIOS, RHO = (1., 1.25, 1.5, 2., 2.5, 3.), (0., .25, .5, .75, .9)
SEED, LEARN, TESTS, HALVES, DRAWN, OTHER = 2026122431, 3, 200, 50, 400000, 10      # sets of training windows; test recordings and halves for the measured gap; windows for correlated candidates; draws of random weights


def components(c):
    """Variances of the terms of order 0 to 4 from the covariance of two subsets that share h positions, clipped at zero."""
    return np.maximum([sum((-1) ** (o - h) * comb(o, h) * c[h] for h in range(o + 1)) for o in range(5)], 0)


def field(v, f, S):
    """Covariance of the scores of all subsets if the noise variance of every term is multiplied by the factors of its positions."""
    P = np.zeros((len(S), len(f))); [P.__setitem__((a, list(s)), 1.) for a, s in enumerate(S)]; e = [np.ones((len(S), len(S)))] + [np.zeros((len(S), len(S))) for _ in range(4)]
    for i, x in enumerate(f):                                            # elementary symmetric polynomials of the factors of the shared positions, one position after the other
        both = np.outer(P[:, i], P[:, i]) * x
        for o in range(4, 0, -1): e[o] = e[o] + both * e[o - 1]
    return sum(v[o] * e[o] for o in range(5))


def geometry(N, m):
    S, L = (list(itertools.combinations(range(N), q)) for q in (4, m)); on = np.array([[set(s) <= set(l) for s in S] for l in L], float); i, j = np.array([(a, b) for a, b in itertools.combinations(range(len(L)), 2) if len(set(L[a]) & set(L[b])) == m - 2]).T; return S, L, on, i, j


def additive(b, S, L, on):
    """Weights of the paper's form: the weight of a subset in a layout departs from equal by the coefficients of its positions, centered in the layout."""
    b = np.asarray(b, float); s = np.array([b[list(q)].sum() for q in S]); m = np.array([b[list(q)].mean() for q in L]); return on * (1 + s - 4 * m[:, None]) / on.sum(1, keepdims=True)


def rates(R, W, C, lead, K, i, j):
    """Exact values of the model: rate of changed choices for every swap [%] and mean accuracy of the layouts [%]."""
    X = W @ C @ W.T; v = np.diagonal(X); one = np.ones(1); q, at = np.unique(np.round(np.stack([v[i], v[j], X[i, j]], 1) / v.max(), 12), axis=0, return_inverse=True); u, to = np.unique(np.round(v / v.max(), 12), return_inverse=True)      # swaps that are alike are computed once
    return R.model(q[..., None] * v.max(), one, lead, K)[0][at.reshape(-1)], float(R.model(np.stack([u, u, u * (1 - 1e-6)], 1)[..., None] * v.max(), one, lead, K)[3][to.reshape(-1)].mean())


def noisy(N, r):
    """Factors of the noise variances: the first half of the positions (rounded down) is noisy, mean one. b: tilt towards the quiet positions with sum zero."""
    h = N // 2; f = np.r_[np.full(h, r * r), np.ones(N - h)]; b = np.r_[np.full(h, -1 / h), np.full(N - h, 1 / (N - h))]; return f / f.mean(), b / abs(b).max()


def best(f, lo, hi):
    """Smallest value of a function of one number: grid, then golden section around the best point."""
    x = np.linspace(lo, hi, 25); y = [f(q) for q in x]; k = int(np.argmin(y)); a, b = x[max(k - 1, 0)], x[min(k + 1, 24)]; g = (5 ** .5 - 1) / 2
    for _ in range(25):
        c, d = b - g * (b - a), a + g * (b - a)
        if f(c) < f(d): b = d
        else: a = c
    return (a + b) / 2


def run():
    import torch
    torch.set_default_dtype(torch.float64); O = Z.module('2026-12-24-overlapping-windows/overlap.py'); R = O.R; os.environ.setdefault('MI', str(Z.DATA / 'mi_scores.npz')); T = Z.module('2026-12-23-learned-weights-worst-swap/run.py'); R.DATA = Z.DATA; cuda = lambda x: torch.as_tensor(np.ascontiguousarray(x), device='cuda'); out = {}
    for d, s in SETS.items():
        N, m, K = s['N'], s['m'], s['K']; S, L, on, i, j = geometry(N, m); equal = on / on.sum(1, keepdims=True); g = T.GEO['two-talker' if N == 9 else 'motor imagery']; assert g.S == S and g.P == L; people = R.people(d, s['version'])[:int(os.environ.get('FEW', 99)) if Z.FAKE else 99]; rows = []
        for p, (F, y) in enumerate(people):
            n = len(F); r = np.random.default_rng([SEED, list(SETS).index(d), p]); t = F[np.arange(n), :, y]; rest = np.stack([F[np.arange(n), :, (y + a) % K] for a in range(1, K)], -1); X = np.concatenate([t[..., None], rest], -1); c, lead = R.variances(X, np.zeros(n, int), R.GEO[N][1]); v = components(c); row = dict(person=p + 1, windows=n, lead=lead, variances=v.tolist(), positions={})
            ch = np.einsum('ls,wsk->wlk', equal, X).argmax(-1); x = 100. * (ch[:, i] != ch[:, j]); H = np.array([r.permutation(n) < n // 2 for _ in range(1000)]); row['recorded'] = dict(average=float(x.mean()), other_half=held(x, H))
            for q in RATIOS:
                f, tilt = noisy(N, q); C = field(v, f, S); w, V = np.linalg.eigh(C); half = V * np.sqrt(np.maximum(w, 0)); e, right = rates(R, equal, C, lead, K, i, j); most = 1 / abs(additive(tilt, S, L, on) * on.sum(1, keepdims=True) - on).max(); at = lambda z: rates(R, additive(z * tilt, S, L, on), C, lead, K, i, j)[0]; z = best(lambda z: at(z).max(), -most, most); u = best(lambda z: at(z).mean(), -most, most)
                a = dict(equal=dict(average=float(e.mean()), worst=float(e.max()), accuracy=right), known=dict(worst=float(at(z).max()), tilt=float(z), average=float(at(u).mean()), tilt_average=float(u)), learned=[])
                for a_ in range(LEARN):
                    A = (r.standard_normal((s['train'], K, len(S))) @ half.T).transpose(0, 2, 1); A[:, :, 0] += lead; b, _ = T.learn(A, np.ones(len(A)), np.zeros(len(A), int), g, .35)
                    if a_ == 0: again, _ = T.learn(A[::-1].copy(), np.ones(len(A)), np.zeros(len(A), int), g, .35); assert abs(b - again).max() < 1e-5, 'the two calculations differ'      # the first set of every ratio twice, with the windows in reverse order
                    x, right = rates(R, additive(b, S, L, on), C, lead, K, i, j); a['learned'].append(dict(average=float(x.mean()), worst=float(x.max()), accuracy=right, towards_quiet=float(b[N // 2:].mean() - b[:N // 2].mean()), coefficients=b.tolist()))
                a['measured'] = measured(torch, cuda, half, equal, lead, K, n, i, j, SEED + 100 * list(SETS).index(d) + p); row['positions'][str(q)] = a
            if K == 4: row['candidates'] = correlated(torch, cuda, R, field(v, np.ones(N), S), lead, equal, on, i, j, p)
            rows.append(row); Z.say(f'灵敏度模拟：{d}，第 {p + 1} 人完成'); time.sleep(.05)
        out[d] = rows
    out['recorded differences between candidates'] = spread(R); out['example'] = example(torch); Z.save('sensitivity.json', out); report(out); Z.say('灵敏度模拟：算完')


def held(x, H):
    """Worst swap chosen in one half of the windows and measured in the other, both ways, mean over the halves H. x [windows, swaps]."""
    o = []
    for A in (H, ~H): f, r = A.astype(float) @ x, (~A).astype(float) @ x / (~A).sum(1, keepdims=True); k = abs(f - f.max(1, keepdims=True)) < 1e-9; o.append((r * k).sum(1) / k.sum(1))
    return float(np.mean(o))


def measured(torch, cuda, half, W, lead, K, n, i, j, seed):
    """What a recording with n windows would show under equal weights: average swap and worst swap in the other half of the windows, mean over made-up recordings."""
    out = []
    for size in (50, 40):                                                # twice, in portions of different size
        g = torch.Generator('cuda'); g.manual_seed(seed); z = torch.randn(TESTS, n, K, len(half), generator=g, device='cuda'); h = torch.rand(TESTS, HALVES, n, generator=g, device='cuda').argsort(-1) < n // 2; a, b = [], []; M = cuda(half).T @ cuda(W).T
        for q in range(0, TESTS, size):
            s = z[q:q + size] @ M; s[:, :, 0] += lead; c = s.argmax(2); x = (c[..., i] != c[..., j]).double(); a.append(x.mean((1, 2))); o = 0
            for A in (h[q:q + size], ~h[q:q + size]): A = A.double(); f = A @ x; k = (f == f.amax(2, keepdim=True)).double(); o = o + ((((1 - A) @ x) / (1 - A).sum(2, keepdim=True) * k).sum(2) / k.sum(2)).mean(1) / 2
            b.append(o)
        out.append((100 * torch.cat(a).mean().item(), 100 * torch.cat(b).mean().item()))
    assert np.allclose(*out, atol=1e-9), 'the two calculations differ'; time.sleep(.01); return dict(average=out[0][0], other_half=out[0][1])


def correlated(torch, cuda, R, C, lead, equal, on, i, j, p):
    """Unequal correlation of the noise of four candidates: target with rival 1, rival 2 with rival 3, others zero. The variance is rescaled so that the mean variance of a difference stays the same, as the formula would see it. Average and worst swap under equal weights by simulation and by the formula, and the worst swap under random weights."""
    w, V = np.linalg.eigh(C); half = V * np.sqrt(np.maximum(w, 0)); formula = rates(R, equal, C, lead, 4, i, j); W = [equal]
    for d in range(OTHER): u = on * np.random.default_rng([on.shape[1], d]).exponential(size=on.shape); W.append(u / u.sum(1, keepdims=True))
    M = (cuda(half).T @ cuda(np.stack(W)).transpose(1, 2)).float(); out = {}; I, J = cuda(i), cuda(j)
    for rho in RHO:
        A = np.array([[1, rho, 0, 0], [rho, 1, 0, 0], [0, 0, 1, rho], [0, 0, rho, 1]]) / (1 - rho / 3); root = cuda(np.linalg.cholesky(A)).float(); total = []
        for size in (20000, 16000):
            g = torch.Generator('cuda'); g.manual_seed(SEED + p); hit = torch.zeros(len(W), len(i), device='cuda'); right = 0; done = 0
            for _ in range(0, DRAWN, 40000):                             # the same windows for every correlation; portions of 40,000 are drawn and then divided in two ways
                z = torch.randn(40000, len(half), 4, generator=g, device='cuda', dtype=torch.float32) @ root.T
                for q in range(0, 40000, size):
                    s = torch.einsum('wsk,dsl->dwlk', z[q:q + size], M); s[..., 0] += lead; c = s.argmax(-1).to(torch.int8); hit += (c[:, :, I] != c[:, :, J]).sum(1); right += int((c[0] == 0).sum()); done += len(c[0])
            total.append((100 * hit.cpu().numpy() / done, 100 * right / done / on.shape[0])); time.sleep(.01)
        assert np.abs(total[0][0] - total[1][0]).max() < 2e-3, 'the two calculations differ'; h, a = total[0]      # single precision: a few of 400,000 windows may be decided by rounding
        out[str(rho)] = dict(equal=float(h[0].mean()), formula=float(formula[0].mean()), accuracy=a, formula_accuracy=formula[1], worst_equal=float(h[0].max()), worst_random=h[1:].max(1).tolist(), average_random=h[1:].mean(1).tolist())
    return out


def spread(R):
    """Motor imagery has four fixed classes: variance of the difference of every two class scores after removal of the class means, mean over subsets, as a share of the mean of the six, for every person."""
    out = []
    for F, y in R.people('motor imagery', 'all'): X = F - np.stack([F[y == c].mean(0) for c in range(4)])[y]; v = np.array([(X[..., a] - X[..., b]).var(0).mean() for a, b in itertools.combinations(range(4), 2)]); out.append((v / v.mean()).tolist())
    return out


def example(torch):
    """Three candidates, ten positions, nine in use, one-position subsets, only position noise; the third candidate trails by 0.2 and the first two are correlated. Largest change rate over swaps under equal weights and under a rule with negative weights on positions 1 to 4 and positive ones of the same size on the others."""
    L = list(itertools.combinations(range(10), 9)); sign = np.r_[-np.ones(4), np.ones(6)]; W = np.zeros((2, 10, 10))
    for a, l in enumerate(L): W[0, a, list(l)] = 1 / 9; W[1, a, list(l)] = sign[list(l)] / sign[list(l)].sum()
    i, j = np.triu_indices(10, 1); out = {}
    for rho in (0., .5, .8, .95, .99, .999):
        root = torch.as_tensor(np.linalg.cholesky(np.array([[1, rho, 0], [rho, 1, 0], [0, 0, 1.]])), device='cuda').float(); g = torch.Generator('cuda'); g.manual_seed(SEED); hit = torch.zeros(2, len(i), device='cuda'); M = torch.as_tensor(W, device='cuda').float(); n = 0
        for _ in range(100): z = torch.randn(200000, 10, 3, generator=g, device='cuda', dtype=torch.float32) @ root.T; s = torch.einsum('wsk,dls->dwlk', z, M); s[..., 2] -= .2; c = s.argmax(-1); hit += (c[:, :, i] != c[:, :, j]).sum(1); n += 200000
        out[str(rho)] = (100 * hit.amax(1) / n).tolist(); time.sleep(.02)
    return out


def report(X):
    mean = lambda f, P: float(np.mean([f(p) for p in P])); summary = {}
    for d in SETS:
        P = X[d]; u = summary[d] = dict(recorded=dict(average=mean(lambda p: p['recorded']['average'], P), gap=mean(lambda p: p['recorded']['other_half'] - p['recorded']['average'], P)), positions={}); print(f'\n{d}: recorded average {u["recorded"]["average"]:.2f}, worst swap in the other half {u["recorded"]["gap"]:.2f} above it')
        for q in map(str, RATIOS):
            a = lambda p: p['positions'][q]; l = lambda p, f: np.mean([x[f] for x in a(p)['learned']]); w = Z.point([l(p, 'worst') - a(p)['equal']['worst'] for p in P]); u['positions'][q] = dict(average=mean(lambda p: a(p)['equal']['average'], P), worst=mean(lambda p: a(p)['equal']['worst'], P), measured_gap=mean(lambda p: a(p)['measured']['other_half'] - a(p)['measured']['average'], P), learned_worst=w, learned_average=Z.point([l(p, 'average') - a(p)['equal']['average'] for p in P]), learned_accuracy=Z.point([l(p, 'accuracy') - a(p)['equal']['accuracy'] for p in P]), known_worst=Z.point([a(p)['known']['worst'] - a(p)['equal']['worst'] for p in P]), known_average=Z.point([a(p)['known']['average'] - a(p)['equal']['average'] for p in P]))
            f = lambda r: '%+.2f [%+.2f, %+.2f]' % (r['mean'], r['lo'], r['hi']); r = u['positions'][q]; print(f'  noise {q}: average {r["average"]:.2f}, worst {r["worst"]:.2f}, measured gap {r["measured_gap"]:.2f} | learned minus equal: worst {f(r["learned_worst"])}, average {f(r["learned_average"])}, accuracy {f(r["learned_accuracy"])} | best tilt: worst {f(r["known_worst"])}, average {f(r["known_average"])}')
        cross = lambda y, goal: next((float(np.interp(0, [a - goal, b - goal][::1 if a < b else -1], [RATIOS[k], RATIOS[k + 1]][::1 if a < b else -1])) for k, (a, b) in enumerate(zip(y, y[1:])) if (a - goal) * (b - goal) <= 0), None)
        y = [u['positions'][str(q)] for q in RATIOS]; u['ratio of the recorded gap'] = cross([r['measured_gap'] for r in y], u['recorded']['gap']); u['learned better in the worst swap from'] = cross([r['learned_worst']['mean'] for r in y], 0.); u['learned clearly better from'] = next((q for q, r in zip(RATIOS, y) if r['learned_worst']['hi'] < 0), None); print('  ratio of the recorded gap', u['ratio of the recorded gap'], '| learned weights better in the worst swap from', u['learned better in the worst swap from'], ', clearly from', u['learned clearly better from'])
        if 'candidates' in P[0]:
            u['candidates'] = {}
            for q in map(str, RHO): c = lambda p: p['candidates'][q]; r = u['candidates'][q] = dict(simulated=mean(lambda p: c(p)['equal'], P), formula=mean(lambda p: c(p)['formula'], P), error=Z.point([c(p)['formula'] - c(p)['equal'] for p in P]), largest=float(max(abs(c(p)['formula'] - c(p)['equal']) for p in P)), random_minus_equal_worst=Z.point([np.mean(c(p)['worst_random']) - c(p)['worst_equal'] for p in P]), least=float(min(min(c(p)['worst_random']) - c(p)['worst_equal'] for p in P)), accuracy_error=Z.point([c(p)['formula_accuracy'] - c(p)['accuracy'] for p in P])); print(f'  candidates {q}: simulated {r["simulated"]:.2f}, formula {r["formula"]:.2f}, error {f(r["error"])}, largest {r["largest"]:.2f} | random minus equal, worst swap {f(r["random_minus_equal_worst"])}, least {r["least"]:.2f}')
    if 'recorded differences between candidates' in X: v = np.array(X['recorded differences between candidates']); print('\nmotor imagery, variance of the differences between classes as a share of their mean: smallest %.2f, largest %.2f; means over people' % (v.min(1).mean(), v.max(1).mean()), v.mean(0).round(2)); summary['class differences'] = dict(smallest=float(v.min(1).mean()), largest=float(v.max(1).mean()), pairs=v.mean(0).tolist())
    if 'example' in X: print('example (equal, signs):', X['example'])
    Z.save('sensitivity_summary.json', summary)


if __name__ == '__main__': dict(run=run, report=lambda: report(json.loads((Z.OUT / 'sensitivity.json').read_text())))[sys.argv[1]]()
