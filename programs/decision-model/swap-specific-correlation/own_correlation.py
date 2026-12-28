"""How bad is each person's worst swap according to article equation (4), if it gets the recorded score agreement of that swap? Equal weights only. See protocol.zh-CN.md.

python -I -B own_correlation.py run       -> people.json (on the GPU, everything twice)
python -I -B own_correlation.py report    -> results.json and a table on the screen
Runs on ys, one process. EXPERIMENTS: folder of the earlier experiments; OUT: results; STATUS: file for progress lines; FAKE=1: EXPERIMENTS holds made-up scores; FEW=n: only the first n people."""
import os, sys, json, time, hashlib, importlib.util
import numpy as np
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.stats import t as student, multivariate_normal

HERE = Path(__file__).resolve().parent
E, OUT, FAKE, FEW = Path(os.environ.get('EXPERIMENTS', HERE.parent)), Path(os.environ.get('OUT', HERE)), bool(os.environ.get('FAKE')), int(os.environ.get('FEW', 99))
KNOWN = {'2026-12-25-worst-swap-model/worst_swap.py': 'eb0815e4e8ba29e9f44dd455f6eefd5ba3836d1cfc25edffc29027c6e6a73083', '2026-12-25-worst-swap-model/expected.json': '84ae190a0025e20d27078d46293783e68df9f937957e88b1f5f637599a476c6e'}
MAIN = ('four-talker, original', 'motor imagery, all', 'two-talker, own'); LIMIT, HALVES = 1.5, 1000      # percentage points; random halves of the paper
VALUES = ('recorded, worst swap', 'formula, worst swap', 'recorded, all swaps', 'formula, all swaps')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def earlier(name): f = E / name; assert sha(f) == KNOWN[name], f'{name} differs from the known one'; return f


def say(text):
    print(text, flush=True)
    if os.environ.get('STATUS'):
        with open(os.environ['STATUS'], 'a') as h: h.write(time.strftime('%H:%M:%S ') + '最坏换位的水平：' + text + '\n')


def curve(K):
    """Article equation (4) in % on a fine grid of s = sqrt(1 - rho) from 0 to 1.4: 1 - K E[Phi2(U, V; rho)^(K - 1)], by Gauss-Hermite quadrature and a spline."""
    s = np.linspace(0, 1.4, 20001)
    if K == 2: return 100 * np.arccos(np.clip(1 - s ** 2, -1, 1)) / np.pi
    t, w = np.polynomial.hermite_e.hermegauss(64); w = w / w.sum(); U, V = np.meshgrid(t, t, indexing='ij'); g = np.linspace(.02, 1.4, 140); q = [0.]
    for r in 1 - g ** 2: q.append(100 * (1 - K * (w[:, None] * w * multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf(np.stack([U, r * U + np.sqrt(1 - r * r) * V], -1)) ** (K - 1)).sum()))
    return CubicSpline(np.r_[0, g], q)(s)


def formula(torch, table, rho): s = (1 - rho).clamp(min=0).sqrt() / 1.4 * (len(table) - 1); assert float(s.max()) < len(table) - 1, 'agreement below the grid'; k = s.floor().long(); return table[k] + (s - k) * (table[k + 1] - table[k])


def levels(torch, X, A, i, j, table):
    """X [windows, layouts, candidates]: scores of the layouts. A [halves, windows]: 1 for the windows of the first half. For every half the four VALUES in %, mean of both directions: the worst swap is chosen in one part (ties averaged), and its recorded rate and its score agreement come from the other part."""
    c = X.argmax(2); x = (c[:, i] != c[:, j]).double(); X = X - X.mean(2, keepdim=True); P = (X[:, i] * X[:, j]).sum(2); Z = (X ** 2).sum(2); out = 0
    for a, b in ((A, 1 - A), (1 - A, A)):
        f = a @ x; k = (f == f.amax(1, keepdim=True)).double(); k = k / k.sum(1, keepdim=True); g = 100 * (b @ x) / b.sum(1, keepdim=True); z = b @ Z; q = formula(torch, table, (b @ P) / (z[:, i] * z[:, j]).sqrt()); out = out + torch.stack(((g * k).sum(1), (q * k).sum(1), g.mean(1), q.mean(1)), 1) / 2
    return out


def run():
    import torch
    torch.set_default_dtype(torch.float64); cuda = lambda x: torch.as_tensor(np.ascontiguousarray(x), device='cuda'); s = importlib.util.spec_from_file_location('worst_swap', earlier('2026-12-25-worst-swap-model/worst_swap.py')); W = importlib.util.module_from_spec(s); s.loader.exec_module(W); Q = W.module(W.SENSITIVITY); known = None if FAKE else json.loads(earlier('2026-12-25-worst-swap-model/expected.json').read_text()); tables = {K: cuda(curve(K)) for K in (2, 4)}; out = {}
    for name, (N, m) in W.SETS.items():
        S, L, on, i, j = Q.geometry(N, m); w, i, j = cuda(on / on.sum(1, keepdims=True)), cuda(i), cuda(j); rows = []
        for p, (F, *_) in enumerate(W.people(name, Q, S, L, on)[:FEW]):
            n, K = len(F), F.shape[2]; g = np.random.default_rng([2026122301, p]); A = np.array([g.permutation(n) < n // 2 for _ in range(HALVES)], float); X = torch.einsum('ls,nsk->nlk', w, cuda(F)); u = []
            for order, size in ((np.arange(n), 250), (np.arange(n)[::-1].copy(), 200)): o = cuda(order); a = cuda(A[:, order]); u.append(torch.cat([levels(torch, X[o], a[q:q + size], i, j, tables[K]) for q in range(0, HALVES, size)]).cpu().numpy())
            assert np.abs(u[0] - u[1]).max() < 1e-9, 'the two calculations differ'; v = u[0].mean(0); c = X.argmax(2); Y = X - X.mean(2, keepdim=True); z = (Y ** 2).sum((0, 2)); whole = [float(100 * (c[:, i] != c[:, j]).double().mean()), float(formula(torch, tables[K], (Y[:, i] * Y[:, j]).sum((0, 2)) / (z[i] * z[j]).sqrt()).mean())]
            if known: r = known[name][p]['recorded']['equal']; assert known[name][p]['windows'] == n and abs(v[0] - r['worst swap, other windows']) < 1e-9 and abs(whole[0] - r['average swap']) < 1e-9, 'the recorded values of the paper are not reproduced'
            rows.append(dict(person=p + 1, windows=n, **dict(zip(VALUES, map(float, v))), whole=dict(recorded=whole[0], formula=whole[1]))); time.sleep(.02)
        out[name] = rows; (OUT / 'people.json').write_text(json.dumps(out, indent=1)); say(f'{name}，{len(rows)} 人算完')
    say('全部算完')


def report():
    X = json.loads((OUT / 'people.json').read_text()); out = {}
    print('%-24s %6s %9s %9s %24s %9s %9s %14s' % ('held-out windows, in %', 'people', 'recorded', 'formula', 'formula - recorded', 'all, rec.', 'all, form.', 'gap explained'))
    for name, rows in X.items():
        v = np.array([[r[k] for k in VALUES] for r in rows]); m = v.mean(0); e = v[:, 1] - v[:, 0]; h = student.ppf(.975, len(e) - 1) * e.std(ddof=1) / len(e) ** .5; gap = [m[0] - m[2], m[1] - m[3]]
        out[name] = dict(people=len(rows), main=name in MAIN, **dict(zip(VALUES, m.tolist())), error=[float(e.mean()), float(e.mean() - h), float(e.mean() + h)], mean_absolute=float(np.abs(e).mean()), recorded_gap=float(gap[0]), formula_gap=float(gap[1]), share=float(gap[1] / gap[0]), within=bool(abs(e.mean()) <= LIMIT))
        r = out[name]; print('%-24s %6d %9.2f %9.2f %+8.2f [%+.2f, %+.2f] %9.2f %9.2f %6.2f of %.2f%s' % (name, len(rows), m[0], m[1], *r['error'], m[2], m[3], gap[1], gap[0], '' if r['within'] else '  beyond the limit'))
    main = [out[k] for k in MAIN if k in out]; verdict = 'all three main analyses within the limit' if all(r['within'] for r in main) else 'beyond the limit: ' + ', '.join(k for k in MAIN if k in out and not out[k]['within']); out['verdict'] = dict(main=verdict, less_than_half=[k for k in MAIN if k in out and out[k]['share'] < .5], others_beyond=[k for k, r in out.items() if k not in MAIN and not r['within']]); print(out['verdict']); (OUT / 'results.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    assert FAKE or all(sha(HERE / f) == h for f, h in json.loads((HERE / 'lock.json').read_text())['sha256'].items()), 'not the locked files'
    dict(run=run, report=report)[sys.argv[1]]()
