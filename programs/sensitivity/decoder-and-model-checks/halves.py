"""Part C. The worst swap measured in other windows, with halves that never split a recording. See protocol.zh-CN.md.
So far the worst swap was chosen in a random half of the windows and measured in the other half. For two talkers ten windows in a row come from one recording, so windows of both halves could share slow noise. Here whole recordings go to one half.

python -I -B halves.py run       choices from the stored scores, on the GPU, computed twice -> halves.npz
python -I -B halves.py results   -> halves.json"""
import os, sys, json, time, itertools
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared as Z

LEARNED = '2026-12-23-learned-weights-worst-swap'


def groups(r):
    """All ways to give half of the recordings (rounded down) to the first half [ways, windows]. r: recording of every window. Every way is used in both directions."""
    u = np.unique(r); return np.array([np.isin(r, a) for a in itertools.combinations(u, len(u) // 2)])


def random_halves(n, p): g = np.random.default_rng([2026122301, p - 1]); return np.array([g.permutation(n) < n // 2 for _ in range(1000)])      # those of the paper


def worst(F, N, m, halves):
    """Changed choices in % of the windows when two of m pairs are replaced by two spares: mean over swaps; largest over swaps; for every set of halves the swap that is worst in one half, measured in the other. [measures, 41]: equal weights, then the 40 draws of random weights of the paper (new for every layout)."""
    import torch
    L, S = (list(itertools.combinations(range(N), q)) for q in (m, 4)); on = np.array([[set(s) <= set(l) for s in S] for l in L]); i, j = np.array([(a, b) for a, b in itertools.combinations(range(len(L)), 2) if len(set(L[a]) & set(L[b])) == m - 2]).T
    W = np.array([on * 1.] + [on * np.random.default_rng([N, d]).exponential(size=on.shape) for d in range(40)]); W /= W.sum(2, keepdims=True); out = []; cuda = lambda x: torch.as_tensor(np.ascontiguousarray(x), device='cuda', dtype=torch.float64)
    for way in (1, -1):
        s = torch.einsum('dls,tsk->dtlk', cuda(W[:, ::way]), cuda(F)); top = s.topk(2, -1); assert float((top.values[..., 0] - top.values[..., 1]).min()) > 1e-12, 'tie'; c = top.indices[..., 0]; c = c.flip(2) if way < 0 else c; x = (c[:, :, i] != c[:, :, j]).double(); r = [x.mean((1, 2)), x.mean(1).amax(1)]
        for A in halves.values():
            h = torch.zeros(41, device='cuda', dtype=torch.float64)
            for a in (A, ~A)[::way]: a = cuda(a); n = a @ x; k = (n == n.amax(2, keepdim=True)).double(); b = 1 - a; h += (((b @ x) / b.sum(1)[:, None] * k).sum(2) / k.sum(2)).mean(1) / 2
            r.append(h)
        out.append(100 * torch.stack(r).cpu().numpy()); time.sleep(.01)
    assert np.abs(out[0] - out[1]).max() < 1e-9, 'the two calculations differ'; return out[0]


def data():
    """Name: pairs, pairs in use, and for every person scores [windows, subsets, candidates] and the recording of every window."""
    z = np.load(Z.earlier('2026-12-23-new-listeners/scores.npz') if not Z.FAKE else Z.DATA / 'oldenburg.npz'); out = {'Oldenburg': (8, 6, [])}
    for p in np.unique(z['person']):
        a = z['person'] == p; g = z['good'][a]; F = z['Oldenburg'][a][g]
        if len(F) >= 20: out['Oldenburg'][2].append((F, np.repeat(np.flatnonzero(a), 10).reshape(g.shape)[g]))
    t = np.load(Z.DATA / 'two_scores.npz'); q = [a for a, c in enumerate(c for m in range(4, 9) for c in itertools.combinations(range(9), m)) if len(c) == 4]
    for v in ('own', 'shared'): s = t[v][q][:, :, :, :, 0].astype(float).transpose(1, 2, 3, 0, 4); out[f'two-talker, {v}'] = 9, 7, [(s[p].reshape(60, 126, 2), np.repeat(np.arange(6), 10)) for p in range(15)]
    s = np.load(Z.DATA / 'mi_scores.npz'); out['motor imagery, all'] = 10, 8, [(s[f'all_{p}_day2'][:, :210].astype(float), np.arange(len(s[f'all_{p}_day2'])) // 48) for p in range(1, 10)]; return out      # six runs of 48 trials: one window per trial, but neighbours could share slow drifts


def learned(D):
    """Two talkers: the same for the learned weights of the first test (first limit) and for equal weights [people, 2: learned, equal]."""
    os.environ.setdefault('MI', str(Z.DATA / 'mi_scores.npz')); T = Z.module(f'{LEARNED}/run.py'); g = T.GEO['two-talker']; W = np.load(Z.earlier(f'{LEARNED}/weights.npz')); out = {}
    for v in ('own', 'shared'):
        for name in ('random', 'recordings'):
            X = []
            for p, (F, r) in enumerate(D[f'two-talker, {v}'][2]):
                n = len(F); q = np.random.default_rng([T.SEED, p]); H = np.array([q.permutation(n) < n // 2 for _ in range(T.HALVES)]) if name == 'random' else groups(r); e = T.choices(F, np.zeros(9), g); c = np.concatenate([T.choices(F[r == u], W[v][6 * p + u, 0], g) for u in range(6)]); X.append([T.worst((x[:, g.i] != x[:, g.j]) * 1., H) for x in (c, e)])
            out[f'learned, {v}, {name}'] = np.array(X)
    return out


def run():
    D = data(); out = {}
    for name, (N, m, P) in D.items(): out[name] = np.array([worst(F, N, m, dict(random=random_halves(len(F), p), recordings=groups(r))) for p, (F, r) in enumerate(P, 1)]); Z.say(f'按录音分半：{name} 算完')
    out |= learned(D); np.savez_compressed(Z.OUT / 'halves.npz', **out); Z.say('按录音分半：算完')


def results():
    M = Z.module('2026-12-23-new-listeners/listeners.py'); X = dict(np.load(Z.OUT / 'halves.npz')); old = np.load(Z.earlier('2026-12-23-new-listeners/swaps.npz')); S = {}; diff = lambda x, i: x[:, i, 0] - x[:, i, 1:].mean(1)
    if not Z.FAKE: S['stored values come back'] = float(np.abs(X['Oldenburg'][:, :3] - old['Oldenburg']).max()); assert S['stored values come back'] < 1e-9
    for name, x in X.items():
        if name.startswith('learned'): S[name] = dict(difference=Z.point(x[:, 0] - x[:, 1]), learned=float(x[:, 0].mean()), equal=float(x[:, 1].mean())); continue
        S[name] = {q: dict(equal=float(x[:, i, 0].mean()), random=float(x[:, i, 1:].mean()), difference=Z.point(diff(x, i))) for i, q in enumerate(('all swaps', 'worst swap', 'other half, random', 'other half, recordings'))}; S[name]['above the average swap'] = {q: float((x[:, i, 0] - x[:, 0, 0]).mean()) for q, i in (('random', 2), ('recordings', 3))}
    if not Z.FAKE:                                                       # the first primary contrast of the sixth test; every window of Peking is a recording by itself
        for q, i in (('random', 2), ('recordings', 3)): S[f'sixth test, halves by {q}'] = M.between([diff(old['Peking'], 2), diff(X['Oldenburg'], i)])
        T = Z.module(f'{LEARNED}/run.py'); import csv; r = [q for q in csv.DictReader(open(Z.earlier(f'{LEARNED}/people.csv'))) if q['rule'] == 'learned']
        for i, (a, b) in enumerate((('all', 'own'), ('clean', 'shared'))):
            mi = np.array([float(q['learned_changed_worst']) - float(q['equal_changed_worst']) for q in r if q['dataset'] == 'motor imagery' and q['version'] == a]); stored = np.array([float(q['learned_changed_worst']) - float(q['equal_changed_worst']) for q in r if q['dataset'] == 'two-talker' and q['version'] == b]); assert len(mi) == 9 and np.abs(stored - np.subtract(*X[f'learned, {b}, random'].T)).max() < 1e-6
            for name in ('random', 'recordings'): m, h, d, p = T.combined([mi[:, None], np.subtract(*X[f'learned, {b}, {name}'].T)[:, None]]); S[f'first test, {("first", "second")[i]} analysis, halves by {name}'] = dict(mean=float(m[0]), lo=float(m[0] - h[0]), hi=float(m[0] + h[0]), p=float(p[0]))
    Z.save('halves.json', S); print(json.dumps(S, indent=1)); Z.say('按录音分半：统计完成')


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'run': Z.locked()
    dict(run=run, results=results)[what]()
