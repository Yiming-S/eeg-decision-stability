"""Fewer changed choices from published failure rates, or from knowing which pairs are spares? See protocol.zh-CN.md.
Stages: predict (before the lock: values expected from equal-weight scores alone, predictions.json), analyse (people.csv, failures.csv, results.json).
OUT: results; WORKERS: processes; FAKE=1 with FOUR, TWO, MI: made-up scores in the format of the stored files, never the stored files."""
import os, sys, csv, json, hashlib, itertools, numpy as np
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
from scipy.special import ndtr, owens_t
from scipy.stats import t as student
D = Path(__file__).resolve().parent; E = D.parent; OUT = Path(os.environ.get('OUT', D)); FAKE = bool(os.environ.get('FAKE')); WORKERS = int(os.environ.get('WORKERS', 8))
STORED = {'FOUR': E / '2026-12-22-bci2a-decision-stability' / 'nemar_control.npz', 'TWO': E / '2026-12-22-earsaad-formula-test' / 'scores.npz', 'MI': E / '2026-12-22-bci2a-decision-stability' / 'scores.npz'}; FILE = {q: Path(os.environ.get(q, p)) for q, p in STORED.items()}
SHA = {'FOUR': '5fd5a9cd8074ea1b225fae4475d1e69b9a0391c060b076b49829e60ff1fda3a2', 'TWO': 'eb9bc48d34fe4b9ab57b5273abff94e0658fb99cdb060514baf7898ad0be00e8', 'MI': '0974b2d4e9866985ae4fb8a9ba086fb962f589997fc3706239ccea9de2e21fbb'}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inputs(): assert all(FILE[q].resolve() != STORED[q].resolve() for q in FILE) if FAKE else all(FILE[q] == STORED[q] and sha(FILE[q]) == SHA[q] for q in FILE), 'made-up data must not touch the stored scores; stored scores must be the locked ones'
k, d = 4, 2; HALVES, DRAWS, FLIPS, SEED = 1000, 200, 200000, 2026122302                     # pairs per subset, pairs replaced; random halves of the windows, random assignments of the published shares to positions, sign flips
SHARE = np.array([.70, .65, .65, .50, .60, .60, .65, .35, .30, .40])                       # share of the night with a usable signal, pairs 1, 2, 3, 4, 4a, 4b, 5, 6, 7, 8: Sterr et al. 2018, Fig. 2, mean of both ears (4a, 4b left ear only)
APART = np.array([.7 * .7, .6 * .7, .6 * .7, .5 * .5, .6 * .6, .6 * .6, .5 * .8, .2 * .5, .2 * .4, .4 * .4])  # both contacts of a pair usable if the two ears fail independently: product of the two ears
VERSIONS = {'four-talker': ('original', 'refit'), 'two-talker': ('own', 'shared'), 'motor imagery': ('all', 'clean')}; SIZE = {'four-talker': (10, 8), 'two-talker': (9, 7), 'motor imagery': (10, 8)}; MAIN = ('four-talker', 'two-talker')  # first version is the primary one
NAME = ('1', '2', '3', '4', '4a', '4b', '5', '6', '7', '8')                                 # contact pairs in the order of the positions
SPARE = {'spares half': .5, 'spares x0.75': .75, 'spares x0.25': .25, 'spares ignored': 0.}; TRUST = ('reliability', 'reliability, ears apart')               # weights by usable share: mean of both ears, or product of both ears
SMALL = .5                                                                                  # rule 5: difference between the two uneven weights, in percentage points of changed choices, that is too small to matter

# ---------- layouts, weights, failures ----------
def geometry(N, m):
    S = list(itertools.combinations(range(N), k)); P = list(itertools.combinations(range(N), m)); has = np.array([[a in l for a in range(N)] for l in P]); H = np.array([[a in s for a in range(N)] for s in S])
    return SimpleNamespace(N=N, m=m, S=S, P=P, at={l: q for q, l in enumerate(P)}, has=has, H=H, A=np.array([[set(s) <= set(l) for s in S] for l in P]), O=(H * 1) @ (H.T * 1))
GEO = {q: geometry(*v) for q, v in SIZE.items()}
def weights(l, V, g): w = g.A[l] * np.where(g.H, np.asarray(V, float)[:, None], 1.).prod(-1); return w / w.sum(1, keepdims=True)   # layouts l [c], value of every pair V [c, N]; the weight of a subset is the product of the values of its four pairs, scaled to sum to one in the layout
def failures(starts, u, g):              # every way in which two active pairs of a start can fail; the two spares take over. Each pair fails independently with probability 1 - u, given that exactly two do (u None: all ways alike); starts alike
    a, b, p = [], [], []
    for l in starts:
        c = list(itertools.combinations(g.P[l], d)); o = np.array([1. if u is None else np.prod([(1 - u[q]) / u[q] for q in z]) for z in c]); a += [l] * len(c); b += [g.at[tuple(q for q in range(g.N) if q not in z)] for z in c]; p += list(o / o.sum() / len(starts))
    return np.array(a), np.array(b), np.array(p)
def rule(name, a, b, u, g):              # weights before and after: equal; usable shares; spares of the start counted less
    if name == 'equal': V = np.ones((len(a), g.N))
    elif name in TRUST: V = np.tile(APART[:g.N] if name.endswith('apart') else u, (len(a), 1))
    else: V = np.where(g.has[a], 1., SPARE[name])
    return weights(a, V, g), weights(b, V, g)
def best(u, g): return g.at[tuple(sorted(np.argsort(-u, kind='stable')[:g.m].tolist()))]    # start with the most reliable pairs

# ---------- scores ----------
def people(data, v):                     # scores [windows, subsets, candidates] and target of every person
    i = VERSIONS[data].index(v)
    if data == 'four-talker': z = np.load(FILE['FOUR']); t = np.nonzero(z['ok'][i])[0]; return [(z['F'][i][t[t // 40 == p]].astype(float), np.zeros((t // 40 == p).sum(), int)) for p in range(16)]
    if data == 'motor imagery': z = np.load(FILE['MI']); return [(z[f'{v}_{p}_day2'][:, :210].astype(float), z[f'{v}_{p}_day2_y'].astype(int)) for p in range(1, 10)]
    q = [a for a, c in enumerate(c for m in range(4, 9) for c in itertools.combinations(range(9), m)) if len(c) == 4]; z = np.load(FILE['TWO'])[v][q][:, :, :, :, 0].astype(float).reshape(126, 15, 60, 2); return [(z[:, p].transpose(1, 0, 2), np.zeros(60, int)) for p in range(15)]
def choose(F, W): s = np.tensordot(W, F, (1, 1)); q = np.sort(s, -1); assert (q[..., -1] - q[..., -2]).min() > 1e-12, 'tie'; return s.argmax(-1)      # choices [weightings, windows]

# ---------- measures ----------
def measure(F, y, W, p):
    a, b = (choose(F, w) for w in W); o, q = a == y, b == y; ch = a != b; return dict(changed=100 * p @ ch.mean(1), before=100 * p @ o.mean(1), after=100 * p @ q.mean(1), lost=100 * (p @ (o & ~q).mean(1)) / (p @ o.mean(1))), ch
def worst(ch, H):                        # choose the swap with most changed choices in one half of the windows (ties averaged), measure it in the other, both directions, mean over the splits H [splits, windows]
    o = []
    for A in (H, ~H): f, r = A.astype(float) @ ch.T, (~A).astype(float) @ ch.T / (~A).sum(1, keepdims=True); q = f == f.max(1, keepdims=True); o.append((r * q).sum(1) / q.sum(1))
    return 100 * np.mean(o)
def extra(W, a, b, g): h = [w @ g.H / k for w in W]; return ((h[0] * (g.has[a] & ~g.has[b])).sum(1) + (h[1] * (g.has[b] & ~g.has[a])).sum(1)) / 2 - d / g.m   # extra weight on the replaced pairs, mean of the pairs that leave and those that arrive
def fifth(x):                            # share with which each swap belongs to the fifth with the most extra weight; swaps within 1e-9 of the border share the places that are left
    n = len(x) / 5; c = np.sort(x)[::-1][int(np.ceil(n)) - 1]; up, tie = x > c + 1e-9, abs(x - c) <= 1e-9; return up + tie * (n - up.sum()) / tie.sum()
def plan(data):                          # situations: start, new layout, probability; rules compared in each
    g = GEO[data]; u = SHARE[:g.N]; every = range(len(g.P)); Q = {'any start': (failures(every, None, g), ('equal', *SPARE, 'reliability'))}
    return g, u, Q if data == 'motor imagery' else {'known rates': (failures([best(u, g)], u, g), ('equal', 'reliability', 'spares half')), 'known rates, ears apart': (failures([best(u, g)], APART[:g.N], g), ('equal', 'reliability, ears apart', 'spares half', 'spares x0.25')), **Q, 'any start, known rates': (failures(every, u, g), ('equal', 'reliability', 'spares half'))}
def person(z):
    data, v, i, (F, y) = z; g, u, Q = plan(data); r = np.random.default_rng([SEED, i]); H = np.array([r.permutation(len(F)) < len(F) // 2 for _ in range(HALVES)]); rows, fails = [], []
    for s, ((a, b, p), names) in Q.items():
        for name in names:
            if data == 'motor imagery' and name in TRUST: continue                          # no published shares for these positions
            W = rule(name, a, b, u, g); o, ch = measure(F, y, W, p); rows.append(dict(dataset=data, version=v, person=i + 1, situation=s, rule=name, **o, worst=worst(ch, H) if s != 'any start, known rates' else ''))
            if s == 'any start' and data in MAIN and name in ('equal', 'reliability'): x = fifth(extra(rule('reliability', a, b, u, g), a, b, g)); rows[-1]['changed_trusted'] = 100 * x @ ch.mean(1) / x.sum()   # the fifth of the swaps that replaces the most trusted pairs
            if s == 'known rates' and name in ('equal', 'reliability', 'spares half'): fails += [dict(dataset=data, version=v, person=i + 1, pairs='+'.join(NAME[q] for q in g.P[l] if q not in g.P[n]), probability=e, rule=name, changed=100 * f) for l, n, e, f in zip(a, b, p, ch.mean(1))]
    if data in MAIN:                     # the published shares given to the positions at random: every draw has its own start and failure odds
        r = np.random.default_rng([SEED, g.N]); T = {n: [] for n in ('equal', 'reliability', 'spares half')}
        for _ in range(DRAWS): w = r.permutation(u); a, b, p = failures([best(w, g)], w, g); [T[n].append(measure(F, y, rule(n, a, b, w, g), p)[0]) for n in T]
        rows += [dict(dataset=data, version=v, person=i + 1, situation='random assignment', rule=n, **{q: np.mean([o[q] for o in T[n]]) for q in T[n][0]}, worst='') for n in T]
    return rows, fails

# ---------- values expected from the model of Theorem 2, equal-weight scores only ----------
NODE, NW = np.polynomial.hermite_e.hermegauss(24); NW = NW / NW.sum()
def variances(F, y, g):                  # covariance of the scores of two subsets by the number of pairs they share, after removal of the target's mean lead
    n, _, K = F.shape; t = F[np.arange(n), :, y]; lead = (t - (F.sum(2) - t) / (K - 1)).mean(); M = np.full((n, 1, K), -lead / K); M[np.arange(n), 0, y] += lead; X = (F - F.mean(2, keepdims=True) - M).transpose(1, 0, 2).reshape(len(g.S), -1) / np.sqrt(n * (K - 1)); C = X @ X.T; return np.array([C[g.O == h].mean() for h in range(k + 1)])[g.O], lead
def model(C, lead, W, p, K):             # the target leads every rival by the same mean; numerical integration over the target's scores before and after
    s = [np.sqrt(((w @ C) * w).sum(1)) for w in W]; r = np.clip(((W[0] @ C) * W[1]).sum(1) / s[0] / s[1], -1 + 1e-9, 1 - 1e-9)[:, None, None]; c = np.sqrt(1 - r * r); A, B = (lead / q[:, None, None] for q in s); U, Z = np.meshgrid(NODE, NODE, indexing='ij'); V = r * U + c * Z
    def both(h, q): h, q = (np.where(z == 0, 1e-200, z) for z in np.broadcast_arrays(h, q)); return (ndtr(h) + ndtr(q) - ((h > 0) != (q > 0))) / 2 - owens_t(h, (q - r * h) / (h * c)) - owens_t(q, (h - r * q) / (q * c))
    I = lambda f: np.einsum('a,sab,b->s', NW, f, NW); win = I(both(U + A, V + B) ** (K - 1)); riv = (K - 1) * I(both(U - A, V - B) * both(U, V) ** (K - 2)); hit = [(ndtr(NODE[:, None] + lead / q) ** (K - 1) * NW[:, None]).sum(0) for q in s]; ch = 1 - win - riv
    return dict(changed=100 * p @ ch, before=100 * p @ hit[0], after=100 * p @ hit[1], lost=100 * (p @ (hit[0] - win)) / (p @ hit[0])), ch
def expected(z):
    data, v, i, (F, y) = z; g, u, Q = plan(data); C, lead = variances(F, y, g); K = F.shape[2]; rows = []
    for s, ((a, b, p), names) in Q.items():
        for name in names:
            if data == 'motor imagery' and name in TRUST: continue
            one = s == 'any start' and name not in TRUST; q = (a[:1], b[:1], np.ones(1)) if one else (a, b, p); W = rule(name, *q[:2], u, g); o, ch = model(C, lead, W, q[2], K); rows.append(dict(dataset=data, version=v, person=i + 1, situation=s, rule=name, **o))   # the model treats positions alike, so one swap stands for all unless the weights tell positions apart
            if s == 'any start' and data in MAIN and name in ('equal', 'reliability'): x = fifth(extra(rule('reliability', a, b, u, g), a, b, g)); rows[-1]['changed_trusted'] = 100 * (ch[0] if one else x @ ch / x.sum())
    return rows

# ---------- statistics ----------
def point(x): x = np.array(x, float); h = student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), below=int((x < 0).sum()), people=len(x))
def combined(groups):                    # one array of personal differences per dataset; the two dataset means count alike (Welch)
    n = len(groups); a = np.array([M.var(ddof=1) / len(M) / n ** 2 for M in groups]); mean = float(np.mean([M.mean() for M in groups])); se = a.sum() ** .5; df = a.sum() ** 2 / sum(v ** 2 / (len(M) - 1) for v, M in zip(a, groups)); h = student.ppf(.975, df) * se; return dict(mean=mean, lo=float(mean - h), hi=float(mean + h), df=float(df), p=float(2 * student.sf(abs(mean) / se, df)), datasets=[point(M) for M in groups])
def primary(C):                          # Holm correction over the primary contrasts; verdicts as in the protocol
    o = sorted(C, key=lambda q: C[q]['p']); last = 0
    for i, q in enumerate(o): last = C[q]['p_holm'] = max(last, min(1., C[q]['p'] * (len(o) - i))); M = [z['mean'] for z in C[q]['datasets']]; C[q]['verdict'] = 'not separated' if last >= .05 else 'datasets disagree' if min(M) < 0 < max(M) else 'fewer' if C[q]['mean'] < 0 else 'more'; C[q]['fewer_in_both'] = C[q]['verdict'] == 'fewer' and all(z['hi'] < 0 for z in C[q]['datasets'])
    return C
def flips(groups): r = np.random.default_rng(SEED); t = abs(np.mean([M.mean() for M in groups])); return float((1 + sum((abs(sum(r.choice([-1., 1.], (FLIPS // 20, len(M))) @ M / len(M) for M in groups)) / len(groups) >= t - 1e-12).sum() for _ in range(20))) / (FLIPS + 1))
def save(name, rows):
    f = list(dict.fromkeys(q for r in rows for q in r))
    with open(OUT / name, 'w', newline='') as h: w = csv.DictWriter(h, f, restval=''); w.writeheader(); w.writerows(rows)
def jobs(): return [(data, v, i, q) for data, vs in VERSIONS.items() for v in vs for i, q in enumerate(people(data, v))]
def diff(rows, data, v, s, a, b, q): x, y = ({r['person']: float(r[q]) for r in rows if (r['dataset'], r['version'], r['situation'], r['rule']) == (data, v, s, z)} for z in (a, b)); return np.array([x[i] - y[i] for i in sorted(x)])
def predict():
    inputs()
    with ProcessPoolExecutor(WORKERS) as ex: rows = [r for q in ex.map(expected, jobs()) for r in q]
    P = {}
    for r in rows: P.setdefault(' | '.join((r['dataset'], r['version'], r['situation'], r['rule'])), []).append(r)
    P = {q: {f: float(np.mean([r[f] for r in v])) for f in ('changed', 'before', 'after', 'lost', 'changed_trusted') if f in v[0]} for q, v in P.items()}; json.dump(P, open(OUT / 'predictions.json', 'w'), indent=1); [print(q, {f: round(x, 2) for f, x in v.items()}) for q, v in P.items()]
def analyse():
    inputs(); P = json.load(open(OUT / 'predictions.json'))
    with ProcessPoolExecutor(WORKERS) as ex: Z = list(ex.map(person, jobs()))
    rows, fails = [r for q in Z for r in q[0]], [r for q in Z for r in q[1]]; save('people.csv', rows); save('failures.csv', fails); R = dict(made_up=FAKE, inputs={} if FAKE else {str(FILE[q].relative_to(E)): h for q, h in SHA.items()})
    want = lambda data, v, s, a, b, q: P[f'{data} | {v} | {s} | {a}'][q] - P[f'{data} | {v} | {s} | {b}'][q]
    for i, name in enumerate(('primary', 'second')):
        two = lambda *c: [diff(rows, data, VERSIONS[data][i], *c) for data in MAIN]; A, B = ('known rates', 'reliability', 'equal'), ('any start', 'spares half', 'equal'); R[name] = dict(contrasts=primary({'published rates': combined(two(*A, 'changed')), 'spares half': combined(two(*B, 'changed'))}))
        for q, c in (('published rates', A), ('spares half', B)): R[name]['contrasts'][q]['p_flip'] = flips(two(*c, 'changed'))
        R[name]['accuracy'] = {f'{q}, {f}': dict(z, margin=m, holds=z['lo'] > -m, lower=z['hi'] < 0) for q, c, f, m in ACCURACY(A, B) for z in [combined(two(*c, f))]}; [z.update(recommended=z['verdict'] == 'fewer' and all(w['holds'] for f, w in R[name]['accuracy'].items() if f.startswith(q))) for q, z in R[name]['contrasts'].items()]
        R[name]['rates beyond spares'] = {f'{t}, {q}': combined(two(*c, q)) for t, c in (('random assignment', ('random assignment', 'reliability', 'spares half')), ('ears together', ('known rates', 'reliability', 'spares half')), ('ears apart', ('known rates, ears apart', 'reliability, ears apart', 'spares x0.25'))) for q in ('changed', 'before', 'after')}
        for q, z in R[name]['rates beyond spares'].items():
            if q.endswith('changed'): z['verdict'] = 'rates change fewer' if z['hi'] < -SMALL else 'rates change more' if z['lo'] > SMALL else 'too small to matter' if -SMALL < z['lo'] and z['hi'] < SMALL else 'undecided'   # rule 5, decided by the random assignment
        good = {q: z['recommended'] for q, z in R[name]['contrasts'].items()}; R[name]['recommendation'] = 'published rates' if good['published rates'] and (not good['spares half'] or R[name]['rates beyond spares']['random assignment, changed']['verdict'] == 'rates change fewer') else 'spares half' if good['spares half'] else 'none'   # rule 4
    for data, vs in VERSIONS.items():
        for v in vs:
            K = {(r['situation'], r['rule']) for r in rows if (r['dataset'], r['version']) == (data, v)}; o = R.setdefault('description', {})[f'{data}, {v}'] = {}
            for s, a in sorted(K):
                f = [q for q in ('changed', 'before', 'after', 'lost', 'worst', 'changed_trusted') if all(r.get(q, '') != '' for r in rows if (r['dataset'], r['version'], r['situation'], r['rule']) == (data, v, s, a))]
                if a == 'equal': o[f'{s} | equal'] = {q: float(np.mean([r[q] for r in rows if (r['dataset'], r['version'], r['situation'], r['rule']) == (data, v, s, a)])) for q in f}
                else: o[f'{s} | {a} minus equal'] = {q: point(diff(rows, data, v, s, a, 'equal', q)) for q in f if q != 'changed_trusted' or a == 'reliability'}
            c = {'spares half': ('any start', 'any start', 'spares half')} | ({'published rates at random': ('random assignment', 'known rates', 'reliability')} if data in MAIN else {})
            for q, (s, t, a) in c.items(): x, e = diff(rows, data, v, s, a, 'equal', 'changed').mean(), want(data, v, t, a, 'equal', 'changed'); R.setdefault('model', {}).setdefault(f'{data}, {v}', {})[q] = dict(expected=e, observed=float(x), ratio=float(x / e), within=bool(.75 <= x / e <= 1.25))
    json.dump(R, open(OUT / 'results.json', 'w'), indent=1); say = lambda z: '%+.2f [%.2f, %.2f]' % (z['mean'], z['lo'], z['hi']); print('analysis done' + ', made-up data' * FAKE)
    for n in ('primary', 'second'):
        for q, z in R[n]['contrasts'].items(): print(n, '|', q, '| changed choices', say(z), 'p after Holm %.2g,' % z['p_holm'], z['verdict'], '| datasets', *(say(w) for w in z['datasets']), '| recommended:', z['recommended'])
        for q, z in R[n]['accuracy'].items(): print(n, '| accuracy,', q, 'the swap', say(z), 'loss within %.1f:' % z['margin'], z['holds'])
        for t in ('random assignment', 'ears together'): z = R[n]['rates beyond spares'][f'{t}, changed']; print(n, '| published rates minus spares half,', t, say(z), z['verdict'])
        print(n, '| recommendation:', R[n]['recommendation'])
    for q, z in R['model'].items(): print('model |', q, {a: 'expected %.2f, observed %.2f, ratio %.2f, within limits: %s' % (w['expected'], w['observed'], w['ratio'], w['within']) for a, w in z.items()})
ACCURACY = lambda A, B: (('published rates', A, 'before', 1.), ('published rates', A, 'after', 1.), ('spares half', B, 'after', .5))   # loss of accuracy in percentage points that the lower end of the 95% interval must exclude; before the swap 'spares half' is equal weighting
if __name__ == '__main__': dict(predict=predict, analyse=analyse)[sys.argv[1]]()
