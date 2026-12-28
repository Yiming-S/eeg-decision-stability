"""What the model of the paper expects in each person's worst swap, measured as in the recordings. See protocol.zh-CN.md.
The variances and the mean lead of every person come from the stored equal-weight scores, as everywhere in the paper. Recordings as long as the real ones are drawn from the model. In each, the worst swap of four contacts is chosen in one half of the windows and measured in the other, under equal, random and learned weights.

python -I -B worst_swap.py run       -> expected.json, differences.npz (on the GPU, everything twice)
python -I -B worst_swap.py report    -> results.json and a table on the screen
Runs on ys, one process. EXPERIMENTS: folder of the earlier experiments; OUT: results; STATUS: file for progress lines; FAKE=1: EXPERIMENTS holds made-up scores; FEW=n: only the first n people; RECORDINGS: number of made-up recordings per person."""
import os, sys, json, time, hashlib, importlib.util, itertools
import numpy as np
from pathlib import Path
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
E, OUT, FAKE, FEW = Path(os.environ.get('EXPERIMENTS', HERE.parent)), Path(os.environ.get('OUT', HERE)), bool(os.environ.get('FAKE')), int(os.environ.get('FEW', 99))
RECORDINGS, BLOCK, HALVES, DRAWS, SEED = int(os.environ.get('RECORDINGS', 1000)), 100, 50, 40, 2026122501      # made-up recordings per person, how many are drawn at once, random halves of each, draws of random weights (those of the paper)
SETS = {'four-talker, original': (10, 8), 'four-talker, refit': (10, 8), 'motor imagery, all': (10, 8), 'motor imagery, clean': (10, 8), 'two-talker, own': (9, 7), 'two-talker, shared': (9, 7), 'Peking': (10, 8), 'Oldenburg': (8, 6)}      # pairs, pairs in use
TESTS = {'test 1, learned minus equal': ('learned', ('motor imagery, all', 'two-talker, own')), 'test 6, random minus equal': ('random', ('Peking', 'Oldenburg'))}
MEASURES = ('average swap', 'worst swap', 'worst swap, other windows')
FOUR, FIRST, MOTOR, TWO, LEARNED, NEW, OLD, REPLAY, SENSITIVITY, SHARED = FILES = ('2026-12-22-bci2a-decision-stability/nemar_control.npz', '2026-12-20-nemar-frozen-first-p0/first.npz', '2026-12-22-bci2a-decision-stability/scores.npz', '2026-12-22-earsaad-formula-test/scores.npz', '2026-12-23-learned-weights-worst-swap/weights.npz', '2026-12-23-new-listeners/scores.npz', '2026-12-23-new-listeners/swaps.npz', '2026-12-23-real-nights/replay.py', '2026-12-24-smoothing-dropout-sensitivity/sensitivity.py', '2026-12-24-smoothing-dropout-sensitivity/shared.py')
KNOWN = dict(zip(FILES, ('5fd5a9cd8074ea1b225fae4475d1e69b9a0391c060b076b49829e60ff1fda3a2', 'a19036d2725847f6c4c9c0dfc95266905af892d31b6bf243f09c7b7dd9116ffa', '0974b2d4e9866985ae4fb8a9ba086fb962f589997fc3706239ccea9de2e21fbb', 'eb9bc48d34fe4b9ab57b5273abff94e0658fb99cdb060514baf7898ad0be00e8', 'c6824af6edb27e99e05a72f400c6ef9c6c472bd527d26177ac7450828558531c', 'e85244f7a6793aaa5d51ea6a251093ba82180f4b08323de7df84749d3888df18', 'eace8b38edfa7a179538a480781d21c517c162c58251977f402574efe9bd4d5d', '1bd3944951d9e6346f8c4d6832a8dd0db9067606ef0b174e6e6a04a08fe80846', 'd365013c2f63595bd41ad48e2a907d6fea166c61d12f4596e197cd79e8f96839', '511d2f3520baa16fb7af6f78cb6fb11ad32052eedc252d2ea443fd750a6d343a')))


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def earlier(name): f = E / name; assert (FAKE and f.suffix == '.npz') or sha(f) == KNOWN[name], f'{name} differs from the known one'; return f


def module(name): f = earlier(name); s = importlib.util.spec_from_file_location(f.stem, f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def say(text):
    print(text, flush=True)
    if os.environ.get('STATUS'):
        with open(os.environ['STATUS'], 'a') as h: h.write(time.strftime('%H:%M:%S ') + '最坏换位的模型值：' + text + '\n')


def people(name, Q, S, L, on):
    """Scores [windows, subsets, candidates], target, learned weights [units, layouts, subsets] or None and the unit of every window, for every person of one analysis."""
    d, _, v = name.partition(', '); none = lambda F: np.zeros(len(F), int)
    if d == 'four-talker':                                               # learned from the training listeners of each of four folds
        z, q, u = np.load(earlier(FOUR)), np.load(earlier(FIRST)), ('original', 'refit').index(v); t = np.flatnonzero(z['ok'][u]); b = q['d'][list(q['rhos']).index(q['primary_rho']), u]; out = []
        for p in range(16): a = t[t // 40 == p]; W = np.zeros((4, *on.shape)); [W[f, l].__setitem__(on[l] > 0, (1 + b[4 * p + f, l]) / 70) for f in range(4) for l in range(len(L))]; out.append((z['F'][u][a].astype(float), none(a), W, a % 4))
        return out
    if d == 'motor imagery':                                             # learned from the person's own first day
        z, b = np.load(earlier(MOTOR)), np.load(earlier(LEARNED))[v][:, 0]; F = [z[f'{v}_{p}_day2'][:, :210].astype(float) for p in range(1, 10)]; return [(f, z[f'{v}_{p + 1}_day2_y'].astype(int), Q.additive(b[p], S, L, on)[None], none(f)) for p, f in enumerate(F)]
    if d == 'two-talker':                                                # learned from the other listeners of each of six folds
        four = [a for a, c in enumerate(c for q in range(4, 9) for c in itertools.combinations(range(9), q)) if len(c) == 4]; z, b = np.load(earlier(TWO))[v][four][..., 0, :].astype(float), np.load(earlier(LEARNED))[v][:, 0]
        return [(z[:, p].reshape(126, 60, 2).transpose(1, 0, 2), np.zeros(60, int), np.stack([Q.additive(b[6 * p + t], S, L, on) for t in range(6)]), np.repeat(np.arange(6), 10)) for p in range(15)]
    z = np.load(earlier(NEW)); F = [z['Peking'][40 * p:40 * p + 40][z['ok'][40 * p:40 * p + 40]] for p in range(16)] if d == 'Peking' else [z['Oldenburg'][z['person'] == p][z['good'][z['person'] == p]] for p in np.unique(z['person'])]
    return [(f.astype(float), none(f), None, none(f)) for f in F if len(f) >= 20]


def chosen(torch, x, root, lead, W, learned, unit):
    """Candidate chosen in every [recording, window, rule, layout]. x [recordings, windows, candidates, terms], root [terms, subsets]; the rules are W [rules, layouts, subsets] and, last, the learned weights of the window's unit."""
    def pick(x, W): s = x @ (root @ W.flatten(0, 1).T); s[:, :, 0] += lead; return s.argmax(2).to(torch.int8).reshape(*x.shape[:2], *W.shape[:2])
    c = pick(x, W)
    if learned is None: return c
    own = torch.empty((*x.shape[:2], 1, W.shape[1]), dtype=torch.int8, device='cuda')
    for u, w in enumerate(learned): own[:, unit == u] = pick(x[:, unit == u], w[None])
    return torch.cat((c, own), 2)


def measure(torch, c, A, i, j):
    """The three measures [recordings, 3, rules] in % of the windows. A [recordings, halves, windows]: windows of the first half. The worst swap of one half (ties averaged) is measured in the other, both ways, mean over the halves."""
    x = (c[..., i] != c[..., j]).float(); r, n, d, p = x.shape; total = x.sum(1); one = (A.float() @ x.reshape(r, n, -1)).reshape(r, -1, d, p); two = total[:, None] - one; a = A.sum(2).double()[..., None]; held = 0
    for f, o, w in ((one, two, n - a), (two, one, a)): k = f == f.amax(3, keepdim=True); held = held + ((o * k).sum(3).double() / k.sum(3) / w).mean(1) / 2
    return 100 * torch.stack((total.double().mean(2) / n, total.amax(2).double() / n, held), 1)


def twice(f, what): a, b = f(1), f(-1); assert np.abs(a - b).max() < 1e-9, f'{what}: the two calculations differ'; return a


def real(torch, cuda, F, W, learned, unit, i, j, p):
    """The recorded person, with the 1,000 random halves of the paper."""
    g = np.random.default_rng([2026122301, p]); A = cuda(np.array([g.permutation(len(F)) < len(F) // 2 for _ in range(1000)]))[None]; x = cuda(F.transpose(0, 2, 1))[None]; one = torch.eye(F.shape[1], device='cuda'); u = cuda(unit); n = len(F)
    def f(way): o = torch.arange(n, device='cuda')[::1] if way > 0 else torch.arange(n - 1, -1, -1, device='cuda'); return measure(torch, chosen(torch, x[:, o], one, 0., W, learned, u[o]), A[:, :, o], i, j)[0].cpu().numpy()
    return twice(f, 'recorded')


def made(torch, cuda, C, lead, K, n, W, learned, unit, i, j, seed):
    """Recordings of n windows drawn from the model, [recordings, 3, rules]."""
    w, V = np.linalg.eigh(C); root = cuda((V * np.sqrt(np.maximum(w, 0))).T); u = cuda(unit); out = []
    for b in range(0, RECORDINGS, BLOCK):
        g = torch.Generator('cuda'); g.manual_seed(seed + b); m = min(BLOCK, RECORDINGS - b); z = torch.randn(m, n, K, len(root), generator=g, device='cuda'); A = torch.rand(m, HALVES, n, generator=g, device='cuda').argsort(2) < n // 2
        def f(way):
            size, x = (25 if way > 0 else 20), []
            for q in range(0, m, size): x.append(measure(torch, chosen(torch, z[q:q + size], root, lead, W, learned, u), A[q:q + size], i, j)); torch.cuda.synchronize(); time.sleep(.01)
            return torch.cat(x).cpu().numpy()
        out.append(twice(f, 'model'))
    return np.concatenate(out)


def rates(torch, W, C, lead, K, i, j):
    """Exact rate of changed choices in the model, [rules, swaps] in %: the formula of replay.model, with the probability of two correlated normal variables integrated on the GPU (Drezner and Wesolowsky, 24 nodes)."""
    node = lambda f, n: [torch.as_tensor(q, device='cuda') for q in f(n)]; x, w = node(np.polynomial.hermite_e.hermegauss, 40); w = w / w.sum(); t, u = node(np.polynomial.legendre.leggauss, 24); X = W @ C @ W.mT; v = X.diagonal(dim1=1, dim2=2); a, b = v[:, i].flatten(), v[:, j].flatten(); r = (X[:, i, j].flatten() / (a * b).sqrt()).clamp(-1 + 1e-9, 1 - 1e-9); out = []
    for q in range(0, len(r), 1000):
        p = r[q:q + 1000, None, None]; A, B = (lead / s[q:q + 1000, None, None].sqrt() for s in (a, b)); U = x[:, None]; V = p * U + (1 - p * p).sqrt() * x[None]; angle = p.asin()[..., None] * (1 + t) / 2; sin, cos = angle.sin(), angle.cos() ** 2
        both = lambda h, g: torch.special.ndtr(h) * torch.special.ndtr(g) + p.asin() / (4 * np.pi) * (torch.exp(-(h[..., None] ** 2 + g[..., None] ** 2 - 2 * h[..., None] * g[..., None] * sin) / (2 * cos)) * u).sum(-1); mean = lambda f: torch.einsum('a,sab,b->s', w, f, w)
        out.append(100 * (1 - mean(both(U + A, V + B) ** (K - 1)) - (K - 1) * mean(both(U - A, V - B) * both(U + 0 * V, V) ** (K - 2))))
    time.sleep(.01); return torch.cat(out).reshape(len(W), -1).cpu().numpy()


def run():
    import torch
    torch.set_default_dtype(torch.float64); cuda = lambda x: torch.as_tensor(np.ascontiguousarray(x), device='cuda'); earlier(SHARED); Q = module(SENSITIVITY); R = module(REPLAY); G = {q: Q.geometry(*q) for q in set(SETS.values())}; out, keep = {}, {}
    old = None if FAKE else np.load(earlier(OLD))
    for a, (name, (N, m)) in enumerate(SETS.items()):
        S, L, on, i, j = G[N, m]; share = np.array([[len(set(s) & set(t)) for t in S] for s in S]); W = [on] + [on * np.random.default_rng([N, d]).exponential(size=on.shape) for d in range(DRAWS)]; W = np.stack([w / w.sum(1, keepdims=True) for w in W]); I, J, D = cuda(i), cuda(j), cuda(W); rows, diff = [], []
        for p, (F, y, learned, unit) in enumerate(people(name, Q, S, L, on)[:FEW]):
            n, K = len(F), F.shape[2]; c, lead = R.variances(F, y, share); v = Q.components(c); C = Q.field(v, np.ones(N), S); T = None if learned is None else cuda(learned); x = real(torch, cuda, F, D, T, unit, I, J, p); z = made(torch, cuda, C, lead, K, n, D, T, unit, I, J, SEED + 10 ** 7 * a + 10 ** 4 * p)
            if old is not None and name in old: assert np.abs(x[:, :DRAWS + 1] - old[name][p]).max() < 1e-9, 'the stored values of the sixth test are not reproduced'
            e = rates(torch, D, cuda(C), lead, K, I, J); assert np.ptp(e[0]) < 1e-9 and (p > 0 or all(np.abs(Q.rates(R, W[d], C, lead, K, i, j)[0] - e[d]).max() < 1e-6 for d in (0, 1))), 'exact rates differ from the stored program'      # equal weights: the same rate in every swap
            three = lambda q, ax=-1: dict(equal=q[..., 0], random=q[..., 1:DRAWS + 1].mean(-1), **({} if learned is None else dict(learned=q[..., -1]))); row = dict(person=p + 1, windows=n, lead=float(lead), variances=v.tolist(), exact=dict(equal=float(e[0, 0]), random_average=e[1:].mean(1).tolist(), random_worst=e[1:].max(1).tolist()))
            if learned is not None: q = np.bincount(unit, minlength=len(learned)) / n @ rates(torch, T, cuda(C), lead, K, I, J); row['exact'].update(learned_average=float(q.mean()), learned_worst=float(q.max()))
            row['recorded'], row['model'] = ({q: dict(zip(MEASURES, map(float, t))) for q, t in three(s).items()} for s in (x, z.mean(0))); rows.append(row); diff.append(np.stack([three(z)[q] - three(z)['equal'] for q in ('random', 'learned')[:2 if learned is not None else 1]], 1)); say(f'{name}，第 {p + 1} 人完成')      # diff [recordings, rules, measures]
        out[name] = rows; keep[name] = np.stack(diff); (OUT / 'expected.json').write_text(json.dumps(out, indent=1))
    np.savez_compressed(OUT / 'differences.npz', **{q.replace(', ', '|'): x.astype(np.float32) for q, x in keep.items()}); say('全部算完')


def interval(parts):
    """People are the units and datasets count alike: mean of the means and its 95% interval with Satterthwaite's degrees of freedom. parts: arrays [people, ...]."""
    v = [x.var(0, ddof=1) / len(x) / len(parts) ** 2 for x in parts]; V = sum(v); m = sum(x.mean(0) for x in parts) / len(parts); h = student.ppf(.975, V ** 2 / sum(a * a / (len(x) - 1) for a, x in zip(v, parts))) * np.sqrt(V); return m, m - h, m + h


def report():
    X = json.loads((OUT / 'expected.json').read_text()); Z = {q.replace('|', ', '): x.astype(float) for q, x in np.load(OUT / 'differences.npz').items()}; out = {}
    def line(rule, names):
        k = MEASURES[2]; g = lambda s, q: [np.array([p[s][rule][q] - p[s]['equal'][q] for p in X[d]]) for d in names]; m, lo, hi = interval(g('recorded', k)); e = g('model', k); z = [Z[d][:, :, ('random', 'learned').index(rule), 2] for d in names]; M = sum(x.mean(0) for x in z) / len(z); _, a, b = interval(z)
        exact = lambda q: float(np.mean([np.mean([np.mean(p['exact'][f'{rule}_{q}']) - p['exact']['equal'] for p in X[d]]) for d in names])); model = float(np.mean([x.mean() for x in e]))
        return dict(people=[len(X[d]) for d in names], recorded=[float(m), float(lo), float(hi)], model=model, error=float(M.std(ddof=1) / len(M) ** .5), ratio=float(m) / model, inside=bool(lo <= model <= hi), within_quarter=bool(.75 <= float(m) / model <= 1.25), exact_worst=exact('worst'), exact_average=exact('average'), recorded_average=float(np.mean([x.mean() for x in g('recorded', MEASURES[0])])), model_average=float(np.mean([x.mean() for x in g('model', MEASURES[0])])), found=float((a > 0).mean()), opposite=float((b < 0).mean()), each=[float(x.mean()) for x in e], each_recorded=[float(x.mean()) for x in g('recorded', k)])
    for q, (rule, names) in TESTS.items(): out[q] = line(rule, names)
    for d in X: out.update({f'{d}: {rule} minus equal': line(rule, (d,)) for rule in ('random', 'learned') if rule in X[d][0]['model']}); out[f'{d}: equal'] = {s: [float(np.mean([p[s]['equal'][q] for p in X[d]])) for q in MEASURES] for s in ('recorded', 'model')} | dict(exact=float(np.mean([p['exact']['equal'] for p in X[d]])))
    print('%-46s %-22s %7s %6s %7s %7s %7s %7s' % ('held-out worst swap, percentage points', 'recorded [95% CI]', 'model', 'ratio', 'inside', 'exact', 'found', 'opp.'))
    for q, r in out.items():
        if 'model_average' in r: print('%-46s %+5.2f [%+.2f, %+.2f]   %+7.2f %6.2f %7s %+7.2f %7.2f %7.3f | average swap: recorded %+.2f, model %+.2f, exact %+.2f | error of the model value %.3f' % (q, *r['recorded'], r['model'], r['ratio'], r['inside'], r['exact_worst'], r['found'], r['opposite'], r['recorded_average'], r['model_average'], r['exact_average'], r['error']))
        else: print('%-46s average, worst, held-out worst: recorded %.2f %.2f %.2f | model %.2f %.2f %.2f, exact %.2f' % (q, *r['recorded'], *r['model'], r['exact']))
    (OUT / 'results.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    assert FAKE or all(sha(HERE / f) == h for f, h in json.loads((HERE / 'lock.json').read_text())['sha256'].items()), 'not the locked files'
    dict(run=run, report=report)[sys.argv[1]]()
