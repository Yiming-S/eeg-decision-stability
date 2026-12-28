"""Let recovered contacts wait? Replay of stored decisions, four parts. See protocol.zh-CN.md.
python -I -B waiting.py layouts      layouts of the waiting rules, from the recorded failures alone -> waiting.npz, policy.json
python -I -B waiting.py predict N    what the model expects from equal-weight scores, N = 1, 2 -> predicted.csv; predicted_sums.csv, near90.json
python -I -B waiting.py run N        N = 1 to 5, decisions on the GPU, computed twice -> observed.csv; sums.csv, sets.npz; windows.csv; random.csv; table1.csv (4 and 5 are part four)
python -I -B waiting.py results      statistics and verdicts -> results.json
Runs on ys next to the folders of the earlier experiments (EXPERIMENTS). DATA: folder with the stored scores; OUT: results; STATUS: file for progress lines; FAKE=1: made-up scores, never the stored ones."""
import sys, os, csv, json, time, hashlib, itertools, importlib.util, functools, numpy as np, torch
from pathlib import Path
HERE = Path(__file__).resolve().parent; E = Path(os.environ.get('EXPERIMENTS', HERE.parent)); OUT = Path(os.environ.get('OUT', HERE)); FAKE = bool(os.environ.get('FAKE'))
NIGHTS, SPARES, LEARNED = (E / f'2026-12-23-{q}' for q in ('real-nights', 'reliability-weights', 'learned-weights-worst-swap'))
LOCKED = {NIGHTS / 'replay.py': '1bd3944951d9e6346f8c4d6832a8dd0db9067606ef0b174e6e6a04a08fe80846', NIGHTS / 'states.csv': 'a9a7b17cc3ed9188994cc79a94dca3038f91b5cb2af42c9f8a90441b2d2f609b', NIGHTS / 'layouts.npz': '7ca437112bf00fdb59f322b3c64cb6c55b4bf20d9935d025c9e107bdbe4eb49d'}
def module(path, name): s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
for f, h in LOCKED.items(): assert hashlib.sha256(f.read_bytes()).hexdigest() == h, f'{f.name} differs from the locked one'
R = module(NIGHTS / 'replay.py', 'replay'); R.OUT = NIGHTS; k, MAIN, PAIRS, VERSIONS, bits = R.k, R.MAIN, R.PAIRS, R.VERSIONS, R.bits; SEED = 2026122308; torch.set_default_dtype(torch.float64)
#        stored layouts of the last replay, or a waiting rule: fewest pairs in use, blocks after which a recovered pair joins anyway (0: never)
RULES = {'all': 'all that work', 'five': 'main', 'six': 'six pairs', 'seven': 'seven pairs', 'eight': 'eight pairs', 'wait': (4, 0), 'wait, five': (5, 0), 'wait, six': (6, 0), 'wait, seven': (7, 0), 'wait, eight': (8, 0), **{f'wait {10 * h} min': (4, h) for h in (2, 3, 6, 12, 24)}}
FOUR = ('all', 'five', 'wait', 'wait, five'); CHAIN = ('wait', 'wait, five', 'wait, six', 'wait, seven', 'wait, eight', 'all')                                # rules that are also run with half weight for new arrivals and on sums of windows; order of Theorem A
def say(text):
    print(text, flush=True); f = os.environ.get('STATUS')
    if f:
        with open(f, 'a') as h: h.write(time.strftime('%H:%M:%S ') + '恢复的触点先等着：' + text + '\n')
def save(name, rows):
    with open(OUT / name, 'w', newline='') as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
def read(name): return [{q: x if q in ('dataset', 'version', 'night', 'rule', 'weights', 'pairs', 'test', 'outcome') else float(x) for q, x in r.items()} for r in csv.DictReader(open(OUT / name))]

# ---------- layouts during the nights ----------
def waiting(G, floor, hold):             # G [blocks, pairs]: working pairs. Start with all that work once four do. A pair leaves when it fails; then, or while fewer than floor pairs are in use, every working pair joins. With hold > 0 a pair also joins once it has worked for hold blocks in a row
    t = np.flatnonzero(G.sum(1) >= k); out = []; age = np.zeros(G.shape[1], int)
    for row in G[t[0]:] if len(t) else ():
        age = np.where(row, age + 1, 0); stay = out[-1] & row if out else row
        out.append(row if not out or (stay != out[-1]).any() or stay.sum() < floor else stay | row & (age >= hold) if hold else stay)
    return np.array([(1 << np.flatnonzero(x)).sum() for x in out], np.int16)
def layouts(): np.savez_compressed(OUT / 'waiting.npz', **{f'{rule}|{n}|{p}': waiting(G[:, :n], *s)[None] for rule, s in RULES.items() if not isinstance(s, str) for n in (10, 9) for p, G in R.nights('published', True).items()}); (OUT / 'policy.json').write_text(json.dumps(policy(), indent=1)); say('布局过程已生成')
def courses(n):                          # layout of every block, for every rule and night [draws, blocks]
    Z, Y = np.load(NIGHTS / 'layouts.npz'), np.load(OUT / 'waiting.npz'); P = list(R.nights('published', True)); out = {rule: [(Z[f'{s}|{n}|{p}'] if isinstance(s, str) else Y[f'{rule}|{n}|{p}']).astype(np.int64) for p in P] for rule, s in RULES.items()}
    assert all((w == w[:1]).all() for w in out['all']); out['all'] = [w[:1] for w in out['all']]; return P, out
def events(W, half):                     # changes [night, code before, code after] and blocks [night, code] with their number per night. code = layout + 1024 * pairs that arrived in the latest change (half weight). Only blocks in which at least four pairs work can decide
    C, B = [], []
    for i, x in ((i, x) for i, w in enumerate(W) for x in w if len(x)): c = x + 1024 * R.lighter(x)['newcomers'] if half else x; can = bits(x) >= k; t = np.flatnonzero((x[1:] != x[:-1]) & can[1:] & can[:-1]) + 1; C.append(np.stack((np.full(len(t), i), c[t - 1], c[t]), 1)); B.append(np.stack((np.full(can.sum(), i), c[can]), 1))
    return [(u, m / len(W[0])) for u, m in (np.unique(np.concatenate(q), axis=0, return_counts=True) for q in (C, B))]
@functools.lru_cache(None)
def plans(n, rules=tuple(RULES)): P, W = courses(n); return P, {(rule, w): events(W[rule], w == 'half') for w in ('equal', 'half') for rule in rules if w == 'equal' or rule in FOUR}
def nightly(I, plan, changed, before, dropped, right):       # per night, from shares of the windows for every change (choice changed; right before; right before and wrong after) and every block (right)
    (e, a), (b, m) = plan; s = lambda i, w: np.bincount(i, w, I); T = s(b[:, 0], m); T = np.where(T > 0, T, np.nan); o, d = s(e[:, 0], a * before), s(e[:, 0], a * dropped)
    return dict(changes=s(e[:, 0], a), changed=s(e[:, 0], a * changed), dropped=d, lost=100 * d / np.where(o > 0, o, np.nan), right=100 * s(b[:, 0], m * right) / T, used=s(b[:, 0], m * bits(b[:, 1] & 1023)) / T)
def policy():
    out = {}
    for n in (10, 9):
        N, P = plans(n)
        for (rule, w), q in P.items():
            if w == 'equal': x = nightly(len(N), q, 0., 0., 0., 0.); out[f'{rule}|{n}'] = dict(nights=len(N), nights_with_decisions=int((~np.isnan(x['used'])).sum()), nights_with_changes=int((x['changes'] > 0).sum()), changes=float(x['changes'].mean()), used=float(np.nanmean(x['used'])))
    return out

# ---------- decisions ----------
def pick(F, W):                          # choices [weightings, windows]; on the GPU, twice in different order, because the memory of ys may fail without a message
    X = torch.as_tensor(np.ascontiguousarray(F.transpose(1, 0, 2).reshape(F.shape[1], -1)), device='cuda'); out = []
    for size, order in ((1500, np.arange(len(W))), (2000, np.arange(len(W))[::-1])):
        c = np.empty((len(W), len(F)), np.int8)
        for a in range(0, len(W), size): i = order[a:a + size]; s = (torch.as_tensor(W[i], device='cuda') @ X).reshape(len(i), *F.shape[::2]); top = s.topk(2, -1); assert float((top.values[..., 0] - top.values[..., 1]).min()) > 1e-12, 'tie'; c[i] = top.indices[..., 0].cpu().numpy()
        out.append(c)
    time.sleep(.005); assert (out[0] == out[1]).all(), 'the two calculations differ'; return out[0]
def codes(plan): return np.unique(np.concatenate([x for (e, _), (b, _) in plan for x in (e[:, 1], e[:, 2], b[:, 1])]))
def ordered(N):                          # Theorem A in every night and window: waiting changes no more choices than any other rule of its class, and more pairs at least never fewer. N: changed choices [nights, windows] by rule
    chain = [q for q in CHAIN if q in N]
    for a, b in [*zip(chain, chain[1:]), *(('wait', q) for q in N if q.endswith('min'))]: assert (N[a] <= N[b] + 1e-9).all(), f'Theorem A is violated: {a}, {b}'
    return N['wait'].size, int((N['wait'] < N['all'] - 1e-9).sum())
def seen(F, y, n, P, I):                 # shares for every rule from the decisions, and the check of Theorem A under equal weights
    out, N = {}, {}
    for w, z in (('equal', 1.), ('half', .5)):
        U = codes([q for (_, u), q in P.items() if u == w]); c = pick(F, R.weights(U, z, n)); ok = c == y; at = lambda x: np.searchsorted(U, x)
        for (rule, u), ((e, a), (b, _)) in P.items():
            if u != w: continue
            i, j, l = at(e[:, 1]), at(e[:, 2]), at(b[:, 1]); d = c[i] != c[j]; out[rule, w] = d.mean(1), ok[i].mean(1), (ok[i] & ~ok[j]).mean(1), ok[l].mean(1)
            if w == 'equal' and (rule in CHAIN or rule.endswith('min')): N[rule] = np.zeros((I, len(F))); np.add.at(N[rule], e[:, 0], a[:, None] * d)
    return out, ordered(N)
def cases(P, n):                         # positions are alike in the model: the distinct changes and blocks of all rules, their sums of products of weights, and where every change and block belongs
    L = [np.concatenate((R.cases(e[:, 1], e[:, 2]), R.cases(b[:, 1], b[:, 1]))) for (e, _), (b, _) in P.values()]; T, at = np.unique(np.concatenate(L), axis=0, return_inverse=True); at = np.split(at.reshape(-1), np.cumsum([len(x) for x in L])[:-1]); return R.table(T, .5, n), {q: (x[:len(P[q][0][0])], x[len(P[q][0][0]):]) for q, x in zip(P, at)}
def spread(x, at): changed, after, dropped, before = x; return {q: (changed[i], before[i], dropped[i], after[j]) for q, (i, j) in at.items()}

# ---------- model on the GPU: normal scores with means m, the same covariance by number of shared pairs for every candidate ----------
cdf = torch.special.ndtr
@functools.lru_cache(None)
def nodes(kind): f = lambda x: torch.as_tensor(x, device='cuda', dtype=kind); a, b = (24, 24) if kind == torch.float64 else (16, 12); (x, w), (u, v) = np.polynomial.hermite_e.hermegauss(a), np.polynomial.legendre.leggauss(b); return f(x), f(w / w.sum()), f(u / 2 + .5), f(v / 2)       # nodes for a normal value and for the interval from 0 to 1; fewer in single precision
def owen(h, a): _, _, X, W = nodes(h.dtype); h, b = h.abs(), a.abs(); big = b > 1; u, s = torch.where(big, h * b, h), torch.where(big, 1 / b, b); q = 1 + (s[..., None] * X) ** 2; t = s / (2 * np.pi) * (W * torch.exp(-u[..., None] ** 2 / 2 * q) / q).sum(-1); return torch.sign(a) * torch.where(big, (cdf(h) + cdf(u)) / 2 - cdf(h) * cdf(u) - t, t)     # Owen's T function
def below(h, g, r, s): h, g = (torch.where(q.abs() < 1e-12, 1e-12, q) for q in torch.broadcast_tensors(h, g)); return (cdf(h) + cdf(g) - ((h > 0) != (g > 0)).to(h.dtype)) / 2 - owen(h, (g - r * h) / (h * s)) - owen(g, (h - r * g) / (g * s))             # two standard normal values with correlation r below h and g
def chance(q, c, m, y, size=1200, kind=torch.float64):       # q [cases, 3, 5]: sums of products of weights by the number of shared pairs, before, after and across. Shares: choice changed, right after, right before and wrong after, right before
    K, out = len(m), []; X, W, *_ = nodes(kind); U, Z = torch.meshgrid(X, X, indexing='ij')
    for a in range(0, len(q), size):
        va, vb, ab = (q[a:a + size, j] @ c for j in range(3)); r = np.clip(ab / np.sqrt(va * vb), -1 + 1e-9, 1 - 1e-9); r, s, va, vb = (torch.as_tensor(x, device='cuda', dtype=kind)[:, None, None] for x in (r, np.sqrt(1 - r * r), 1 / np.sqrt(va), 1 / np.sqrt(vb))); V = r * U + s * Z; f = {}; both = []
        for j in range(K):               # candidate j wins before and after
            p = 1.
            for l in range(K):
                if l != j:
                    d = float(m[j] - m[l])
                    if d not in f: f[d] = below(U + d * va, V + d * vb, r, s)
                    p = p * f[d]
            both.append(torch.einsum('a,sab,b->s', W, p, W))
        win = lambda v: (torch.stack([cdf(X[:, None] + float(m[y] - m[l]) * v[:, 0, 0]) for l in range(K) if l != y]).prod(0) * W[:, None]).sum(0); out.append(torch.stack((1 - sum(both), win(vb), win(va) - both[y], win(va))).cpu().numpy().astype(float))
    return np.concatenate(out, 1)

# ---------- part 1: whole nights ----------
def part1(model):
    rows, count = [], []
    for data, n in PAIRS.items():
        N, P = plans(n); q, at = cases(P, n)
        for v in VERSIONS[data]:
            for p, (F, y) in enumerate(R.people(data, v)):
                if model: x = spread(np.array(R.model(q, *R.variances(F, y, R.GEO[n][1]), F.shape[2])) / 100, at)
                else: x, t = seen(F, y, n, P, len(N)); count.append(t)
                rows += [dict(dataset=data, version=v, person=p + 1, night=N[i], rule=rule, weights=w, **{f: float(z[i]) for f, z in g.items()}) for (rule, w), s in x.items() for g in [nightly(len(N), P[rule, w], *s)] for i in range(len(N))]
        say(f'第一部分，{data} 完成')
    save('predicted.csv' if model else 'observed.csv', rows)
    if not model: a, b = np.sum(count, 0); (OUT / 'order.json').write_text(json.dumps(dict(cells=int(a), fewer=int(b)))); say(f'定理 A 逐窗核对：{a} 处全部满足，其中 {b} 处更少')

# ---------- part 2: sums of several windows with the same target ----------
SETS, TIMES = 2000, (1, 2, 4, 8, 16)
def shuffled(F, p): g = np.random.default_rng([2026122307, p]); return np.stack([f[:, np.r_[0, 1 + g.permutation(F.shape[2] - 1)]] for f in F])                             # four talkers: the order of the rivals has no meaning, so it is drawn once per window
def draw(data, p, t, y):                 # windows of every set, without repetition; motor imagery: of one movement, which is drawn by its share of the windows
    g = np.random.default_rng([SEED, list(PAIRS).index(data), p, t]); C = [np.flatnonzero(y == c) for c in np.unique(y)]; return np.array([g.choice(C[c], t, replace=False) for c in g.choice(len(C), SETS, p=[len(c) / len(y) for c in C])])
def moments(F, y, O):                    # for every target: share of the windows, mean of every candidate, covariance within windows and between the means of the subsets by the number of shared pairs, number of windows
    by = lambda X, d: (lambda C: np.array([C[O == h].mean() for h in range(k + 1)]))((lambda Z: Z @ Z.T)(X.reshape(len(O), -1) / d ** .5)); K = F.shape[2]; F = F - F.mean(2, keepdims=True)
    return [(len(x) / len(F), M.mean(0), by((x - M).transpose(1, 0, 2), len(x) * (K - 1)), by(M - M.mean(0), K - 1), len(x), int(c)) for c in np.unique(y) for x in [F[y == c]] for M in [x.mean(0)]]
def part2(model):
    rows, near, sets, count = [], {}, {}, []
    for data, n in PAIRS.items():
        N, P = plans(n, FOUR); q, at = cases(P, n)
        for p, (F, y) in enumerate(R.people(data, VERSIONS[data][0])):
            F = shuffled(F, p) if data == 'four-talker' else F; best = 99.
            for t in TIMES:
                if model: x = spread(sum(a * chance(q, t * (n_ - t) / (n_ - 1) * A + t * t * B, t * m, c) for a, m, A, B, n_, c in moments(F, y, R.GEO[n][1])), at)
                else:                    # one window: every window once, as in part 1
                    s = draw(data, p, t, y) if t > 1 else np.arange(len(F))[:, None]; M = np.zeros((len(s), len(F))); np.add.at(M, (np.arange(len(s))[:, None], s), 1.); sets[f'{data}|{p + 1}|{t}'] = s.astype(np.int16); x, z = seen((M @ F.reshape(len(F), -1)).reshape(len(s), *F.shape[1:]), y[s[:, 0]], n, P, len(N)); count.append(z)
                g = {q: nightly(len(N), P[q], *s) for q, s in x.items()}; rows += [dict(dataset=data, person=p + 1, windows=t, rule=rule, weights=w, **{f: float(np.nanmean(z[f])) for f in ('changes', 'changed', 'dropped', 'right')}) for (rule, w), z in g.items()]; a = np.nanmean(g['all', 'equal']['right'])
                if 85 <= a <= 95 and abs(a - 90) < best: best = abs(a - 90); near.setdefault(data, {})[p + 1] = t
        say(f'第二部分，{data} 完成')
    save('predicted_sums.csv' if model else 'sums.csv', rows)
    if model: (OUT / 'near90.json').write_text(json.dumps(near, indent=1))
    else: np.savez_compressed(OUT / 'sets.npz', **sets); a, b = np.sum(count, 0); say(f'定理 A 在合并的窗上也全部满足：{a} 处')

# ---------- part 3: another window with the same layout ----------
def size(n): return n - 2                # pairs in use in parts 3 and 4, as in the paper: eight of ten, seven of nine
def swaps(n):                            # all layouts of that size as bit masks in the order of itertools.combinations, and the pairs of layouts that differ by two pairs
    L = np.array([sum(1 << i for i in s) for s in itertools.combinations(range(n), size(n))]); return L, np.nonzero(np.triu(bits(L[:, None] & ~L) == 2))
def partners(data, v, p, y):             # which pairs of windows are compared
    n = len(y); a = np.arange(n)
    if data == 'motor imagery': return {'same movement': (y[:, None] == y) & (a[:, None] != a)}
    if data == 'two-talker': s = a[:, None] // 10 == a // 10; return {'next window': s & (abs(a[:, None] - a) == 1), 'same trial': s & (a[:, None] != a)}
    t = np.flatnonzero(np.load(R.DATA / 'nemar_control.npz')['ok'][VERSIONS[data].index(v)]); t = t[t // 40 == p] % 40; assert len(t) == n; return {'other mixture': t[:, None] % 20 != t % 20, 'same mixture, other target': abs(t[:, None] - t) == 20}
def differ(H, A, B):                     # H [states, layouts, windows]: one state per possible result. Share of different results between two windows (B) with the same layout, between two layouts (A) in the same window, and when both change
    same = lambda X, Y, Q: 1 - np.einsum('slw,slw,lw->', X, Y, Q); L, W = H.shape[1:]; S = H @ B; T = np.einsum('lm,smw->slw', A, H)
    return same(H, S, np.full((L, W), 1 / L / B.sum())), same(H, T, np.full((L, W), 1 / W / A.sum())), same(T, S, np.full((L, W), 1 / A.sum() / B.sum()))
def part3():
    rows = []
    for data, n in PAIRS.items():
        L, (i, j) = swaps(n); A = np.zeros((len(L),) * 2); A[i, j] = A[j, i] = 1
        for v in VERSIONS[data]:
            for p, (F, y) in enumerate(R.people(data, v)):
                c = pick(F, R.weights(L, 1., n)); ok = c == y; hit = np.stack((ok, ~ok)) * 1.; one = np.stack([c == q for q in range(F.shape[2])]) * 1.
                for name, B in partners(data, v, p, y).items():
                    B = B * 1.; h, o = differ(hit, A, B), differ(one, A, B); both = [np.einsum('lw,lw->', x, x @ B) / len(L) / B.sum() for x in hit]
                    rows.append(dict(dataset=data, version=v, person=p + 1, pairs=name, number=int(B.sum() / 2), right=100 * ok.mean(), **{f'hit_{q}': 100 * z for q, z in zip(('window', 'contacts', 'both'), h)}, **{f'choice_{q}': 100 * z if data != 'four-talker' or q == 'contacts' else np.nan for q, z in zip(('window', 'contacts', 'both'), o)}, both_right=100 * both[0], both_wrong=100 * both[1]))
    save('windows.csv', rows); say('第三部分完成')

# ---------- part 4: values of the model ----------
def draws(n):                            # the 40 draws of Fig. 2(a) and Table S19: weights [draws, layouts, subsets] of two kinds
    L, _ = swaps(n); S = R.GEO[n][0]; on = ((S & ~L[:, None]) == 0) * 1.; out = {'random': [], 'favoring': []}
    for d in range(40): g = np.random.default_rng([n, d]); out['random'].append(on * g.exponential(size=on.shape)); g.exponential(size=len(S)); s = g.exponential(size=n) ** 2; out['favoring'].append(on * ((S[:, None] >> np.arange(n) & 1) @ s))
    return {q: (lambda w: w / w.sum(-1, keepdims=True))(np.array(w)) for q, w in {'equal': [on], **out}.items()}
def lead(F, y): c, m = R.variances(F, y, R.GEO[10 if F.shape[1] == 210 else 9][1]); return c, np.r_[m, np.zeros(F.shape[2] - 1)]          # covariance by number of shared pairs, and means with the target in the first place
def part4a():                            # many values, so single precision and fewer nodes; every 97th value is compared with double precision and more nodes
    rows, far = [], 0.
    for data, n in PAIRS.items():
        _, (i, j) = swaps(n); O = R.GEO[n][1]; W = draws(n); Q = {}
        for name, w in W.items(): G = np.stack([w @ ((O == h) * 1.) @ w.transpose(0, 2, 1) for h in range(k + 1)], -1); d = np.arange(G.shape[1]); D = G[:, d, d]; Q[name] = np.stack((D[:, i], D[:, j], G[:, i, j]), 2).reshape(-1, 3, k + 1)
        for v in VERSIONS[data]:
            for p, (F, y) in enumerate(R.people(data, v)):
                h = np.arange(len(F)) % 2 == 0; E_ = [lead(F, y), lead(F[h], y[h]), lead(F[~h], y[~h])]
                for name, w in W.items():
                    c = pick(F, w.reshape(-1, w.shape[-1])).reshape(len(w), -1, len(F)); o = 100 * (c[:, i] != c[:, j]).mean((1, 2)); a, b1, b2 = (100 * chance(Q[name], c_, m, 0, 6000, torch.float32)[0].reshape(len(w), -1).mean(1) for c_, m in E_); far = max(far, abs(100 * np.subtract(*(chance(Q[name][::97], *E_[0], 0, kind=x)[0] for x in (torch.float32, torch.float64)))).max()); rows += [dict(dataset=data, version=v, person=p + 1, rule=name, draw=d, changed=o[d], model=a[d], model_other_half=(b1[d] + b2[d]) / 2) for d in range(len(w))]; time.sleep(.02)
        say(f'第四部分，随机权重，{data} 完成')
    assert far < 1e-3, far; say(f'单精度与双精度最多相差 {far:.0e} 个百分点'); save('random.csv', rows)
def counted(F, y, n, plan, z): (e, _), (b, _) = plan; U = codes([plan]); c = pick(F, R.weights(U, z, n)); ok = c == y; i, j, l = (np.searchsorted(U, x) for x in (e[:, 1], e[:, 2], b[:, 1])); return (c[i] != c[j]).mean(1), ok[i].mean(1), (ok[i] & ~ok[j]).mean(1), ok[l].mean(1)
def per(x, f): return 100 * x['changed'] / np.where(x['changes'] > 0, x['changes'], np.nan) if f == 'changed' else x[f]          # changed choices per change of the layout, as in Table I
def part4b():                            # Table I again with variances and leads from alternate windows, and decisions counted in the others; all windows as in the paper for comparison
    os.environ.setdefault('MI', str(R.DATA / 'mi_scores.npz')); S, L = module(SPARES / 'run.py', 'spares'), module(LEARNED / 'run.py', 'learned'); rows = []; put = lambda test, outcome, data, p, use, model, seen: rows.append(dict(test=test, outcome=outcome, dataset=data, person=p + 1, use=use, model=model, seen=seen))
    learned = np.load(LEARNED / 'weights.npz')
    for data in PAIRS:
        n = PAIRS[data]; v = VERSIONS[data][0]
        if data in MAIN: N, P = plans(n, FOUR); P = {q: P['five', q] for q in ('equal', 'half')}; q5, at = cases(P, n); g = S.GEO[data]; a, b, pr = S.failures(range(len(g.P)), None, g); W = {q: S.rule(q, a, b, None, g) for q in ('equal', 'spares half')}
        for p, (F, y) in enumerate(R.people(data, v)):
            t = np.arange(len(F)); parts = [(0, t >= 0, t >= 0), (1, t % 2 == 0, t % 2 == 1), (2, t % 2 == 1, t % 2 == 0)]              # use: 0 all windows; 1 and 2 model from one half, decisions from the other
            for use, h, o in parts:
                if data in MAIN:
                    C, u = S.variances(F[h], y[h], g); m, s = ({q: S.model(C, u, (w[0][:1], w[1][:1]), np.ones(1), F.shape[2])[0] for q, w in W.items()}, {q: S.measure(F[o], y[o], w, pr)[0] for q, w in W.items()})
                    for f in ('changed', 'lost', 'after'): put('spares', f, data, p, use, *(z['spares half'][f] - z['equal'][f] for z in (m, s)))
                    z = [{q: nightly(len(N), P[q], *x) for q, x in w.items()} for w in (spread(chance(q5, *lead(F[h], y[h]), 0), at), {q: counted(F[o], y[o], n, P[q], w) for q, w in (('equal', 1.), ('half', .5))})]; hit = z[0]['equal']['changes'] > 0
                    for f in ('changed', 'lost', 'right'): put('nights', f, data, p, use, *(float((per(x['half'], f) - per(x['equal'], f))[hit].mean()) for x in z))
                if data != 'four-talker':
                    G = L.GEO[data]; w = learned[v][:, 0]; unit = np.full(len(F), p) if data == 'motor imagery' else 6 * p + t // 10; e = L.choices(F, np.zeros(n), G); c, x, up, low = np.zeros_like(e), *(np.zeros((len(F), len(G.i))) for _ in range(3))
                    for q in np.unique(unit): r = unit == q; c[r] = L.choices(F[r], w[q], G); x[r] = L.excess(w[q], G); up[r], low[r] = L.fifth(x[r][0]), L.fifth(-x[r][0])
                    d = (c[:, G.i] != c[:, G.j]) * 1. - (e[:, G.i] != e[:, G.j]); slope = L.expected(F[h], y[h], G)
                    for f, q in (('favored', up), ('least favored', low), ('all swaps', np.ones_like(up))): put('learned', f, data, p, use, 100 * slope * (q * x)[o].sum() / q[o].sum(), 100 * (q * d)[o].sum() / q[o].sum())
        say(f'第四部分，表 I，{data} 完成')
    save('table1.csv', rows)

# ---------- statistics ----------
PRIMARY = dict(A=('wait', 'five', 'changed'), B=('wait, five', 'five', 'right')); FLOOR, EXTRA, FIT = -.5, .15, (.75, 1.25)          # smallest acceptable difference in accuracy, largest acceptable share of extra changes, limits for recorded / expected
def results():
    Z = {name: read(f'{name}.csv') for name in ('observed', 'predicted', 'sums', 'predicted_sums', 'windows', 'random', 'table1')}; G = {}
    for name in ('observed', 'predicted'):
        for r in Z[name]: G.setdefault((name, r['dataset'], r['version'], r['rule'], r['weights']), {})[int(r['person']), r['night']] = r
    def grid(name, d, second, rule, w, q): x = G[name, d, VERSIONS[d][second], rule, w]; P, N = (list(dict.fromkeys(z[i] for z in x)) for i in (0, 1)); return np.array([[x[p, u][q] for u in N] for p in P])
    def contrast(name, second, a, b, q):
        X = {d: grid(name, d, second, *a, q) - grid(name, d, second, *b, q) for d in PAIRS}; r = dict(attention=R.estimate([X[d] for d in MAIN]), **{d: R.estimate([X[d]]) for d in PAIRS})
        for d in PAIRS: r[d].update(people_below=int((np.nanmean(X[d], 1) < 0).sum()), people=len(X[d]))
        return r
    S = {}
    for name in ('observed', 'predicted'):
        for second in (0, 1):
            s = S.setdefault(name, {})['second scores' if second else 'first scores'] = dict(means={}, contrasts={})
            for d in PAIRS:
                for rule, w in dict.fromkeys(q[3:] for q in G if q[:2] == (name, d)): s['means'][f'{d}|{rule}|{w}'] = dict({q: float(np.nanmean(grid(name, d, second, rule, w, q))) for q in ('changes', 'changed', 'dropped', 'lost', 'right', 'used')}, saved=100 * float(grid(name, d, second, rule, w, 'changed').mean() / grid(name, d, second, 'all', 'equal', 'changed').mean() - 1))
            for a, b in [(('wait', 'equal'), ('five', 'equal')), (('wait, five', 'equal'), ('five', 'equal')), (('five', 'equal'), ('all', 'equal'))] + [((r, 'equal'), ('all', 'equal')) for r in RULES if r.startswith('wait')] + [((r, 'half'), (r, 'equal')) for r in FOUR]: s['contrasts'][f'{a[0]}, {a[1]} - {b[0]}, {b[1]}'] = {q: contrast(name, second, a, b, q) for q in ('changed', 'right', 'dropped', 'lost')}
    o, m = S['observed']['first scores'], S['predicted']['first scores']; J = {j: o['contrasts'][f'{a}, equal - {b}, equal'][q]['attention'] for j, (a, b, q) in PRIMARY.items()}; small = min(J, key=lambda j: J[j]['p']); holm = {j: min(1., 2 * r['p']) if j == small else max(min(1., 2 * J[small]['p']), r['p']) for j, r in J.items()}
    word = lambda r, h: 'not distinguished' if h >= .05 else 'less' if max(r['each']) < 0 else 'more' if min(r['each']) > 0 else 'datasets disagree'; V = {j: dict(J[j], holm=holm[j], verdict=word(J[j], holm[j])) for j in J}
    acc, extra = o['contrasts']['wait, equal - five, equal']['right']['attention'], o['contrasts']['wait, five, equal - five, equal']['changed']['attention']; five = float(np.mean([o['means'][f'{d}|five|equal']['changed'] for d in MAIN]))
    V['A'].update(accuracy=acc, accuracy_kept=acc['lo'] > FLOOR, recommended=V['A']['verdict'] == 'less' and acc['lo'] > FLOOR); V['B'].update(extra=extra, limit=EXTRA * five, few_extra=extra['hi'] < EXTRA * five, recommended=V['B']['verdict'] == 'more' and extra['hi'] < EXTRA * five)
    V['size'] = {f'{d}|{rule}': dict(recorded=a, expected=b, ratio=a / b, fits=FIT[0] <= a / b <= FIT[1]) for d in PAIRS for rule in ('wait', 'wait, five') for a, b in [[x['means'][f'{d}|{rule}|equal']['saved'] for x in (o, m)]]}; S['verdicts'] = V; S['Theorem A'] = json.loads((OUT / 'order.json').read_text())
    near = json.loads((OUT / 'near90.json').read_text()); T = {}
    for name in ('sums', 'predicted_sums'):
        x = {(r['dataset'], int(r['person']), int(r['windows']), r['rule'], r['weights']): r for r in Z[name]}; people = {d: sorted({q[1] for q in x if q[0] == d}) for d in PAIRS}
        for d in PAIRS:
            for label, who in [(str(t), [(p, t) for p in people[d]]) for t in TIMES] + [('near 90%', [(int(p), t) for p, t in near.get(d, {}).items()])]:
                if who:
                    get = lambda rule, w, q: np.array([x[d, p, t, rule, w][q] for p, t in who]); base = get('all', 'equal', 'changed'); T.setdefault(name, {})[f'{d}|{label}'] = {f'{rule}|{w}': dict(changed=float(c.mean()), saved=100 * float(c.mean() / base.mean() - 1), saved_against_equal=100 * float(c.mean() / get(rule, 'equal', 'changed').mean() - 1), right=float(get(rule, w, 'right').mean()), accuracy=float((get(rule, w, 'right') - get('all', 'equal', 'right')).mean()), **({'people': {str(p): [t, float(get(rule, w, 'right')[i]), 100 * float(c[i] / base[i] - 1) if base[i] else None] for i, (p, t) in enumerate(who)}} if label == 'near 90%' else {})) for rule in FOUR for w in ('equal', 'half') for c in [get(rule, w, 'changed')]}
    S['sums'] = T; avg = lambda rows, q: float(np.mean([r[q] for r in rows])); S['windows'] = {}
    for key in dict.fromkeys((r['dataset'], r['version'], r['pairs']) for r in Z['windows']):
        x = [r for r in Z['windows'] if (r['dataset'], r['version'], r['pairs']) == key]; K = 2 if key[0] == 'two-talker' else 4; S['windows']['|'.join(key)] = dict({q: avg(x, q) for q in x[0] if q not in ('dataset', 'version', 'pairs', 'person')}, choice_window_if_rivals_alike=float(np.mean([100 - r['both_right'] - r['both_wrong'] / (K - 1) for r in x])), more_than_contacts=sum(r['hit_window'] > r['hit_contacts'] for r in x), people=len(x))
    S['random weights'] = {}
    for d in PAIRS:
        for v in VERSIONS[d]:
            x = [r for r in Z['random'] if (r['dataset'], r['version']) == (d, v)]; P = sorted({r['person'] for r in x}); f = lambda rule, q: np.array([np.mean([r[q] for r in x if r['rule'] == rule and r['person'] == p]) for p in P])
            for rule in ('random', 'favoring'): D = {q: f('equal', q) - f(rule, q) for q in ('changed', 'model', 'model_other_half')}; S['random weights'][f'{d}|{v}|{rule}'] = dict({q: float(z.mean()) for q, z in D.items()}, ratio=float(D['changed'].mean() / D['model'].mean()), ratio_other_half=float(D['changed'].mean() / D['model_other_half'].mean()), people_below=int((D['changed'] < 0).sum()), people_below_in_model=int((D['model'] < 0).sum()), people=len(P))
    S['Table I'] = {}
    for test, outcome in dict.fromkeys((r['test'], r['outcome']) for r in Z['table1']):
        x = [r for r in Z['table1'] if (r['test'], r['outcome']) == (test, outcome)]; D = list(dict.fromkeys(r['dataset'] for r in x)); f = lambda d, use, q: float(np.mean([r[q] for r in x if r['dataset'] == d and (r['use'] > 0) == use])); S['Table I'][f'{test}|{outcome}'] = {('other half' if use else 'all windows'): dict(model=float(np.mean([f(d, use, 'model') for d in D])), recorded=float(np.mean([f(d, use, 'seen') for d in D])), **{d: [f(d, use, 'model'), f(d, use, 'seen')] for d in D}) for use in (False, True)}
    (OUT / 'results.json').write_text(json.dumps(S, indent=1)); report(S); say('统计完成')
def report(S):
    f = lambda r: '%+.3f [%+.3f, %+.3f]' % (r['mean'], r['lo'], r['hi']); o = S['observed']['first scores']; m = S['predicted']['first scores']
    for d in PAIRS:
        print(f'\n{d}: changes of the layout, pairs in use | changed choices per window and night (against all at once; model) | accuracy (against all at once; model) | lost correct choices, %')
        for q, x in o['means'].items():
            if q.startswith(d + '|'): e, b, g = m['means'][q], o['means'][f'{d}|all|equal'], m['means'][f'{d}|all|equal']; print('   %-22s %.2f %.2f | %.3f (%+.1f%%; %+.1f%%) | %.2f (%+.2f; %+.2f) | %.2f' % (q[len(d) + 1:], x['changes'], x['used'], x['changed'], x['saved'], e['saved'], x['right'], x['right'] - b['right'], e['right'] - g['right'], x['lost']))
    for second in ('first scores', 'second scores'):
        print('\ncontrasts,', second)
        for c, x in S['observed'][second]['contrasts'].items():
            for q, r in x.items(): print('   %-34s %-8s attention %s p %.1e (model %+.3f) | %s' % (c, q, f(r['attention']), r['attention']['p'], S['predicted'][second]['contrasts'][c][q]['attention']['mean'], ' | '.join('%s %s, fewer for %d of %d' % (d, f(r[d]), r[d]['people_below'], r[d]['people']) for d in PAIRS)))
    print('\nTheorem A holds in all', S['Theorem A']); print('verdicts', json.dumps(S['verdicts'], indent=1))
    for q, x in S['sums']['sums'].items(): e = S['sums']['predicted_sums'][q]; print('sums of windows, %-26s' % q, 'accuracy %.1f (model %.1f), changed %.3f (%.3f)' % (x['all|equal']['right'], e['all|equal']['right'], x['all|equal']['changed'], e['all|equal']['changed']), '|', ' | '.join('%s %+.1f%% (%+.1f%%), accuracy %+.2f (%+.2f)' % (r, x[r + '|equal']['saved'], e[r + '|equal']['saved'], x[r + '|equal']['accuracy'], e[r + '|equal']['accuracy']) for r in FOUR[1:]), '| new arrivals half:', ', '.join('%s %+.1f%% (%+.1f%%)' % (r, x[r + '|half']['saved_against_equal'], e[r + '|half']['saved_against_equal']) for r in FOUR[1:]))
    for q in S['sums']['sums']:
        if q.endswith('near 90%'): print('  ', q, 'person: windows, accuracy, saved |', {r: S['sums']['sums'][q][r + '|equal']['people'] for r in FOUR})
    for title in ('windows', 'random weights', 'Table I'):
        print('\n' + title)
        for q, x in S[title].items(): print('  ', q, {a: b if isinstance(b, (int, dict)) else round(b, 3) for a, b in x.items()})

if __name__ == '__main__':
    what, n = sys.argv[1], int((sys.argv + ['0'])[2]); assert torch.cuda.is_available()
    if what == 'layouts': layouts()
    elif what == 'results': results()
    else: R.inputs(); {('predict', 1): lambda: part1(True), ('predict', 2): lambda: part2(True), ('run', 1): lambda: part1(False), ('run', 2): lambda: part2(False), ('run', 3): part3, ('run', 4): part4a, ('run', 5): part4b}[what, n]()
