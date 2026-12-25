"""Part 2: replay of stored decisions under the failures recorded in real nights. See protocol-2.zh-CN.md.
python -I -B replay.py layouts   layouts of every night from states.csv alone -> layouts.npz, policy.json
python -I -B replay.py predict   what the model expects from equal-weight scores and the recorded failures -> predicted.csv, predictions.json
python -I -B replay.py run       decisions under the recorded failures (GPU, computed twice) -> observed.csv, results.json
Runs on ys. DATA: folder with the stored scores; OUT: folder of states.csv and the results; STATUS: file for progress lines; FAKE=1: made-up scores, never the stored ones."""
import sys, os, csv, json, time, hashlib, itertools, numpy as np
from pathlib import Path
from scipy.special import ndtr, owens_t
from scipy.stats import t as student
HERE = Path(__file__).resolve().parent; OUT, DATA, FAKE = Path(os.environ.get('OUT', HERE)), Path(os.environ.get('DATA', HERE / 'data')), bool(os.environ.get('FAKE'))
SHA = {'nemar_control.npz': '5fd5a9cd8074ea1b225fae4475d1e69b9a0391c060b076b49829e60ff1fda3a2', 'two_scores.npz': 'eb9bc48d34fe4b9ab57b5273abff94e0658fb99cdb060514baf7898ad0be00e8', 'mi_scores.npz': '0974b2d4e9866985ae4fb8a9ba086fb962f589997fc3706239ccea9de2e21fbb'}
k, DRAWS, SEED, LONG = 4, int(os.environ.get('DRAWS', 200)), 2026122304, 24                  # pairs per subset, random choices of start and spares per night, shortest night in blocks of ten minutes
SITES = ('1', '2', '3', '4', '4A', '4B', '5', '6', '7', '8')                                 # ten positions in the order of the stored pairs; the two-talker set has the first nine
VERSIONS = {'four-talker': ('original', 'refit'), 'two-talker': ('own', 'shared'), 'motor imagery': ('all', 'clean')}; PAIRS = {'four-talker': 10, 'two-talker': 9, 'motor imagery': 10}; MAIN = ('four-talker', 'two-talker')
#            states, both ears needed, pairs in use, second versions of the scores too, rules
SETTINGS = {'main': ('published', True, 5, True, ('equal', 'spares', 'newcomers', 'late', 'newcomers x0.75', 'newcomers x0.25', 'newcomers x0')), 'six pairs': ('published', True, 6, False, ('equal', 'spares', 'newcomers')), 'seven pairs': ('published', True, 7, False, ('equal', 'spares', 'newcomers')), 'eight pairs': ('published', True, 8, False, ('equal', 'spares', 'newcomers')), 'all that work': ('published', True, 10, False, ('equal', 'spares', 'newcomers')), 'left ear': ('published', False, 6, False, ('equal', 'spares', 'newcomers')), 'strict': ('strict', True, 5, False, ('equal', 'spares', 'newcomers')), 'random positions': ('published', True, 5, False, ('equal', 'spares', 'newcomers', 'late'))}
FACTOR = {'newcomers x0.75': .75, 'newcomers x0.25': .25, 'newcomers x0': 0.}; KINDS = ('swap', 'loss', 'gain')
def say(text):
    print(text, flush=True); f = os.environ.get('STATUS')
    if f:
        with open(f, 'a') as h: h.write(time.strftime('%H:%M:%S ') + '真实夜间失效，第二步：' + text + '\n')
def bits(x): return np.bitwise_count(np.asarray(x, np.int64)).astype(int)

# ---------- layouts during the nights ----------
def nights(version, both):               # working pairs [blocks, 10] of every night that is long enough
    R = {}
    for r in csv.DictReader(open(OUT / 'states.csv')):
        if r['version'] == version: R.setdefault(r['person'], []).append([r['L' + s] == '1' and (not both or s in ('4A', '4B') or r['R' + s] == '1') for s in SITES])
    return {p: np.array(v) for p, v in R.items() if len(v) >= LONG}
def walk(G, M, g):                       # layout of every block as a bit mask. The night starts with the first block in which four pairs work. A pair in use is replaced only when it fails, by a random idle pair that works; with none idle the layout shrinks, and it grows again when a pair recovers
    t = np.flatnonzero(G.sum(1) >= k)
    if not len(t): return np.zeros(0, np.int64)
    a = np.flatnonzero(G[t[0]]); A = set(g.choice(a, min(M, len(a)), replace=False).tolist()); out = [A]
    for row in G[t[0] + 1:]:
        A = {i for i in A if row[i]}; idle = [i for i in np.flatnonzero(row).tolist() if i not in A]; n = min(M - len(A), len(idle))
        if n > 0: A = A | set(g.choice(idle, n, replace=False).tolist())
        out.append(A)
    return np.array([sum(1 << i for i in A) for A in out], np.int64)
def lighter(w):                          # pairs that count less in every block: outside the first layout; arrived in the latest change; joined at any time after the start
    H, N, L = w & ~w[0], np.zeros_like(w), np.zeros_like(w); old = w[0]
    for t in range(1, len(w)): N[t] = N[t - 1] if w[t] == w[t - 1] else w[t] & ~w[t - 1]; old = old & w[t]; L[t] = w[t] & ~old
    return dict(equal=np.zeros_like(w), spares=H, newcomers=N, late=L)
def layouts():
    keep = {}
    for s, (name, (version, both, M, _, _)) in enumerate(SETTINGS.items()):
        for n in (10, 9):
            for i, (p, G) in enumerate(nights(version, both).items()):
                g = np.random.default_rng([SEED, s, n, i]); at = np.array([g.permutation(n) if name == 'random positions' else np.arange(n) for _ in range(DRAWS)]); keep[f'{name}|{n}|{p}'] = np.array([walk(G[:, a], M, g) for a in at], np.int16)   # random positions: in every draw the recorded positions are assigned to the stored pairs at random
                if name == 'random positions': keep[f'recorded position of every pair|{n}|{p}'] = at.astype(np.int8)
    np.savez_compressed(OUT / 'layouts.npz', **keep); (OUT / 'policy.json').write_text(json.dumps(policy(keep), indent=1)); say('布局过程已生成')
def policy(Z):                           # how the layouts change. allowed: nights that start with more than M working pairs and have a replacement in most draws (the rule that sets M). A change counts if at least four pairs work before and after
    out = {}
    for name, (version, both, M, _, _) in SETTINGS.items():
        for n in (10, 9):
            G = nights(version, both); kinds, pairs, per, none, allowed = np.zeros(3), 0, [], [], 0
            for p, x in G.items():
                W = Z[f'{name}|{n}|{p}'].astype(np.int64); a, b = W[:, :-1], W[:, 1:]; hit = (a != b) & (bits(a) >= k) & (bits(b) >= k); o, i = bits(a & ~b), bits(b & ~a); swap = hit & (o > 0) & (i > 0); kinds += [swap.sum(), (hit & (i == 0)).sum(), (hit & (o == 0)).sum()]; pairs += (hit & (np.maximum(o, i) == 1)).sum(); per.append(hit.sum() / len(W)); none.append((bits(W) < k).mean() if W.size else 1.); allowed += name != 'random positions' and x[0, :n].sum() > M and swap.any(1).mean() > .5
            out[f'{name}|{n}'] = dict(nights=len(G), allowed=int(allowed), nights_with_changes=int(np.count_nonzero(per)), changes_per_night=float(np.mean(per)), **{q: float(v / kinds.sum()) for q, v in zip(KINDS, kinds)}, one_pair=float(pairs / kinds.sum()), no_decision=float(np.mean(none)))
    return out
def events(name, n, Z):                  # changes and blocks of every night: [night, kind, first change, code before, code after] and [night, code] with counts, for every rule. code = layout + 1024 * lighter pairs. Only blocks in which at least four pairs work can decide
    P = [q.split('|')[2] for q in Z.files if q.startswith(f'{name}|{n}|')]; E, B = {r: [] for r in ('equal', 'spares', 'newcomers', 'late')}, {r: [] for r in ('equal', 'spares', 'newcomers', 'late')}
    for i, p in enumerate(P):
        for w in Z[f'{name}|{n}|{p}'].astype(np.int64):
            if not len(w): continue
            can = bits(w) >= k; t = np.flatnonzero((w[1:] != w[:-1]) & can[1:] & can[:-1]) + 1; out, new = bits(w[t - 1] & ~w[t]) > 0, bits(w[t] & ~w[t - 1]) > 0; kind = np.where(out & new, 0, np.where(out, 1, 2)); first = np.zeros(len(t), int); first[:1] = 1
            for r, x in lighter(w).items(): c = w + 1024 * x; E[r].append(np.stack((np.full(len(t), i), kind, first, c[t - 1], c[t]), 1)); B[r].append(np.stack((np.full(can.sum(), i), c[can]), 1))
    return P, {r: np.unique(np.concatenate(v), axis=0, return_counts=True) for r, v in E.items()}, {r: np.unique(np.concatenate(v), axis=0, return_counts=True) for r, v in B.items()}
def base(rule): return rule.split(' x')[0], FACTOR.get(rule, .5)

# ---------- subsets, weights, scores ----------
GEO = {n: (S := np.array([sum(1 << i for i in s) for s in itertools.combinations(range(n), k)], np.int64), bits(S[:, None] & S)) for n in (9, 10)}
def weights(code, z, n):                 # weight of every subset of four pairs: product of the weights of its pairs (z for lighter pairs), scaled to sum to one in the layout
    S = GEO[n][0]; a, r = code[:, None] & 1023, code[:, None] >> 10; inside = (S & ~a) == 0; w = inside * np.power(float(z), bits(S & r)); t = w.sum(1, keepdims=True); w = np.where(t > 0, w, inside); return w / w.sum(1, keepdims=True)   # if no subset is left without newcomers, they count fully
def people(data, v):                     # scores [windows, subsets, candidates] and target of every person
    i = VERSIONS[data].index(v)
    if data == 'four-talker': z = np.load(DATA / 'nemar_control.npz'); t = np.nonzero(z['ok'][i])[0]; return [(z['F'][i][t[t // 40 == p]].astype(float), np.zeros((t // 40 == p).sum(), int)) for p in range(16)]
    if data == 'motor imagery': z = np.load(DATA / 'mi_scores.npz'); return [(z[f'{v}_{p}_day2'][:, :210].astype(float), z[f'{v}_{p}_day2_y'].astype(int)) for p in range(1, 10)]
    q = [a for a, c in enumerate(c for m in range(4, 9) for c in itertools.combinations(range(9), m)) if len(c) == 4]; z = np.load(DATA / 'two_scores.npz')[v][q][:, :, :, :, 0].astype(float).reshape(126, 15, 60, 2); return [(z[:, p].transpose(1, 0, 2), np.zeros(60, int)) for p in range(15)]
def inputs(): real = {f: hashlib.sha256((DATA / f).read_bytes()).hexdigest() == h for f, h in SHA.items()}; assert not any(real.values()) if FAKE else all(real.values()), 'made-up data must not touch the stored scores; stored scores must be the locked ones'

# ---------- model ----------
def variances(F, y, O):                  # covariance of the scores of two subsets by the number of pairs they share, after removal of the target's mean lead
    n, _, K = F.shape; t = F[np.arange(n), :, y]; lead = (t - (F.sum(2) - t) / (K - 1)).mean(); M = np.full((n, 1, K), -lead / K); M[np.arange(n), 0, y] += lead; X = (F - F.mean(2, keepdims=True) - M).transpose(1, 0, 2).reshape(len(O), -1) / np.sqrt(n * (K - 1)); C = X @ X.T; return np.array([C[O == h].mean() for h in range(k + 1)]), lead
NODE, NW = np.polynomial.hermite_e.hermegauss(40); NW = NW / NW.sum(); U_, Z_ = np.meshgrid(NODE, NODE, indexing='ij')
def model(q, c, lead, K):                # q [cases, 3, 5]: sums of products of weights by the number of shared pairs, for before, after and both. The target leads every rival by the same mean. Rate of changed choices, accuracy after, right before and wrong after, accuracy before
    va, vb, ab = (q[:, j] @ c for j in range(3)); r = np.clip(ab / np.sqrt(va * vb), -1 + 1e-9, 1 - 1e-9)[:, None, None]; s = np.sqrt(1 - r * r); A, B = (lead / np.sqrt(v)[:, None, None] for v in (va, vb)); V = r * U_ + s * Z_
    def both(h, g): h, g = (np.where(z == 0, 1e-200, z) for z in np.broadcast_arrays(h, g)); return (ndtr(h) + ndtr(g) - ((h > 0) != (g > 0))) / 2 - owens_t(h, (g - r * h) / (h * s)) - owens_t(g, (h - r * g) / (g * s))
    I = lambda f: np.einsum('a,sab,b->s', NW, f, NW); hit = I(both(U_ + A, V + B) ** (K - 1)); acc = lambda v: (ndtr(NODE[:, None] + lead / np.sqrt(v)) ** (K - 1) * NW[:, None]).sum(0); return 100 * (1 - hit - (K - 1) * I(both(U_ - A, V - B) * both(U_, V) ** (K - 2))), 100 * acc(vb), 100 * (acc(va) - hit), 100 * acc(va)
def cases(a, b):                         # positions are alike in the model, so a change is described by eight counts: staying pairs by lighter before / after, leaving and arriving pairs by lighter
    A, ra, B, rb = a & 1023, a >> 10, b & 1023, b >> 10; s = A & B; return np.stack([bits(s & ~ra & ~rb), bits(s & ~ra & rb), bits(s & ra & ~rb), bits(s & ra & rb), bits(A & ~B & ~ra), bits(A & ~B & ra), bits(B & ~A & ~rb), bits(B & ~A & rb)], 1)
def table(T, z, n):
    a, b = [], []
    for c in T:
        i = iter(range(n)); q = [sum(1 << next(i) for _ in range(m)) for m in c]; a.append(q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + 1024 * (q[2] + q[3] + q[5])); b.append(q[0] + q[1] + q[2] + q[3] + q[6] + q[7] + 1024 * (q[1] + q[3] + q[7]))
    O = GEO[n][1]; A, B = weights(np.array(a), z, n), weights(np.array(b), z, n); return np.stack([np.stack([((p @ (O == h)) * q).sum(1) for h in range(k + 1)], 1) for p, q in ((A, A), (B, B), (A, B))], 1)

# ---------- one person ----------
def gather(P, ev, bl, value, right, lost, before):   # means per night: changed choices per change, by kind of change and for the first change; accuracy over the time in which a decision is possible; post-swap error (lost): share of the choices right before a change that are wrong after it
    (e, c), (b, m) = ev, bl; I = len(P); s = lambda w, x=1.: np.bincount(e[:, 0], w * x, I); r = dict(changed=s(c, value) / np.maximum(s(c), 1), changes=s(c) / DRAWS, right=np.bincount(b[:, 0], m * right, I) / np.maximum(np.bincount(b[:, 0], m, I), 1))
    for j, q in enumerate(KINDS): w = c * (e[:, 1] == j); r[q], r['n ' + q] = s(w, value) / np.maximum(s(w), 1), s(w) / DRAWS
    r['lost'] = 100 * s(c, lost) / np.maximum(s(c, before), 1e-9); w = c * e[:, 2]; r['first'], r['n first'] = s(w, value) / np.maximum(s(w), 1), s(w) / DRAWS; return r
def expected(F, y, n, ev, bl, rule):
    r, z = base(rule); T, at = np.unique(np.concatenate((cases(ev[r][0][:, 3], ev[r][0][:, 4]), cases(bl[r][0][:, 1], bl[r][0][:, 1]))), axis=0, return_inverse=True); ch, right, lost, before = model(table(T, z, n), *variances(F, y, GEO[n][1]), F.shape[2]); at = at.reshape(-1); m = len(ev[r][0]); return ch[at[:m]], right[at[m:]], lost[at[:m]], before[at[:m]]
def decide(F, codes, z, n):              # choice of every window for every weighting; on the GPU, twice in different order, because the memory of ys may fail without a message
    import torch; W = weights(codes, z, n); X = torch.as_tensor(np.ascontiguousarray(F.transpose(1, 0, 2).reshape(F.shape[1], -1)), device='cuda'); out = []
    for order in (np.arange(len(W)), np.arange(len(W))[::-1]):
        c = np.empty((len(W), len(F)), np.int8)
        for a in range(0, len(W), 2000 if len(out) else 1500):
            i = order[a:a + (2000 if len(out) else 1500)]; s = (torch.as_tensor(W[i], device='cuda') @ X).reshape(len(i), *F.shape[::2]); top = s.topk(2, -1); assert float((top.values[..., 0] - top.values[..., 1]).min()) > 1e-12, 'tie'; c[i] = top.indices[..., 0].cpu().numpy()
        out.append(c)
    time.sleep(.005); assert (out[0] == out[1]).all(), 'the two calculations differ'; return out[0]
def seen(F, y, n, ev, bl, rule):
    r, z = base(rule); e, b = ev[r][0], bl[r][0]; codes = np.unique(np.concatenate((e[:, 3], e[:, 4], b[:, 1]))); c = decide(F, codes, z, n); i = lambda x: np.searchsorted(codes, x); x, w = c[i(e[:, 3])], c[i(e[:, 4])]; return 100 * (x != w).mean(1), 100 * (c[i(b[:, 1])] == y).mean(1), 100 * ((x == y) & (w != y)).mean(1), 100 * (x == y).mean(1)
def second(n, m):                        # two single replacements in a row from every start: then either the pair that failed first comes back or the unused pair comes in
    out = {'returns': [], 'unused': []}
    for a in itertools.combinations(range(n), m):
        idle = [i for i in range(n) if i not in a]
        for x in a:
            for q in idle:
                b = [i for i in a if i != x] + [q]
                for y in b:
                    for name, w in (('returns', x), ('unused', [i for i in idle if i != q][0])): out[name].append([sum(1 << i for i in s) for s in (a, b, [i for i in b if i != y] + [w])])
    return {q: np.array(v, np.int64) for q, v in out.items()}
def rows(find):                          # every dataset, version, setting, person, rule and night
    Z = np.load(OUT / 'layouts.npz'); PLAN = {n: {s: events(s, n, Z) for s in SETTINGS} for n in (10, 9)}; R, R2 = [], []
    for data in VERSIONS:
        n = PAIRS[data]; plan = PLAN[n]; L = second(n, 7 if n == 9 else 8)
        for v in VERSIONS[data]:
            for i, (F, y) in enumerate(people(data, v)):
                for s, (_, _, _, more, rules) in SETTINGS.items():
                    if v != VERSIONS[data][0] and not more: continue
                    P, ev, bl = plan[s]
                    for rule in rules:
                        g = gather(P, ev[base(rule)[0]], bl[base(rule)[0]], *find(F, y, n, ev, bl, rule)); R += [dict(dataset=data, version=v, setting=s, person=i + 1, night=p, rule=rule, **{q: float(x[j]) for q, x in g.items()}) for j, p in enumerate(P)]
                if v == VERSIONS[data][0]:
                    for q, w in L.items():
                        for rule in ('equal', 'spares', 'newcomers'):
                            a, b, c = w.T; lb, lc = dict(equal=(0 * b, 0 * c), spares=(b & ~a, c & ~a), newcomers=(b & ~a, c & ~b))[rule]; e = np.stack((0 * b, 0 * b, 0 * b, b + 1024 * lb, c + 1024 * lc), 1); fake = {base(rule)[0]: (e, np.ones(len(e)))}; R2.append(dict(dataset=data, person=i + 1, then=q, rule=rule, changed=float(find(F, y, n, fake, {base(rule)[0]: (e[:, [0, 4]], np.ones(len(e)))}, rule)[0].mean())))
        say(f'{data} 完成')
    return R, R2

# ---------- statistics ----------
def estimate(parts):                     # parts: one array [people, nights] of differences per dataset, a night without a change is nan; datasets count alike. Nights and people are both random and crossed: the variance is the sum of both parts, which counts their interaction twice and is therefore cautious; t with Satterthwaite's degrees of freedom
    J = len(parts); psi = np.zeros(parts[0].shape[1]); used = np.zeros(len(psi), bool); D, VL = [], []
    for X in parts: m = ~np.isnan(X).any(0); c = X[:, m].mean(0); D.append(c.mean()); psi[m] += (c - c.mean()) / m.sum() / J; used |= m; p = X[:, m].mean(1); VL.append(p.var(ddof=1) / len(p) / J ** 2)
    n = used.sum(); VN = n / (n - 1) * (psi ** 2).sum(); V = VN + sum(VL); d = float(np.mean(D))
    if V == 0: return dict(mean=d, lo=d, hi=d, p=1., df=float(n - 1), nights=int(n), se_nights=0., se_people=0., each=[float(x) for x in D])                # two rules that never differ
    df = V ** 2 / (VN ** 2 / (n - 1) + sum(v ** 2 / (len(X) - 1) for v, X in zip(VL, parts))); h = student.ppf(.975, df) * V ** .5; return dict(mean=d, lo=float(d - h), hi=float(d + h), p=float(2 * student.sf(abs(d) / V ** .5, df)), df=float(df), nights=int(n), se_nights=float(VN ** .5), se_people=float(sum(VL) ** .5), each=[float(x) for x in D])
def summary(R, R2):
    I = {}
    for r in R: I.setdefault((r['dataset'], r['version'], r['setting'], r['rule']), []).append(r)
    def grid(data, v, s, rule, q, count): x = I[data, v, s, rule]; P = sorted({r['person'] for r in x}); N = list(dict.fromkeys(r['night'] for r in x)); A = np.full((len(P), len(N)), np.nan); [A.__setitem__((r['person'] - 1, N.index(r['night'])), r[q]) for r in x if r[count] > 0]; return A
    COUNT = dict(changed='changes', right='changes', lost='changes', swap='n swap', loss='n loss', gain='n gain', first='n first'); out = {}
    def contrast(s, a, b, q, second_version=False):
        X = {d: (lambda v: grid(d, v, s, a, q, COUNT[q]) - (grid(d, v, s, b, q, COUNT[q]) if b else 0))(VERSIONS[d][second_version]) for d in VERSIONS}
        r = dict(both=estimate([X[d] for d in MAIN]), **{d: estimate([X[d]]) for d in VERSIONS})
        for d in VERSIONS: m = ~np.isnan(X[d]).any(0); r[d].update(people_below=int((X[d][:, m].mean(1) < 0).sum()), people=len(X[d]), nights_below=int((X[d][:, m].mean(0) < 0).sum()))
        return r
    for s, (_, _, _, more, rules) in SETTINGS.items():
        for q in COUNT:
            for w in ((False, True) if more else (False,)):
                name = s + (' (second scores)' if w else ''); out.setdefault(name, {}).setdefault(q, {})['equal'] = contrast(s, 'equal', None, q, w)
                for a, b in [(r, 'equal') for r in rules[1:]] + [('newcomers', 'spares')] + [('newcomers', 'late')] * ('late' in rules): out[name][q][f'{a} - {b}'] = contrast(s, a, b, q, w)
    two = {}
    for d in VERSIONS:
        for q in ('returns', 'unused'):
            x = {r: np.array([z['changed'] for z in R2 if (z['dataset'], z['then'], z['rule']) == (d, q, r)]) for r in ('equal', 'spares', 'newcomers')}
            for a in ('spares', 'newcomers'): e = x[a] - x['equal']; h = student.ppf(.975, len(e) - 1) * e.std(ddof=1) / len(e) ** .5; two[f'{d}|{q}|{a} - equal'] = dict(mean=float(e.mean()), lo=float(e.mean() - h), hi=float(e.mean() + h), people_below=int((e < 0).sum()), people=len(e), equal=float(x['equal'].mean()))
    out['second replacement'] = two; tot = {}
    for r in R:
        if r['setting'] == 'main': tot.setdefault((r['dataset'], r['version'], r['rule']), []).append(r['changes'] * r['changed'] / 100)
    out['changed choices per window and night'] = {'|'.join(q): float(np.mean(v)) for q, v in tot.items()}; return out                                                  # all nights, those without a change included
PRIMARY = dict(A=('spares', 'equal'), B=('newcomers', 'equal'), C=('newcomers', 'spares'))
def verdicts(S, X):                      # as in the protocol; S observed, X expected by the model
    q = {j: S['main']['changed']['%s - %s' % c] for j, c in PRIMARY.items()}; holm, top = {}, 0.
    for i, j in enumerate(sorted(q, key=lambda j: q[j]['both']['p'])): top = max(top, min(1., (len(q) - i) * q[j]['both']['p'])); holm[j] = top
    word = lambda r, h: 'fewer' if h < .05 and max(r['each']) < 0 else 'more' if h < .05 and min(r['each']) > 0 else 'datasets disagree' if h < .05 else 'not distinguished'; V = {j: dict(holm=holm[j], verdict=word(r['both'], holm[j]), in_both=all(r[d]['hi'] < 0 for d in MAIN)) for j, r in q.items()}
    for j in 'AB': c = '%s - %s' % PRIMARY[j]; a = S['main']['right'][c]['both']; ratio = {d: q[j][d]['mean'] / X['main']['changed'][c][d]['mean'] for d in MAIN}; V[j].update(accuracy={q: a[q] for q in ('mean', 'lo', 'hi')}, loss_below_half_a_point=a['lo'] > -.5, slightly_lower=a['hi'] < 0, ratio=ratio, fits={d: .75 <= r <= 1.25 for d, r in ratio.items()})
    return V
def save(name, R):
    with open(OUT / name, 'w', newline='') as f: w = csv.DictWriter(f, R[0].keys()); w.writeheader(); w.writerows(R)
def report(S):
    f = lambda r: '%+.2f [%+.2f, %+.2f]' % (r['mean'], r['lo'], r['hi'])
    for s, x in S.items():
        if s == 'changed choices per window and night': print('\n' + s, x); continue
        if s == 'second replacement': print('\nsecond replacement:', *(f'\n  {q}: {f(r)}, fewer in {r["people_below"]} of {r["people"]}, equal {r["equal"]:.2f}' for q, r in x.items())); continue
        print(f'\n== {s}')
        for q in x:
            print(f'  {q:8s} equal:', ' | '.join(f'{d} {x[q]["equal"][d]["mean"]:.2f}' for d in VERSIONS))
            for c, r in x[q].items():
                if c != 'equal': print(f'    {c:26s} attention {f(r["both"])} p={r["both"]["p"]:.1e} |', ' | '.join(f'{d} {f(r[d])} people {r[d]["people_below"]}/{r[d]["people"]} nights {r[d]["nights_below"]}/{r[d]["nights"]}' for d in VERSIONS))
if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'layouts': layouts()
    else:
        inputs(); R, R2 = rows(expected if what == 'predict' else seen); S = summary(R, R2); a, b, c = ('predicted.csv', 'predicted_second.csv', 'predictions.json') if what == 'predict' else ('observed.csv', 'observed_second.csv', 'results.json'); save(a, R); save(b, R2); report(S)
        if what == 'run': S['verdicts'] = verdicts(S, json.loads((OUT / 'predictions.json').read_text())); print(json.dumps(S['verdicts'], indent=1))
        (OUT / c).write_text(json.dumps(S, indent=1)); say('模型预测完成' if what == 'predict' else '重放完成')
