"""A recovered contact returns only in a window in which the old and the new layout choose the same candidate ("agreed return"). How many changed choices of the stored replays are left? See protocol.zh-CN.md.
No new data and no new layouts: every change of layout of the 17 and the 79 nights is split into what failed and what came back.

python -I -B agree.py predict   what the model expects from equal-weight scores, without any decision -> expected.npz, kinds.json
python -I -B agree.py run       stored decisions, on the GPU, computed twice -> observed.npz
python -I -B agree.py results   means and intervals -> results.json

Runs on ys, one process. EXPERIMENTS: folder of the earlier experiments; DATA: stored scores; OUT: results; STATUS: file for progress lines; FAKE=1: made-up scores, never the stored ones."""
import sys, os, csv, json, time, hashlib, importlib.util
import numpy as np, torch
from pathlib import Path

HERE = Path(__file__).resolve().parent
E, OUT, FAKE = Path(os.environ.get('EXPERIMENTS', HERE.parent)), Path(os.environ.get('OUT', HERE)), bool(os.environ.get('FAKE'))
WAIT, HOME = E / '2026-12-23-when-to-change', E / '2026-12-23-home-nights'
LOCKED = {WAIT / 'waiting.py': 'e062c7cee1d87bb54c6dbcc86bb2713428c48a721acae954463d5485518993c4', WAIT / 'waiting.npz': '5b79bf6edaa9ae9aaf3afeffb1e680e8e3fcc779571e2b778158cf22784f81f8',
          HOME / 'home.py': 'c54b8f256ae0c04a2ac6877b1495cc9cb311493080c11e74f39781e32f06e3ae', HOME / 'states.csv': '9315b08380d0e7bea19aa56cbbc14c8e36163f9a4b0d7d0cdc964067107da763', HOME / 'layouts.npz': '90858db7bee3fe2991fc91454836398ac071858cdb807514fc6d9f589b5a7b03'}      # waiting.py checks the files of the 17 nights itself
RULES, WEIGHTS = ('all', 'five', 'wait', 'wait, five'), ('equal', 'half')      # all: every pair that works returns at once (main); the others: the same split for rules that were stored too
PER = 10                                                                       # windows of 60 s in a block of ten minutes


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name): s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


for f, h in LOCKED.items(): assert sha(f) == h, f'{f.name} differs from the locked one'
W, H = module(WAIT / 'waiting.py', 'waiting'), module(HOME / 'home.py', 'home'); W.OUT, H.OUT = WAIT, HOME; R = W.R; k, bits = R.k, R.bits


def say(text):
    print(text, flush=True)
    if os.environ.get('STATUS'):
        with open(os.environ['STATUS'], 'a') as h: h.write(time.strftime('%H:%M:%S ') + '判断一致时才接回：' + text + '\n')


# ---------------------------------------------------------------- changes of layout, split
def middle(e):
    """Layout between the failures and the returns of one change: the pairs in use before and after it, at full weight. From before to middle the change is forced, from middle to after it is a return.
    With fewer than four pairs in the middle no decision is possible without the returning ones, so the whole change counts as forced."""
    a, b = e[:, 1] & 1023, e[:, 2] & 1023; stay = a & b; failed, came = (a & ~b) > 0, (b & ~a) > 0
    return np.where(~failed, e[:, 1], np.where(came & (bits(stay) >= k), stay, e[:, 2]))


def nights(n):
    """For both sets of nights: names, who slept, and for every rule and weighting (changes [night, before, middle, after], number per night, blocks [night, layout], number per night). Layout: bit mask + 1024 x new arrivals at half weight."""
    P, X = W.plans(n, RULES); keep = {}; N, Y, _ = H.plans('pairs', n, keep); Z = np.load(HOME / 'layouts.npz'); assert keep and all(np.array_equal(Z[q], x) for q, x in keep.items()), 'the layouts are not the stored ones'
    put = lambda q: (np.stack((q[0][0][:, 0], q[0][0][:, 1], middle(q[0][0]), q[0][0][:, 2]), 1), q[0][1], *q[1])
    return {'17': (list(P), np.arange(len(P)), {(r, w): put(X[r, w]) for r in RULES for w in WEIGHTS}), '79': (['%03d-%03d' % q[:2] for q in N], np.array([q[0] for q in N]), {(r, w): put(Y[r, w]) for r in RULES for w in WEIGHTS})}


def kinds(plan):
    """Changes per night: failures only, returns only, both with a decision in between, both without."""
    out = {}
    for s, (P, _, X) in plan.items():
        for r in RULES:
            e, a, _, _ = X[r, 'equal']; f, b = e[:, 1] != e[:, 2], e[:, 2] != e[:, 3]; came = ((e[:, 3] & ~e[:, 1]) & 1023) > 0; out[f'{s}|{r}'] = {q: float(a[x].sum() / len(P)) for q, x in dict(failures=f & ~b & ~came, returns=~f & b, both=f & b, both_forced=f & ~b & came).items()}
    return out


def nightly(I, plan, x):
    """Per night, from the shares of the windows for every change and block. cost: share of the decisions of the night that are lost while contacts wait for a window in which both layouts agree, in percentage points."""
    e, a, b, m = plan; s = lambda v: np.bincount(e[:, 0], a * v, I); T = np.bincount(b[:, 0], m, I); T = np.where(T > 0, T, np.nan); back = e[:, 2] != e[:, 3]
    return dict(changes=s(1.), returns=s(back), changed=s(x['changed']), forced=s(x['forced']), refused=s(x['refused']), waited=s(x['waited']), dropped=s(x['dropped']), dropped_forced=s(x['dropped_forced']),
                right=100 * np.bincount(b[:, 0], m * x['right'], I) / T, cost=100 * s(x['loss']) / (PER * T), cost_independent=100 * s(x['gain'] / (1 - x['refused'])) / (PER * T))


# ---------------------------------------------------------------- model
def shapes(plan, memo=[None, None]):
    """Positions are alike in the model: the distinct kinds of pairs of layouts, and where every pair belongs."""
    if memo[0] is not plan:
        L = [np.concatenate([R.cases(e[:, i], e[:, j]) for i, j in ((1, 3), (1, 2), (2, 3))] + [R.cases(b[:, 1], b[:, 1])]) for _, _, X in plan.values() for e, _, b, _ in X.values()]
        T, at = np.unique(np.concatenate(L), axis=0, return_inverse=True); memo[:] = plan, (T, iter_split(at.reshape(-1), L))
    return memo[1]


def iter_split(at, L): return np.split(at, np.cumsum([len(x) for x in L])[:-1])


def expected(F, y, n, plan):
    """Shares of the windows as the model expects them: variances and mean lead of the target from the equal-weight scores of this person. Windows are independent."""
    T, at = shapes(plan); ch, after, lost, before = np.array(R.model(R.table(T, .5, n), *R.variances(F, y, R.GEO[n][1]), F.shape[2])) / 100; out = {}; at = iter(at)
    for s, (_, _, X) in plan.items():
        for q, (e, _, b, _) in X.items():
            i = next(at); c = len(e); t, f, r, l = i[:c], i[c:2 * c], i[2 * c:3 * c], i[3 * c:]; forced, back = e[:, 1] != e[:, 2], e[:, 2] != e[:, 3]; p, gain = ch[r] * back, (after[r] - before[r]) * back
            out[s, q] = dict(changed=ch[t], forced=ch[f] * forced, refused=p, waited=p / (1 - p), dropped=lost[t], dropped_forced=lost[f] * forced, loss=gain / (1 - p), gain=gain, right=after[l])
    return out


# ---------------------------------------------------------------- decisions
def seen(F, y, n, plan):
    """The same shares from the stored decisions of one person. waited: windows until both layouts agree, from every window on in the stored order (the last window is followed by the first); loss: correct decisions lost in these windows."""
    X = {(s, q): x for s, (_, _, Y) in plan.items() for q, x in Y.items()}; U = np.unique(np.concatenate([v for e, _, b, _ in X.values() for v in (e[:, 1], e[:, 2], e[:, 3], b[:, 1])]))
    c = torch.as_tensor(H.pick(F, R.weights(U, .5, n)), device='cuda'); ok = c == torch.as_tensor(y.astype(np.int8), device='cuda'); hit = ok.double().mean(1).cpu().numpy(); at = lambda v: np.searchsorted(U, v); out = {}; w = len(y)
    order = torch.arange(2 * w, device='cuda')
    def shares(i, j, l):
        a, m, b = c[i], c[j], c[l]; d = m != b; assert bool((~d).any(1).all()), 'two layouts that never agree'
        last = torch.cummax(torch.where(torch.cat((d, d), 1), -1, order), 1).values; run = (order - last)[:, w:] * d                               # 1 for the first window of a run of disagreement, 2 for the second, ...
        x, z, v = ok[i], ok[j], ok[l]; return torch.stack([q.double().mean(1) for q in (a != b, a != m, d, run, x & ~v, x & ~z, run * (v.long() - z.long()))])
    for q, (e, _, b, _) in X.items():
        z = []; J = torch.as_tensor(np.stack([at(e[:, i]) for i in (1, 2, 3)]), device='cuda'); N = J.shape[1]
        for size, turn in ((20000, False), (15000, True)):
            o = torch.arange(N, device='cuda'); o = o.flip(0) if turn else o; r = torch.cat([shares(*J[:, o[t:t + size]]) for t in range(0, N, size)] or [torch.zeros((7, 0), device='cuda', dtype=torch.float64)], 1); z.append((r.flip(1) if turn else r).cpu().numpy())
        assert (z[0] == z[1]).all(), 'the two calculations differ'; out[q] = dict(zip(('changed', 'forced', 'refused', 'waited', 'dropped', 'dropped_forced', 'loss'), z[0]), gain=hit[at(e[:, 3])] - hit[at(e[:, 2])], right=hit[at(b[:, 1])])
    time.sleep(.02); return out


def replay(what):
    R.inputs(); Q, K = {}, {}
    for n in (10, 9):
        plan = nights(n); K[n] = kinds(plan)
        for s, (P, who, _) in plan.items(): Q[f'{s}|nights'], Q[f'{s}|who'] = np.array(P), who
        for data in [d for d in R.PAIRS if R.PAIRS[d] == n]:
            for v in R.VERSIONS[data]:
                M = {}
                for F, y in R.people(data, v):
                    for (s, q), x in (expected if what == 'predict' else seen)(F, y, n, plan).items():
                        for f, u in nightly(len(plan[s][0]), plan[s][2][q], x).items(): M.setdefault((s, *q, f), []).append(u)
                for (s, r, w, f), u in M.items(): Q[f'{s}|{data}|{v}|{r}|{w}|{f}'] = np.array(u)          # [people, nights]
                say(('模型预期' if what == 'predict' else '判断') + f'：{data}，{v} 完成')
    if what == 'predict': (OUT / 'kinds.json').write_text(json.dumps(K, indent=1))
    np.savez_compressed(OUT / ('expected.npz' if what == 'predict' else 'observed.npz'), **Q); say('模型预期完成' if what == 'predict' else '判断完成')


# ---------------------------------------------------------------- means and intervals
def statistics(Q):
    """For both sets of nights, both analyses, every dataset and the mean of the two attention datasets. Nights, or people who slept, and listeners are random. No test."""
    S = {}
    for s in ('17', '79'):
        for which in (0, 1):
            def get(d, r, w, f): x = Q[f'{s}|{d}|{R.VERSIONS[d][which]}|{r}|{w}|{f}']; return H.sleepers(x, Q[f'{s}|who'])
            groups = {'attention': R.MAIN, **{d: (d,) for d in R.PAIRS}}; out = S[f'{s}|{which}'] = {}
            for g, D in groups.items():
                for r in RULES:
                    X = {(w, f): [get(d, r, w, f) for d in D] for w in WEIGHTS for f in ('changes', 'returns', 'changed', 'forced', 'refused', 'waited', 'dropped', 'dropped_forced', 'right', 'cost', 'cost_independent')}
                    mean = {f'{w}|{f}': float(np.mean([np.nanmean(np.nanmean(x, 0)) for x in v])) for (w, f), v in X.items()}; base = X['equal', 'changed']; T = dict(mean=mean, saved={}, fewer={}, people={})
                    for name, (w, f) in dict(agreed=('equal', 'forced'), half=('half', 'changed'), both=('half', 'forced')).items():
                        q = H.fieller(R, X[w, f], base); T['saved'][name] = dict(share=1 - q['ratio'], lo=1 - q['hi'], hi=1 - q['lo']); T['fewer'][name] = R.estimate([b - x for b, x in zip(base, X[w, f])]); T['people'][name] = [int((np.nanmean(b - x, 1) > 0).sum()) for b, x in zip(base, X[w, f])]
                    T['agreed instead of half'] = R.estimate([b - x for b, x in zip(X['half', 'changed'], X['equal', 'forced'])]); T['half added to agreed'] = R.estimate([b - x for b, x in zip(X['equal', 'forced'], X['half', 'forced'])])
                    q = H.fieller(R, X['equal', 'dropped_forced'], X['equal', 'dropped']); T['correct choices kept'] = dict(share=1 - q['ratio'], lo=1 - q['hi'], hi=1 - q['lo'])
                    T['cost'] = {f'{w}|{f}': R.estimate(X[w, f]) for w in WEIGHTS for f in ('cost', 'cost_independent')}; T['cost of half'] = R.estimate([b - x for b, x in zip(X['equal', 'right'], X['half', 'right'])])
                    T['first window'] = {w: 1 - mean[f'{w}|refused'] / mean[f'{w}|returns'] for w in WEIGHTS}; T['windows waited per return'] = {w: mean[f'{w}|waited'] / mean[f'{w}|returns'] for w in WEIGHTS}; out[f'{g}|{r}'] = T
    return S


def verdict(S):
    """The rule for the text, fixed in the protocol: first analysis, both sets of nights, every dataset."""
    T = [(s, d, S[f'{s}|0'][f'{d}|all']) for s in ('17', '79') for d in R.PAIRS]
    return dict(first_choice=all(t['saved']['agreed']['share'] >= t['saved']['half']['share'] and t['cost']['equal|cost']['mean'] <= .05 for _, _, t in T), add_half_weight=all(t['saved']['both']['share'] - t['saved']['agreed']['share'] >= .05 for _, _, t in T),
                each={f'{s}|{d}': [t['saved']['agreed']['share'], t['saved']['half']['share'], t['saved']['both']['share'], t['cost']['equal|cost']['mean']] for s, d, t in T})


def report(S, M=None):
    f = lambda r, z=1: '%.3f [%.3f, %.3f]' % (z * r['mean'], z * r['lo'], z * r['hi']); g = lambda r: '%.1f%% [%.1f, %.1f]' % (100 * r['share'], 100 * r['lo'], 100 * r['hi'])
    for name, X in S.items():
        print(f'\n===== {name.split("|")[0]} nights, {"first" if name.endswith("0") else "second"} analysis')
        for q, t in X.items():
            m = t['mean']; print(f'  {q}: {m["equal|changes"]:.2f} changes of layout, {m["equal|returns"]:.2f} with a return; changed choices {m["equal|changed"]:.3f}, at failures {m["equal|forced"]:.3f} | half weight {m["half|changed"]:.3f}, at failures {m["half|forced"]:.3f}')
            for a in ('agreed', 'half', 'both'): print(f'      {a:7s} saves {g(t["saved"][a])}' + (f' (model {100 * M[name][q]["saved"][a]["share"]:.1f}%)' if M else '') + f', {f(t["fewer"][a])} per night, people {t["people"][a]}')
            print(f'      agreed instead of half {f(t["agreed instead of half"])}, half added to agreed {f(t["half added to agreed"])}, correct choices kept {g(t["correct choices kept"])}')
            print(f'      cost, points {f(t["cost"]["equal|cost"])}, independent windows {f(t["cost"]["equal|cost_independent"])}, of half weight {f(t["cost of half"])}; returns in the first window {100 * t["first window"]["equal"]:.1f}%, windows waited per return {t["windows waited per return"]["equal"]:.3f}')


if __name__ == '__main__':
    what = sys.argv[1]
    if not FAKE and (HERE / 'lock.json').exists():
        for f, h in json.loads((HERE / 'lock.json').read_text())['sha256'].items(): assert sha(HERE / f) == h, f'{f} differs from the locked one'
    if what in ('predict', 'run'):
        assert what == 'predict' or FAKE or (HERE / 'lock.json').exists(), 'not locked'; replay(what)
    else:
        Q = {f: dict(np.load(OUT / f'{f}.npz')) for f in ('expected', 'observed') if (OUT / f'{f}.npz').exists()}; S = {f: statistics(q) for f, q in Q.items()}; S['kinds'] = json.loads((OUT / 'kinds.json').read_text())
        if 'observed' in S: S['verdict'] = verdict(S['observed']); report(S['observed'], S['expected']); print('\nrule for the text:', json.dumps(S['verdict'], indent=1))
        else: report(S['expected'])
        (OUT / ('results.json' if 'observed' in S else 'expected.json')).write_text(json.dumps(S, indent=1)); say('统计完成')
