"""Part A. How much smoothing of the output absorbs what a delayed return saves? See protocol.zh-CN.md.
Recordings, decoders, nights, rules and the smoothed output are those of the seventh test (overlap.py). New are the lengths of the hold: the output follows the decoder once the same candidate was chosen K times in a row.

python -I -B smoothing.py expect    scores drawn from the model of the paper -> smoothing_expected.npz
python -I -B smoothing.py decode    all overlapping windows again, because the seventh test stored no windows -> two-talker.npz, motor imagery.npz (stay on ys), decoded.json
python -I -B smoothing.py run       replay with every hold, on the GPU, computed twice -> smoothing.npz
python -I -B smoothing.py results   -> smoothing.json"""
import sys, json, time
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared as Z

HOLDS = {'two-talker': (1, 2, 4, 8, 15, 30, 60), 'motor imagery': (1, 2, 3, 5, 10)}      # in steps; a window has 60 and 20 steps, and a trial of motor imagery has 16 windows, so a hold of a whole window would never end there
SAME = {'none': (1, 1), 'eighth': (8, 3), 'quarter': (15, 5), 'half': (30, 10)}          # lengths tested in both datasets, as shares of a window (motor imagery has no exact eighth: 3 of 20 steps)
SEED, STEPS = 2026122430, 200                                                             # steps drawn for every change of layout in the 79 nights and for made-up scores; the 17 nights use every step


def replay(real):
    """Per night, for every hold: switches of the output by itself, switches added by the changes of layout with immediate and with agreed return, share of correct outputs."""
    import torch
    O = Z.module('2026-12-24-overlapping-windows/overlap.py'); R, H, cuda = O.R, O.H, O.cuda; Q = {}
    for data, s in O.SETS.items():
        plan = O.G.nights(s['n']); rows = {w: X['all', 'equal'] for w, (_, _, X) in plan.items()}; U = np.unique(np.concatenate([v for e, _, b, _ in rows.values() for v in (*e[:, 1:].T, b[:, 1])])); W = R.weights(U, .5, s['n'])
        D, at = np.unique(np.concatenate([np.searchsorted(U, q[0][:, 1:]) for q in rows.values()]), axis=0, return_inverse=True); at = dict(zip(rows, np.split(at.reshape(-1), np.cumsum([len(q[0]) for q in rows.values()])[:-1]))); block = {w: np.searchsorted(U, q[2][:, 1]) for w, q in rows.items()}; D = cuda(D)
        for w, (_, who, _) in plan.items(): Q[f'{w}|who'] = who
        for v in s['versions'] if real else s['versions'][:1]:
            M = {}
            for p, (F, y, recording, place) in enumerate(O.people(data, v) if real else O.made_up(data, v)):
                c = cuda(H.pick(F, W)); o, new = O.series(recording, place, 1); c, new, t = c[:, cuda(o)], cuda(new), cuda(y[o].astype(np.int8)); go = torch.nonzero(~new)[:, 0]; g = np.random.default_rng([SEED, p]); when = {}
                for w in rows: use = np.unique(at[w]); when[w] = use, go.expand(len(use), -1) if w == '17' and real else go[cuda(g.integers(len(go), size=(len(use), STEPS)))]          # the same steps for every hold and both rules
                for K in HOLDS[data]:
                    S = O.steady(c, new, K); own = S[3].cpu().numpy(); right = ((S[1] == t) & ~new).sum(1, dtype=torch.float64).cpu().numpy() / len(go)
                    for w, (use, step) in when.items():
                        e, a, l, m = rows[w]; I = len(plan[w][0]); T = np.bincount(l[:, 0], m, I); x = dict(own=s['block'] * np.bincount(l[:, 0], m * own[block[w]], I), right=100 * np.bincount(l[:, 0], m * right[block[w]], I) / np.where(T > 0, T, np.nan))
                        for f, agreed in (('added', False), ('added agreed', True)):
                            z = [torch.cat([O.held(c, new, S, D[cuda(use[i:i + b])], step[i:i + b], K, agreed) for i in range(0, len(use), b)]).cpu().numpy() for b in (max(1, 2000000 // step.shape[1]), max(1, 1500000 // step.shape[1]))]; assert np.array_equal(*z), 'the two calculations differ'
                            u = np.zeros(len(D)); u[use] = z[0]; x[f] = np.bincount(e[:, 0], a * u[at[w]], I)
                        for f, q in x.items(): M.setdefault((w, K, f), []).append(q)
                    time.sleep(.05)
                Z.say(('平滑' if real else '平滑，模型预期') + f'：{data}，{v}，第 {p + 1} 人完成')
            for (w, K, f), q in M.items(): Q[f'{w}|{data}|{v}|{K}|{f}'] = np.array(q)          # [people, nights]
    np.savez_compressed(Z.OUT / ('smoothing.npz' if real else 'smoothing_expected.npz'), **Q); Z.say('平滑：重放算完' if real else '平滑：模型预期算完')


def decode():
    O = Z.module('2026-12-24-overlapping-windows/overlap.py'); O.decode()
    if Z.FAKE: return
    old, new = (json.loads(Path(f).read_text()) for f in (Z.earlier('2026-12-24-overlapping-windows/decoded.json'), Z.OUT / 'decoded.json')); same = {q: old[q] == new[q] for q in old if q in O.SETS}
    for q in old:
        if isinstance(old[q], dict): assert np.allclose(old[q]['accuracy_of_all_pairs'], new[q]['accuracy_of_all_pairs'], atol=1e-9), q
        elif q not in O.SETS: assert old[q] == new[q], q
    Z.say(f'重新解码的结果与第七次检验相符；文件逐字节相同：{same}')


def summary(Q):
    """Means over people and nights, and what an agreed return saves against an immediate one, with 95% intervals as in the seventh test (people and nights random; for the 79 nights the people who slept)."""
    O = Z.module('2026-12-24-overlapping-windows/overlap.py'); R, H = O.R, O.H; S = {}; mean = lambda x: float(np.nanmean(np.nanmean(x, 0)))
    for w in ('17', '79'):
        keep = {}
        for data, s in O.SETS.items():
            for v in s['versions']:
                if f'{w}|{data}|{v}|1|own' not in Q: continue
                for K in HOLDS[data]:
                    x = {f: H.sleepers(Q[f'{w}|{data}|{v}|{K}|{f}'], Q[f'{w}|who']) for f in ('own', 'added', 'added agreed', 'right')}; keep[data, v, K] = x
                    S[f'{w}|{data}|{v}|{K}'] = dict({f: mean(u) for f, u in x.items()}, share_of_window=K / s['apart'], saved=R.estimate([x['added agreed'] - x['added']]))
        for i, kind in enumerate(('first', 'second')):
            for name, K in SAME.items():
                X = [keep.get((data, s['versions'][i], k)) for (data, s), k in zip(O.SETS.items(), K)]
                if None not in X: S[f'{w}|both|{kind}|{name}'] = dict({f: float(np.mean([mean(x[f]) for x in X])) for f in X[0]}, saved=R.estimate([x['added agreed'] - x['added'] for x in X]))
    return S


def absorbed(S, O):
    """The shortest hold from which on no saving is detected: at this and at every longer tested hold the 95% interval is not entirely below zero."""
    out = {}
    for w in ('17', '79'):
        for data, s in O.SETS.items():
            for v in s['versions']:
                if f'{w}|{data}|{v}|1' not in S: continue
                seen = [K for K in HOLDS[data] if S[f'{w}|{data}|{v}|{K}']['saved']['hi'] < 0]; later = [K for K in HOLDS[data] if not seen or K > seen[-1]]; out[f'{w}|{data}|{v}'] = dict(saves_up_to=seen[-1] if seen else 0, none_from=later[0] if later else None, share_of_window=later[0] / s['apart'] if later else None)
        for kind in ('first', 'second'):
            if f'{w}|both|{kind}|none' in S: seen = [i for i, q in enumerate(SAME) if S[f'{w}|both|{kind}|{q}']['saved']['hi'] < 0]; out[f'{w}|both|{kind}'] = dict(saves_up_to=list(SAME)[seen[-1]] if seen else None, none_from=list(SAME)[seen[-1] + 1] if seen and seen[-1] + 1 < len(SAME) else 'none' if not seen else None)
    return out


def results():
    O = Z.module('2026-12-24-overlapping-windows/overlap.py'); S = {}
    for f in ('smoothing_expected', 'smoothing'):
        if (Z.OUT / f'{f}.npz').exists(): Q = dict(np.load(Z.OUT / f'{f}.npz')); S[f] = summary(Q); S[f]['absorbed'] = absorbed(S[f], O)
    if 'smoothing' in S and not Z.FAKE:                                                    # the seventh test has two of the holds; its values for the 17 nights used every step and must come back
        old = np.load(Z.earlier('2026-12-24-overlapping-windows/observed.npz')); far = {}
        for data, s in O.SETS.items():
            for v in s['versions']:
                for K, name in ((1, s['steps'][0]), (s['hold'], 'hold')):
                    for w in ('17', '79'):
                        for f in ('own', 'added', 'added agreed'): d = abs(Q[f'{w}|{data}|{v}|{K}|{f}'] - old[f'{w}|{data}|{v}|{name}|all|equal|{f}']); far.setdefault(('own' if f == 'own' else f'added, {w} nights'), []).append(float(d.max() if f == 'own' or w == '17' else abs(Q[f'{w}|{data}|{v}|{K}|{f}'].mean() - old[f'{w}|{data}|{v}|{name}|all|equal|{f}'].mean())))
        S['seventh_test'] = {q: max(x) for q, x in far.items()}; assert S['seventh_test']['own'] < 1e-6 and S['seventh_test']['added, 17 nights'] < 1e-6, S['seventh_test']
    Z.save('smoothing.json', S)
    for f in ('smoothing_expected', 'smoothing'):
        for q, x in S.get(f, {}).items():
            if q != 'absorbed': r = x['saved']; print(f'{f} {q}: own {x["own"]:.0f}, added {x["added"]:.3f} -> {x["added agreed"]:.3f}, saved {r["mean"]:.4f} [{r["lo"]:.4f}, {r["hi"]:.4f}], right {x["right"]:.2f}')
        if f in S: print(json.dumps(S[f]['absorbed']))
    print(S.get('seventh_test')); Z.say('平滑：统计完成')


if __name__ == '__main__':
    what = sys.argv[1]
    if what in ('decode', 'run'): Z.locked()
    dict(expect=lambda: replay(False), decode=decode, run=lambda: replay(True), results=results)[what]()
