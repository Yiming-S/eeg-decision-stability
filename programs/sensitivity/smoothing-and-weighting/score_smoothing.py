"""Does an agreed return still help if the device averages its scores over time, and with windows of 10 and 5 s? See protocol.zh-CN.md.
Recordings, decoders, nights and rules are those of the seventh test (overlap.py). New: the output follows scores that are averaged with a time constant (each step keeps the share exp(-step / constant) of the old average), and for two talkers also windows of 10 and 5 s that end at the same seconds as those of 60 s.

python -I -B score_smoothing.py expect    scores drawn from the model of the paper (60-s windows and motor imagery) -> smoothing_expected.npz
python -I -B score_smoothing.py decode    all overlapping windows -> two-talker.npz, two-talker 10 s.npz, two-talker 5 s.npz, motor imagery.npz (stay on ys), decoded.json, short.json
python -I -B score_smoothing.py run       replay with every time constant, on the GPU, computed twice -> smoothing.npz
python -I -B score_smoothing.py results   -> smoothing.json"""
import os, sys, json, time, inspect
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared as Z

TEST7 = '2026-12-24-overlapping-windows/overlap.py'
KINDS = {'two-talker': 60, 'two-talker 10 s': 10, 'two-talker 5 s': 5, 'motor imagery': 2}                               # seconds in a window
CONSTANTS = {'two-talker': (0, 1, 2, 4, 8, 15, 30, 60), 'motor imagery': (0, .1, .2, .3, .5, 1.)}                          # seconds, 0: no averaging
SEED, STEPS, TINY = 2026122510, 200, 1e-6                                                                                  # steps drawn for every change of layout in the 79 nights and for made-up scores; the 17 nights use every step. TINY: two averages count as equal below this share of the spread of the scores
if Z.FAKE and os.environ.get('ONLY'): KINDS = {k: KINDS[k] for k in os.environ['ONLY'].split('|')}                         # tests only: some kinds of windows
base = lambda kind: 'motor imagery' if kind == 'motor imagery' else 'two-talker'


def averaged(s, new, keep):
    """Scores averaged over time [layouts, windows, candidates], in the order of the device. The average begins anew with the first window of every series."""
    import torch
    J = s.shape[1]; t = torch.arange(J, device='cuda'); place = t - torch.where(new, t, 0).cummax(0).values; z = s.clone()
    if keep > 0:
        for q in range(1, int(place.max()) + 1): i = torch.nonzero(place == q)[:, 0]; z[:, i] = keep * z[:, i - 1] + (1 - keep) * s[:, i]
    return z


def switches(z, new):
    """Output, its switches so far and per step."""
    import torch
    o = z.argmax(-1); s = torch.zeros_like(o, dtype=torch.int32); s[:, 1:] = (o[:, 1:] != o[:, :-1]) & ~new[1:]; return o, s.cumsum(1, dtype=torch.int32), s.sum(1, dtype=torch.float64) / int((~new).sum())


def followed(s, c, z, S, new, D, at, keep, agreed, tiny):
    """Switches of the output beyond those that the last layout makes by itself, for changes D [before, middle, after] at the steps at [changes, steps]. The old average is kept, windows from this step on are decoded with the new layout. The device is followed step by step until its average and output are those of the last layout.
    s, c: scores and choices of single windows; z: averages of a device that never changes its layout; agreed: the contacts return in the first window that both layouts decide alike."""
    import torch
    o, total, _ = S; J = c.shape[1]; b, m, a = (x[:, None].expand_as(at).reshape(-1) for x in D.T); t = at.reshape(-1); y, out = z[b, t - 1], o[b, t - 1]; more = torch.zeros(len(t), dtype=torch.int32, device='cuda'); live = torch.arange(len(t), device='cuda'); taken = torch.full_like(live, not agreed, dtype=torch.bool); result = torch.zeros_like(more)
    for step in range(4000):
        taken = taken | (c[a, t] == c[m, t]); f = new[t]; x = s[torch.where(taken, a, m), t]; y = torch.where(f[:, None], x, keep * y + (1 - keep) * x); now = y.argmax(-1); more = more + ((now != out) & ~f).int() - (total[a, t] - torch.where(t > 0, total[a, t - 1], 0)); out = now
        if step % 10 == 9 or step < 3:
            done = taken & (out == o[a, t]) & ((y - z[a, t]).abs().amax(-1) <= tiny); result[live[done]] = more[done]; q = ~done
            if not bool(q.any()): return result.reshape(at.shape).double().mean(1)
            live, t, a, m, y, out, more, taken = (u[q] for u in (live, t, a, m, y, out, more, taken))
        t = (t + 1) % J
    raise RuntimeError('two averages that never meet')


def people(O, kind, version):
    """For every person: window scores [windows, subsets, candidates], target, recording and place of every window in it."""
    if kind in O.SETS: return O.people(kind, version)
    z = np.load(Z.OUT / f'{kind}.npz'); out = []
    for p in range(min(O.FEW, 15)): F, ok = z[version][p], z[f'{version}_signal'][p].reshape(-1); r, w = F.shape[:2]; out.append(tuple(x[ok] for x in (F.reshape(r * w, *F.shape[2:]), np.zeros(r * w, int), np.repeat(np.arange(r), w), np.tile(np.arange(w), r))))
    return out


def replay(real):
    """Per night, for every time constant: switches of the output by itself, switches added by the changes of layout with immediate and with agreed return, share of correct outputs."""
    import torch
    O = Z.module(TEST7); R, H, cuda = O.R, O.H, O.cuda; Q = {}
    for kind in KINDS:
        data = base(kind); s = O.SETS[data]
        if not real and kind not in O.SETS: continue
        plan = O.G.nights(s['n']); rows = {w: X['all', 'equal'] for w, (_, _, X) in plan.items()}; U = np.unique(np.concatenate([v for e, _, b, _ in rows.values() for v in (*e[:, 1:].T, b[:, 1])])); W = cuda(R.weights(U, .5, s['n']))
        D, at = np.unique(np.concatenate([np.searchsorted(U, q[0][:, 1:]) for q in rows.values()]), axis=0, return_inverse=True); at = dict(zip(rows, np.split(at.reshape(-1), np.cumsum([len(q[0]) for q in rows.values()])[:-1]))); block = {w: np.searchsorted(U, q[2][:, 1]) for w, q in rows.items()}; D = cuda(D)
        for w, (_, who, _) in plan.items(): Q[f'{w}|who'] = who
        for v in s['versions'] if real else s['versions'][:1]:
            M = {}
            for p, (F, y, recording, place) in enumerate(people(O, kind, v) if real else O.made_up(data, v)):
                o, new = O.series(recording, place, 1); c = cuda(H.pick(F, W.cpu().numpy()))[:, cuda(o)]; x = torch.einsum('us,wsk->uwk', W, cuda(np.ascontiguousarray(F[o]))); assert torch.equal(x.argmax(-1), c.long()); new, t = cuda(new), cuda(y[o].astype(np.int8)); go = torch.nonzero(~new)[:, 0]; g = np.random.default_rng([SEED, p]); when, tiny = {}, TINY * float(x.std())
                for w in rows: use = np.unique(at[w]); when[w] = use, go.expand(len(use), -1) if w == '17' and real else go[cuda(g.integers(len(go), size=(len(use), STEPS)))]          # the same steps for every time constant and both rules
                for tau in CONSTANTS[data]:
                    keep = float(np.exp(-s['unit'] / tau)) if tau else 0.; z = averaged(x, new, keep); S = switches(z, new); own = S[2].cpu().numpy(); right = ((S[0] == t) & ~new).sum(1, dtype=torch.float64).cpu().numpy() / len(go)
                    for w, (use, step) in when.items():
                        e, a, l, m = rows[w]; I = len(plan[w][0]); T = np.bincount(l[:, 0], m, I); r = dict(own=s['block'] * np.bincount(l[:, 0], m * own[block[w]], I), right=100 * np.bincount(l[:, 0], m * right[block[w]], I) / np.where(T > 0, T, np.nan))
                        for f, agreed in (('added', False), ('added agreed', True)):
                            q = [torch.cat([followed(x, c, z, S, new, D[cuda(use[i:i + b])], step[i:i + b], keep, agreed, tiny) for i in range(0, len(use), b)]).cpu().numpy() for b in (max(1, 1500000 // step.shape[1]), max(1, 1100000 // step.shape[1]))]; assert np.array_equal(*q), 'the two calculations differ'
                            u = np.zeros(len(D)); u[use] = q[0]; r[f] = np.bincount(e[:, 0], a * u[at[w]], I)
                        for f, q in r.items(): M.setdefault((w, tau, f), []).append(q)
                    time.sleep(.05)
                Z.say(('平均得分' if real else '平均得分，模型预期') + f'：{kind}，{v}，第 {p + 1} 人完成')
            for (w, tau, f), q in M.items(): Q[f'{w}|{kind}|{v}|{tau}|{f}'] = np.array(q)          # [people, nights]
    np.savez_compressed(Z.OUT / ('smoothing.npz' if real else 'smoothing_expected.npz'), **Q); Z.say('平均得分：重放算完' if real else '平均得分：模型预期算完')


def shorter(O, seconds):
    """The decoder of the seventh test (its own code) with shorter windows: functions attention and signal for windows of the given length."""
    out = []
    for f, old, new in ((O.attention, [('x.unfold(1, 1200, 20)[:, at]', f'x.unfold(1, {20 * seconds}, 20)[:, at]')], 'attention'), (O.signal, [('X[..., i].unfold(1, 1200, 20)', f'X[..., i].unfold(1, {20 * seconds}, 20)'), ('reshape(15, 6, 541)', f'reshape(15, 6, {601 - seconds})')], 'signal')):
        text = inspect.getsource(f)
        for a, b in old: assert text.count(a) == 1, a; text = text.replace(a, b)
        room = dict(O.__dict__); exec(text, room); out.append(room[new])
    return out


def decode():
    O = Z.module(TEST7); O.decode(); new, info = json.loads((Z.OUT / 'decoded.json').read_text()), {}
    if not Z.FAKE:
        old = json.loads(Path(Z.earlier('2026-12-24-overlapping-windows/decoded.json')).read_text())
        for q in old:
            if isinstance(old[q], dict): assert np.allclose(old[q]['accuracy_of_all_pairs'], new[q]['accuracy_of_all_pairs'], atol=1e-9), q
            elif q not in O.SETS: assert old[q] == new[q], q
        info['same files as in the seventh test'] = {q: old[q] == new[q] for q in O.SETS}
    full = np.load(Z.OUT / 'two-talker.npz')
    for kind, seconds in KINDS.items():
        if kind in O.SETS and kind != 'two-talker': continue
        attention, signal = shorter(O, seconds); X, starts = {}, np.arange(60 - seconds, 601 - seconds)                    # the windows end at 60, 61, ..., 600 s
        for v in O.SETS['two-talker']['versions']:
            ok = signal(v)[:, :, starts]
            if seconds == 60:                                                                                              # the changed text must give the stored windows back
                j = np.arange(0, 541, 45); a = attention(v, starts[j], range(126)); far = float(abs(a - full[v][:, :, j])[full[f'{v}_signal'][:, :, j]].max()); assert far < 1e-12 and np.array_equal(ok, full[f'{v}_signal']); info[f'{kind}, {v}'] = dict(against_the_seventh_test=far); continue
            a, b = (np.where(ok[..., None, None], attention(v, starts, o), 0.) for o in (range(126), range(125, -1, -1))); d = float(abs(a - b).max()); assert d < 1e-9, ('the two calculations differ', d); X[v], X[f'{v}_signal'] = a, ok; right = 100 * ((a.mean(3)[..., 0] > a.mean(3)[..., 1]) & ok).sum() / ok.sum(); info[f'{kind}, {v}'] = dict(twice=d, windows_without_signal=int((~ok).sum()), accuracy_of_all_pairs=round(float(right), 2)); Z.say(f'解码完成：{kind}，{v}，两遍一致')
        if X: np.savez(Z.OUT / f'{kind}.npz', **X); info[kind] = Z.sha(Z.OUT / f'{kind}.npz')
    Z.save('short.json', info); print(json.dumps(info, indent=1, ensure_ascii=False))


def summary(Q, O):
    """Means over people and nights, and what an agreed return saves against an immediate one, with 95% intervals as in the seventh test (people and nights random; for the 79 nights the people who slept)."""
    R, H = O.R, O.H; S = {}; mean = lambda x: float(np.nanmean(np.nanmean(x, 0)))
    for w in ('17', '79'):
        for kind in KINDS:
            for v in O.SETS[base(kind)]['versions']:
                for tau in CONSTANTS[base(kind)]:
                    if f'{w}|{kind}|{v}|{tau}|own' not in Q: continue
                    x = {f: H.sleepers(Q[f'{w}|{kind}|{v}|{tau}|{f}'], Q[f'{w}|who']) for f in ('own', 'added', 'added agreed', 'right')}; S[f'{w}|{kind}|{v}|{tau}'] = dict({f: mean(u) for f, u in x.items()}, saved=R.estimate([x['added agreed'] - x['added']]), added_interval=R.estimate([x['added']]))
    return S


def absorbed(S, O):
    """The shortest time constant from which on no saving is detected: at this and at every longer tested one the 95% interval is not entirely below zero."""
    out = {}
    for w in ('17', '79'):
        for kind in KINDS:
            for v in O.SETS[base(kind)]['versions']:
                T = CONSTANTS[base(kind)]
                if f'{w}|{kind}|{v}|0' not in S: continue
                seen = [t for t in T if S[f'{w}|{kind}|{v}|{t}']['saved']['hi'] < 0]; later = [t for t in T if not seen or t > seen[-1]]; out[f'{w}|{kind}|{v}'] = dict(saves_up_to=seen[-1] if seen else None, none_from=later[0] if later else None)
    return out


def results():
    O = Z.module(TEST7); S = {}
    for f in ('smoothing_expected', 'smoothing'):
        if (Z.OUT / f'{f}.npz').exists(): Q = dict(np.load(Z.OUT / f'{f}.npz')); S[f] = summary(Q, O); S[f]['absorbed'] = absorbed(S[f], O)
    if 'smoothing' in S and not Z.FAKE:                                  # without averaging the values of the seventh test must come back; its values for the 17 nights and its own switches used every step
        old = np.load(Z.earlier('2026-12-24-overlapping-windows/observed.npz')); far = {}
        for data, s in O.SETS.items():
            for v in s['versions']:
                for w in ('17', '79'):
                    for f in ('own', 'added', 'added agreed'): a, b = Q[f'{w}|{data}|{v}|0|{f}'], old[f'{w}|{data}|{v}|{s["steps"][0]}|all|equal|{f}']; exact = f == 'own' or w == '17'; far.setdefault('own switches and the 17 nights' if exact else 'means of the 79 nights', []).append(float(abs(a - b).max() if exact else abs(a.mean() - b.mean())))
        S['seventh_test'] = {q: max(x) for q, x in far.items()}; assert S['seventh_test']['own switches and the 17 nights'] < 1e-6, S['seventh_test']
    Z.save('smoothing.json', S)
    for f in ('smoothing_expected', 'smoothing'):
        for q, x in S.get(f, {}).items():
            if q != 'absorbed': r = x['saved']; print(f'{f} {q}: own {x["own"]:.0f}, added {x["added"]:.3f} -> {x["added agreed"]:.3f}, saved {r["mean"]:.4f} [{r["lo"]:.4f}, {r["hi"]:.4f}], right {x["right"]:.2f}')
        if f in S: print(json.dumps(S[f]['absorbed']))
    print(S.get('seventh_test')); Z.say('平均得分：统计完成')


if __name__ == '__main__':
    what = sys.argv[1]
    if what in ('decode', 'run'): Z.locked()
    dict(expect=lambda: replay(False), decode=decode, run=lambda: replay(True), results=results)[what]()
