"""Do the rules for failed contacts help a device whose windows overlap? See protocol.zh-CN.md.
The device decodes its last window again at every step. After a change of layout it decodes the whole current window with the new layout. How often does its output switch in a night?

python -I -B overlap.py known      decode only the windows whose scores are stored already and compare them with the stored ones
python -I -B overlap.py expect     the same replay with scores drawn from the model of the paper -> expected.npz, expected.json
python -I -B overlap.py decode [dataset]   scores of all overlapping windows, on the GPU, computed twice -> two-talker.npz, motor imagery.npz (stay on ys), decoded.json
python -I -B overlap.py run        replay, on the GPU, computed twice -> observed.npz
python -I -B overlap.py results    means, intervals and verdict -> results.json

Runs on ys, one process. EXPERIMENTS: folder of the earlier experiments; DATA: exported recordings and stored scores; MOTOR: folder of the files A01T.mat ... A09E.mat; OUT: results; STATUS: file for progress lines.
FAKE=1: made-up recordings, never the real ones."""
import sys, os, csv, json, time, hashlib, importlib.util, itertools
import numpy as np, torch
from pathlib import Path

HERE = Path(__file__).resolve().parent
E, OUT, DATA, FAKE = Path(os.environ.get('EXPERIMENTS', HERE.parent)), Path(os.environ.get('OUT', HERE)), Path(os.environ.get('DATA', HERE / 'data')), bool(os.environ.get('FAKE'))
MOTOR = Path(os.environ.get('MOTOR', '/mnt/data1/raw/NEMAR/nm000139/sourcedata'))
AGREE, BCI, SPLITS = E / '2026-12-24-return-when-agreed' / 'agree.py', E / '2026-12-22-bci2a-decision-stability', E / '2026-12-12-earsaad-nested-extensions' / 'tables' / 'splits.csv'
LOCKED = {AGREE: '98e393de0804dc92b6e5cbc9b238f86628ce488484b1567962e8b4dc55a5b998', BCI / 'run.py': '84db12ff59cb13c24a1e64361971d136ce7a16d30e6313f727fc63298738f337', BCI / 'data.sha256': '25c024381b9818c37f2771e07d9756b0b68d7e50f96c9c8b4f2d42606c01b31e', SPLITS: '35b31dd73e1395b723a0800989389f99fec9504fe704c3c7ba8d9a8962bb047a'}
STORED = {'saad.npz': 'bda9aac770ece7f2300ac6ad0138d6bc63683761959dd551e643635638ad54b5', 'two_scores.npz': 'eb9bc48d34fe4b9ab57b5273abff94e0658fb99cdb060514baf7898ad0be00e8', 'mi_scores.npz': '0974b2d4e9866985ae4fb8a9ba086fb962f589997fc3706239ccea9de2e21fbb'}
#                 pairs, versions (first: main analysis), seconds between stored windows, windows in a recording, windows until nothing is shared, steps in these units (first: main), length of the hold, steps in ten minutes
SETS = {'two-talker': dict(n=9, versions=('own', 'shared'), unit=1., windows=541, apart=60, steps=(1, 5, 15, 30, 60), hold=15, block=600), 'motor imagery': dict(n=10, versions=('all', 'clean'), unit=.1, windows=16, apart=20, steps=(1, 2, 5, 10), hold=5, block=6000)}
FIELDS = ('added', 'added agreed', 'lost', 'waited', 'changed', 'changed forced', 'refused')
SEED, DRAWN = 2026122410, dict(zip(SETS, (40, 576)))                     # made-up recordings per person in "expect"
FEW = int(os.environ.get('FEW', 99)) if FAKE else 99                    # tests only: the first people


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name): s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


for f, h in LOCKED.items(): assert h is None or sha(f) == h, f'{f.name} differs from the locked one'
G = module(AGREE, 'agree'); H, R = G.H, G.R; torch.set_default_dtype(torch.float64)
cuda = lambda x: torch.as_tensor(x, device='cuda')


def say(text):
    print(text, flush=True)
    if os.environ.get('STATUS'):
        with open(os.environ['STATUS'], 'a') as h: h.write(time.strftime('%H:%M:%S ') + '窗口重叠：' + text + '\n')


# ---------------------------------------------------------------- decoding
def recordings():
    """Real or made-up recordings, never mixed."""
    real = [sha(DATA / f) == h for f, h in STORED.items() if (DATA / f).exists()]; files = [q.split() for q in (BCI / 'data.sha256').read_text().splitlines()]; real += [sha(MOTOR / f) == h for h, f in files if (MOTOR / f).exists()]
    assert not any(real) if FAKE else all(real) and len(real) == 21, 'made-up recordings must not touch the real ones; real recordings must be the known ones'


def attention(version, starts, order):
    """Ear-SAAD: correlation of the reconstructed envelope with both talkers, attended talker first, in windows of 60 s from the given seconds on [listeners, recordings, windows, subsets, talkers].
    The decoder of the paper: nine lags of 1/20 s, covariance shrunk (Ledoit-Wolf) for every other listener, who all count alike and never heard the tested speech in the training recordings."""
    z = np.load(DATA / 'saad.npz'); Z = cuda(z['raw' if version == 'own' else 'shared'][..., :18].reshape(90, 12000, 18)); a = z['att'].reshape(90); env = z['env'].reshape(90, 12000, 2); Y = cuda(np.stack([env[np.arange(90), :, a], env[np.arange(90), :, 1 - a]], 2))
    folds = [[] for _ in range(90)]
    for r in csv.DictReader(open(SPLITS, encoding='utf-8-sig')): s = 6 * (int(r['train_participant']) - 1); folds[6 * (int(r['test_participant']) - 1) + int(r['test_trial']) - 1].append(tuple(s + int(t) - 1 for t in r['train_trials'].split()))
    assert all(len(f) == 14 and all(len(set(s)) == 4 for s in f) for f in folds); sets = sorted({s for f in folds for s in f}); n, S = 12000, list(itertools.combinations(range(9), 4))
    M, K = np.zeros((90, len(sets))), np.zeros((len(sets), 90))
    for r, f in enumerate(folds):
        for s in f: M[r, sets.index(s)] = 1 / 14
    for j, s in enumerate(sets): K[j, list(s)] = 1
    M, K, one, m = cuda(M), cuda(K), torch.eye(72, device='cuda'), 4 * n; total = lambda q: (K @ q.reshape(90, -1)).reshape(len(sets), *q.shape[1:]); at = cuda(np.asarray(starts)); out = np.zeros((90, len(starts), len(S), 2))
    def windows(x): w = x.unfold(1, 1200, 20)[:, at]; w = w - w.mean(-1, keepdim=True); return w / w.square().sum(-1, keepdim=True).sqrt()           # every window by itself, because some artifacts are a million times larger than the signal
    Yw = windows(Y)
    for j in order:
        x = Z[:, :, [*S[j], *[9 + i for i in S[j]]]]
        if version == 'own': x = x - x.mean(2, keepdim=True); x = x / x.square().sum((1, 2), keepdim=True).sqrt()
        L = torch.zeros(90, n, 8, 9, device='cuda')
        for l in range(9): L[:, :n - l, :, l] = x[:, l:]
        L = L.reshape(90, n, 72); q = L.square().sum(2); s, g2, u4, u3, c = (total(v) for v in (L.sum(1), L.mT @ L, q.square().sum(1), (q[:, None] @ L)[:, 0], (Y[:, None, :, 0] @ L)[:, 0]))
        mu = s / m; g = g2 - m * mu[:, :, None] * mu[:, None]; C = g / (m - 1); v = C.diagonal(dim1=1, dim2=2).mean(1); u = mu.square().sum(1); size = C.square().sum((1, 2))
        b4 = u4 + 4 * torch.einsum('ka,kab,kb->k', mu, g2, mu) - 4 * (mu * u3).sum(1) + 2 * u * g2.diagonal(dim1=1, dim2=2).sum(1) - 3 * m * u ** 2          # sum of the fourth powers of the lengths of the centered samples
        b = ((b4 - 2 * (C * g).sum((1, 2)) + m * size) / (size - 72 * v ** 2) / m ** 2).clamp(0, 1); C = (1 - b)[:, None, None] * C + (b * v)[:, None, None] * one
        w = torch.linalg.solve((M @ C.reshape(len(sets), -1)).reshape(90, 72, 72), M @ (c / m)); out[:, :, j] = torch.einsum('rwt,rwct->rwc', windows((L @ w[:, :, None])[..., 0]), Yw).cpu().numpy(); time.sleep(.03)
    return out.reshape(15, 6, len(starts), len(S), 2)


def signal(version):
    """Windows of 60 s, one for every second, in which every subset of four pairs has a signal [listeners, recordings, windows]. A saturated amplifier returns constants, as in the sixth test. A contact is silent if its level is below a thousandth of its median level for this listener, and a pair is silent if both its contacts are."""
    X = cuda(np.load(DATA / 'saad.npz')['raw' if version == 'own' else 'shared'][..., :18].reshape(90, 12000, 18)); s = torch.stack([X[..., i].unfold(1, 1200, 20).std(-1) for i in range(18)], -1).reshape(15, -1, 18); silent = s < 1e-3 * s.median(1, keepdim=True).values; return ((silent[..., :9] & silent[..., 9:]).sum(-1) < 4).reshape(15, 6, 541).cpu().numpy()


def imagery(B, f, starts):
    """BCI Competition IV 2a: covariance of 22 channels in windows of 2 s, 8 to 30 Hz [trials, windows, 22, 22], and for every trial its class and mark. The first window begins 0.5 s after the cue, as in the paper, and the others follow by 0.1 s."""
    import scipy.io as sio
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [8, 30], 'bandpass', fs=250, output='sos'); C, y, a = [], [], []; runs = [q for q in np.atleast_1d(sio.loadmat(f, squeeze_me=True, struct_as_record=False)['data']) if np.size(q.trial)]; assert len(runs) == 6
    for q in runs:
        X = sosfiltfilt(sos, np.asarray(q.X[:, :22], float), axis=0); assert q.fs == 250
        for t, l, z in zip(q.trial, q.y, q.artifacts):
            e = np.stack([X[int(t) - 1 + 625 + 25 * s:int(t) - 1 + 1125 + 25 * s] for s in starts]); e = e - e.mean(1, keepdims=True); C.append(e.transpose(0, 2, 1) @ e / 499); y.append(int(l) - 1); a.append(int(z))
    C = np.array(C); level = np.diagonal(C, axis1=2, axis2=3) ** .5; assert len(y) == 288 and np.bincount(y).tolist() == [72] * 4 and (level < 1e-3 * np.median(level, (0, 1))).sum(-1).max() < 8, 'a window without signal'; return C, np.array(y), np.array(a)


def motor(B, version, starts, back, chunk):
    """The covariance decoder of the paper (tangent space at the Karcher mean, shrinkage discriminant), trained on the first window of all trials of day 1, scores of all windows of day 2: for every person [trials, windows, subsets, classes], class, number of the trial."""
    P = [None] * min(FEW, 9); T_ = B.contrasts(B.SUB)[:, None]
    for p in range(len(P))[::-1 if back else 1]:
        (C, y, a), (D, z, b) = (imagery(B, MOTOR / f'A0{p + 1}{q}.mat', s) for q, s in (('T', (0,)), ('E', starts))); use, test = (np.flatnonzero((q == 0) | (version == 'all')) for q in (a, b))
        A = T_ @ cuda(C[use, 0]) @ T_.mT; M = B.karcher(A); W, c = B.lda(B.tangent(A, M), cuda(y[use])); X = cuda(D[test].reshape(-1, 22, 22)); F = []
        for i in range(0, len(X), chunk): F.append((B.tangent(T_ @ X[i:i + chunk] @ T_.mT, M) @ W.mT + c[:, None]).transpose(0, 1).cpu().numpy()); time.sleep(.02)
        P[p] = np.concatenate(F).reshape(len(test), len(starts), len(B.SUB), 4), z[test], test
    return P


def stored(data, version):
    """Scores on file, in windows that do not overlap: for two talkers [listeners, recordings, windows, subsets, talkers], for motor imagery a list of people [trials, subsets, classes]."""
    if data == 'motor imagery': z = np.load(DATA / 'mi_scores.npz'); return [z[f'{version}_{p}_day2'][:, :210] for p in range(1, 10)], [z[f'{version}_{p}_day2_y'] for p in range(1, 10)]
    q = [a for a, c in enumerate(c for m in range(4, 9) for c in itertools.combinations(range(9), m)) if len(c) == 4]; return np.load(DATA / 'two_scores.npz')[version][q][:, :, :, :, 0].astype(float).transpose(1, 2, 3, 0, 4)


def known():
    """Nothing new is decoded here: only windows whose scores are on file."""
    recordings(); B = module(BCI / 'run.py', 'bci'); out, silent = {}, {}
    for v in SETS['two-talker']['versions']: ok = signal(v); silent[v] = [f'listener {p + 1}, recording {t + 1}, start {s} s' for p, t, s in np.argwhere(~ok)]; out[f'two-talker, {v}'] = float(abs(attention(v, np.arange(0, 541, 60), range(126)) - stored('two-talker', v))[ok[:, :, ::60]].max())
    for v in SETS['motor imagery']['versions']:
        P, (F, y) = motor(B, v, (0,), False, 400), stored('motor imagery', v); assert all(np.array_equal(p[1], q) for p, q in zip(P, y)); out[f'motor imagery, {v}'] = float(max(abs(p[0][:, 0] - f).max() / abs(f).max() for p, f in zip(P, F)))
    print(json.dumps(dict(largest_difference=out, windows_without_signal=silent), indent=1)); assert max(out.values()) < 1e-6, 'the stored scores are not reproduced'; (OUT / 'known.json').write_text(json.dumps(dict(largest_difference=out, windows_without_signal=silent), indent=1)); say('存好的得分已重现，最大差别 %.1e' % max(out.values()))


def decode(only=()):
    recordings(); B = module(BCI / 'run.py', 'bci'); info = json.loads((OUT / 'decoded.json').read_text()) if only and (OUT / 'decoded.json').exists() else {}
    same = lambda a, b: max(float(abs(p - q).max()) for p, q in zip(a, b))
    for data, s in SETS.items():
        if only and data not in only: continue
        X, starts = {}, range(s['windows'])
        for v in s['versions']:
            if data == 'two-talker':
                ok = signal(v); a, b = (np.where(ok[..., None, None], attention(v, starts, o), 0.) for o in (range(126), range(125, -1, -1))); d = same([a], [b]); X[v], X[f'{v}_signal'] = a, ok; right = ((a.mean(3)[..., 0] > a.mean(3)[..., 1]) & ok).sum((0, 1)) / ok.sum((0, 1)); old = stored(data, v) if not FAKE else a[:, :, ::60]; far = float(abs(a[:, :, ::60] - old)[ok[:, :, ::60]].max()); info[f'{data}, {v}, windows without signal'] = int((~ok).sum())
            else:
                a, b = (motor(B, v, starts, o, 256) for o in (False, True)); d = same([p[0] for p in a], [p[0] for p in b]); right = np.mean([(p[0].mean(2).argmax(-1) == p[1][:, None]).mean(0) for p in a], 0)
                old = stored(data, v)[0] if not FAKE else [p[0][:, 0] for p in a]; far = float(max(abs(p[0][:, 0] - f).max() / abs(f).max() for p, f in zip(a, old)))
                for i, p in enumerate(a, 1): X.update({f'{v}_{i}': p[0], f'{v}_{i}_class': p[1], f'{v}_{i}_trial': p[2]})
            assert d < 1e-9 and far < 1e-6, ('the two calculations differ, or the stored scores are not reproduced', d, far); info[f'{data}, {v}'] = dict(twice=d, stored=far, accuracy_of_all_pairs=(100 * right[:: 60 if data == 'two-talker' else 5]).round(2).tolist()); say(f'解码完成：{data}，{v}，两遍一致')
        np.savez(OUT / f'{data}.npz', **X); info[data] = sha(OUT / f'{data}.npz')
    (OUT / 'decoded.json').write_text(json.dumps(info, indent=1)); print(json.dumps(info, indent=1))


def people(data, version):
    """For every person: scores [windows, subsets, candidates], target, recording and place of every window in it. Windows without signal are left out."""
    z = np.load(OUT / f'{data}.npz'); out = []
    for p in range(min(FEW, 15 if data == 'two-talker' else 9)):
        F = z[version][p] if data == 'two-talker' else z[f'{version}_{p + 1}']; r, w = F.shape[:2]; y = np.zeros(r, int) if data == 'two-talker' else z[f'{version}_{p + 1}_class']; ok = z[f'{version}_signal'][p].reshape(-1) if data == 'two-talker' else np.ones(r * w, bool); out.append(tuple(x[ok] for x in (F.reshape(r * w, *F.shape[2:]), np.repeat(y, w), np.repeat(np.arange(r), w), np.tile(np.arange(w), r))))
    return out


def made_up(data, version):
    """People of the model: scores with the variances and the mean lead of every person's stored scores. New EEG brings new noise, so two windows are as alike as the share of EEG that they have in common."""
    s = SETS[data]; O = R.GEO[s['n']][1]; out = []; X = stored(data, version); X = [(f, y) for f, y in zip(*X)] if data == 'motor imagery' else [(f.reshape(60, 126, 2), np.zeros(60, int)) for f in X]
    for p, (F, y) in enumerate(X):
        c, lead = R.variances(F, y, O); w, V = np.linalg.eigh(c[O]); assert w.min() > -1e-9 * w.max(); g = torch.Generator('cuda'); g.manual_seed(SEED + 100 * list(SETS).index(data) + p); n, k, K = DRAWN[data], s['windows'], F.shape[2]
        z = torch.randn(n, k + s['apart'] - 1, K, len(O), generator=g, device='cuda') @ cuda(V * np.sqrt(np.maximum(w, 0))).T; z = torch.cat((torch.zeros_like(z[:, :1]), z.cumsum(1)), 1); z = (z[:, s['apart']:] - z[:, :-s['apart']]) / s['apart'] ** .5; z[:, :, 0] += lead
        out.append((z.reshape(n * k, K, len(O)).transpose(1, 2).cpu().numpy(), np.zeros(n * k, int), np.repeat(np.arange(n), k), np.tile(np.arange(k), n)))
    return out


# ---------------------------------------------------------------- replay
def series(recording, place, q):
    """Order in which a device with a step of q units meets the windows: one series for every recording and every phase, which ends where a window was left out. new: the first window of its series, before which no step can be counted."""
    o = np.lexsort((place, place % q, recording)); s = np.stack((recording[o], place[o] % q), 1); new = np.r_[True, (s[1:] != s[:-1]).any(1) | (np.diff(place[o]) != q)]; n = np.diff(np.r_[np.flatnonzero(new), len(o)]); keep = np.repeat(n > 1, n); o, new = o[keep], new[keep]
    assert (np.diff(place[o])[~new[1:]] == q).all(); return o, new


def measure(c, y, new, D, size, back):
    """c [layouts, windows]: choices in the order of the device. For every change of layout D [before, middle, after] the mean over all steps at which it can happen. The contacts fail at this step (before -> middle), and others return (middle -> after).
    added: switches of the output beyond those that the last layout makes by itself, if the contacts return at once; added agreed: if they return in the first window in which middle and after choose the same;
    lost: correct outputs lost until then; waited: steps until then; changed, changed forced, refused: choices for the same window that differ between before and after, before and middle, middle and after."""
    J = c.shape[1]; go = ~new; n = int(go.sum()); own = torch.zeros_like(c, dtype=torch.bool); own[:, 1:] = c[:, 1:] != c[:, :-1]; own &= go; ok = (c == y) & go; mean = lambda x: x.sum(1, dtype=torch.float64) / n; rate, hit = mean(own), mean(ok); t = torch.arange(2 * J, device='cuda'); out = []
    order = torch.arange(len(D), device='cuda'); order = order.flip(0) if back else order
    for i in range(0, len(D), size):
        b, m, a = D[order[i:i + size]].T; B, M, A = c[b], c[m], c[a]; last = B.roll(1, 1); d = M != A                                      # last: output one step earlier
        end = torch.where(torch.cat((d, d), 1), 2 * J, t).flip(1).cummin(1).values.flip(1)[:, :J]; assert int(end.max()) < 2 * J, 'two layouts that never agree'      # first window from here on in which both agree; the last window is followed by the first
        def until(x): s = torch.cat((x, x), 1).cumsum(1, dtype=torch.int32); return mean((s.gather(1, end) - s[:, :J] + x) * go)          # sum from this step to that window
        own_ = own[m].int() - own[a].int(); out.append(torch.stack((mean((last != A) & go) - rate[a], mean((last != M) & go) - rate[m] + until(own_), until(ok[a].int() - ok[m].int()), mean((end - t[:J]) * go), mean((B != A) & go), mean((B != M) & go), mean(d & go))))
        if i // size % 20 == 19: time.sleep(.01)
    out = torch.cat(out, 1); return (out.flip(1) if back else out).cpu().numpy(), rate.cpu().numpy(), hit.cpu().numpy()


def steady(c, new, K):
    """A calmer output: it follows the decoder once the same candidate was chosen K times in a row, and begins every series with the first choice. Length of the run of equal choices, output, its switches so far and per step."""
    J = c.shape[1]; t = torch.arange(J, device='cuda'); start = new.expand_as(c).clone(); start[:, 1:] |= c[:, 1:] != c[:, :-1]; last = lambda x: torch.where(x, t, 0).cummax(1).values; run = t - last(start) + 1; o = c.gather(1, last(new | (run >= K)))
    s = torch.zeros_like(c, dtype=torch.int32); s[:, 1:] = (o[:, 1:] != o[:, :-1]) & ~new[1:]; return run, o, s.cumsum(1, dtype=torch.int32), s.sum(1, dtype=torch.float64) / int((~new).sum())


def held(c, new, S, D, at, K, agreed):
    """Switches of the calmer output beyond those that the last layout makes by itself, for changes D [before, middle, after] at the steps at [changes, steps]: the device is followed step by step until nothing differs any more."""
    run, o, total, _ = S; J = c.shape[1]; b, m, a = (x[:, None].expand_as(at).reshape(-1) for x in D.T); t = at.reshape(-1); p = t - 1; r, v, out = run[b, p], c[b, p], o[b, p]; more = torch.zeros(len(t), dtype=torch.int32, device='cuda'); live = torch.arange(len(t), device='cuda'); taken = torch.full_like(live, not agreed, dtype=torch.bool); result = torch.zeros_like(more)
    for step in range(3000):
        ca, cm, f = c[a, t], c[m, t], new[t]; taken = taken | (ca == cm); now = torch.where(taken, ca, cm); r = torch.where(f | (now != v), 1, r + 1); v = now; x = torch.where(f | (r >= K), now, out); more = more + ((x != out) & ~f).int() - (total[a, t] - torch.where(t > 0, total[a, t - 1], 0)); out = x
        done = taken & (out == o[a, t]) & ((r == run[a, t]) | (r >= K) & (run[a, t] >= K))
        if step % 10 == 9 or bool(done.all()):
            result[live[done]] = more[done]; q = ~done
            if not bool(q.any()): return result.reshape(at.shape).double().mean(1)
            live, t, a, m, r, v, out, more, taken = (x[q] for x in (live, t, a, m, r, v, out, more, taken))
        t = (t + 1) % J
    raise RuntimeError('two outputs that never meet')


def nightly(I, plan, x, rate, hit, per):
    """Per night. own: switches that the layouts in use make by themselves; right: share of correct outputs in percent; lost: points of it that an agreed return costs; waited: steps."""
    e, a, l, m = plan; s = lambda v: np.bincount(e[:, 0], a * v, I); T = np.bincount(l[:, 0], m, I); T = np.where(T > 0, T, np.nan)
    return dict({f: s(v) for f, v in x.items()}, lost=100 * s(x['lost']) / (per * T), own=per * np.bincount(l[:, 0], m * rate, I), right=100 * np.bincount(l[:, 0], m * hit, I) / T, changes=s(1.), returns=s(e[:, 2] != e[:, 3]))


def replay(what):
    Q = {}; real = what == 'run'
    for data, s in SETS.items():
        plan = G.nights(s['n']); keys = [(q, *k) for q, (_, _, X) in plan.items() for k in X]; rows = {k: plan[k[0]][2][k[1:]] for k in keys}; U = np.unique(np.concatenate([v for e, _, b, _ in rows.values() for v in (*e[:, 1:].T, b[:, 1])])); W = R.weights(U, .5, s['n'])
        D, at = np.unique(np.concatenate([np.searchsorted(U, rows[k][0][:, 1:]) for k in keys]), axis=0, return_inverse=True); at = dict(zip(keys, np.split(at.reshape(-1), np.cumsum([len(rows[k][0]) for k in keys])[:-1]))); at_block = {k: np.searchsorted(U, rows[k][2][:, 1]) for k in keys}; D = cuda(D)
        calm = {q: np.unique(np.concatenate([at[q, r, 'equal'] for r in ('all', 'wait')])) for q in plan}
        for q, (P, who, _) in plan.items(): Q[f'{q}|nights'], Q[f'{q}|who'] = np.array(P), who
        for v in s['versions'] if real else s['versions'][:1]:
            M = {}; put = lambda q, k, x: [M.setdefault((q, *k, f), []).append(u) for f, u in x.items()]
            for p, (F, y, recording, place) in enumerate(people(data, v) if real else made_up(data, v)):
                c0 = cuda(H.pick(F, W)); g = np.random.default_rng([SEED, p])
                for q in s['steps'] if v == s['versions'][0] else s['steps'][:1]:
                    o, new = series(recording, place, q); c, new, t = c0[:, cuda(o)], cuda(new), cuda(y[o].astype(np.int8)); size = int(6e6 // len(o)); z = [measure(c, t, new, D, a, b) for a, b in ((size, False), (3 * size // 4, True))]
                    assert all(np.array_equal(i, j) for i, j in zip(*z)), 'the two calculations differ'; x, rate, hit = z[0]; x = dict(zip(FIELDS, x))
                    for k in keys: put(q, k, nightly(len(plan[k[0]][0]), rows[k], {f: u[at[k]] for f, u in x.items()}, rate[at_block[k]], hit[at_block[k]], s['block'] // q))
                    if q == s['steps'][0]:                              # the calmer output, main step only
                        S = steady(c, new, s['hold']); go = torch.nonzero(~new)[:, 0]; right = ((S[1] == t) & ~new).sum(1, dtype=torch.float64).cpu().numpy() / len(go); own = S[3].cpu().numpy()
                        for w, use in calm.items():
                            when = go.expand(len(use), -1) if w == '17' and real else go[cuda(g.integers(len(go), size=(len(use), 100 if w == '79' else 2000)))]; h = {}
                            for f, agreed in (('added', False), ('added agreed', True)):
                                z = [torch.cat([held(c, new, S, D[cuda(use[i:i + b])], when[i:i + b], s['hold'], agreed) for i in range(0, len(use), b)]).cpu().numpy() for b in (max(1, 2000000 // when.shape[1]), max(1, 1500000 // when.shape[1]))]; assert np.array_equal(*z), 'the two calculations differ'; u = np.zeros(len(D)); u[use] = z[0]; h[f] = u
                            for r in ('all', 'wait'): k = w, r, 'equal'; e, a, l, m = rows[k]; I = len(plan[w][0]); put('hold', k, dict({f: np.bincount(e[:, 0], a * u[at[k]], I) for f, u in h.items()}, own=s['block'] * np.bincount(l[:, 0], m * own[at_block[k]], I), right=100 * np.bincount(l[:, 0], m * right[at_block[k]], I) / np.where((T := np.bincount(l[:, 0], m, I)) > 0, T, np.nan)))
                say(('判断' if real else '模型预期') + f'：{data}，{v}，第 {p + 1} 人完成'); time.sleep(.05)
            for (q, w, r, z, f), u in M.items(): Q[f'{w}|{data}|{v}|{q}|{r}|{z}|{f}'] = np.array(u)            # [people, nights]
    np.savez_compressed(OUT / ('observed.npz' if real else 'expected.npz'), **Q); say('判断全部算完' if real else '模型预期算完')


# ---------------------------------------------------------------- means and intervals
#            new rule, old rule: layouts, weights, return when both layouts agree
CONTRASTS = {'agreed return': (('all', 'equal', True), ('all', 'equal', False)), 'waiting': (('wait', 'equal', False), ('all', 'equal', False)), 'waiting, at least five': (('wait, five', 'equal', False), ('all', 'equal', False)), 'spares half': (('five', 'half', False), ('five', 'equal', False)),
             'new arrivals half': (('all', 'half', False), ('all', 'equal', False)), 'agreed return and half': (('all', 'half', True), ('all', 'equal', True))}


def compare(new, old, whole):
    """New rule minus old rule. new, old: one entry per dataset with arrays [people, nights]; datasets count alike. whole: also the switches that the layouts make by themselves, whose number depends on how long the device decodes."""
    est = lambda f: R.estimate([a[f] - b[f] for a, b in zip(new, old)]); mean = lambda X, f: float(np.mean([np.nanmean(np.nanmean(x[f], 0)) for x in X])); out = {f: est(f) for f in ('switches', 'added', 'own', 'right') if whole or f in ('added', 'right')}
    r = H.fieller(R, [x['added'] for x in new], [x['added'] for x in old]); out['avoided'] = dict(share=1 - r['ratio'], lo=1 - r['hi'], hi=1 - r['lo']); out['new'], out['old'] = ({f: mean(X, f) for f in X[0]} for X in (new, old))
    out['people'] = [int((np.nanmean(a['switches'] - b['switches'], 1) < 0).sum()) for a, b in zip(new, old)]; return out


def statistics(Q):
    """Nights, or the people who slept, and the people whose EEG was decoded are random. Every version and step by itself; "both": mean of the two datasets, main steps."""
    S, keep = {}, {}
    for w in ('17', '79'):
        for data, s in SETS.items():
            for v in s['versions']:
                for q in (*s['steps'], 'hold'):
                    key = f'{w}|{data}|{v}|{q}'
                    if f'{key}|all|equal|own' not in Q: continue
                    get = lambda r, z, f: H.sleepers(Q[f'{key}|{r}|{z}|{f}'], Q[f'{w}|who'])
                    def parts(rule): r, z, a = rule; own, added, right = get(r, z, 'own'), get(r, z, 'added agreed' if a else 'added'), get(r, z, 'right'); return dict(switches=own + added, added=added, own=own, right=right - get(r, z, 'lost') if a and q != 'hold' else right)
                    X = {name: (parts(new), parts(old)) for name, (new, old) in CONTRASTS.items() if q != 'hold' or name in ('agreed return', 'waiting')}; out = S[key] = {name: compare([a], [b], True) for name, (a, b) in X.items()}
                    if q == s['apart']: [x.pop('avoided') for x in out.values()]                                  # nothing is added where nothing is shared
                    if q != 'hold':
                        x = {f: get('all', 'equal', f) for f in ('added', 'changed', 'changed forced', 'refused', 'returns', 'waited', 'changes')}; out['immediate return'] = {f: float(np.nanmean(np.nanmean(u, 0))) for f, u in x.items()}; r = H.fieller(R, [x['added']], [x['changed']])
                        if q != s['apart']: out['immediate return']['seen'] = dict(share=r['ratio'], lo=r['lo'], hi=r['hi'])
                        out['immediate return']['wait_seconds'] = out['immediate return']['waited'] / out['immediate return']['returns'] * q * s['unit']; X['seen'] = x
                    if q == s['steps'][0] or q == 'hold' and v == s['versions'][0]: keep.setdefault((w, 'hold' if q == 'hold' else ('first', 'second')[s['versions'].index(v)]), []).append(X)
    for (w, kind), X in keep.items():
        if len(X) < 2: continue
        S[f'{w}|both|{kind}'] = {name: compare(*zip(*(x[name] for x in X)), name == 'agreed return') for name in X[0] if name != 'seen'}
        if kind != 'hold': r = H.fieller(R, [x['seen']['added'] for x in X], [x['seen']['changed'] for x in X]); S[f'{w}|both|{kind}']['immediate return'] = dict({f: float(np.mean([np.nanmean(np.nanmean(x['seen'][f], 0)) for x in X])) for f in X[0]['seen']}, seen=dict(share=r['ratio'], lo=r['lo'], hi=r['hi']))
    return S


def verdict(S):
    """The rules for the text, fixed in the protocol. Primary: agreed return, both sets of nights, first analyses, main steps."""
    P = {w: S[f'{w}|both|first']['agreed return'] for w in ('17', '79')}; p = {w: x['switches']['p'] for w, x in P.items()}; low, high = sorted(p, key=p.get); holm = {low: min(1., 2 * p[low])}; holm[high] = min(1., max(p[high], holm[low])); X = {(w, d): S[f'{w}|{d}|{s["versions"][0]}|{s["steps"][0]}'] for w in P for d, s in SETS.items()}
    word = lambda r: dict(word='fewer' if r['hi'] < 0 else 'more' if r['lo'] > 0 else 'open', **{q: r[q] for q in ('mean', 'lo', 'hi')}); out = dict(primary={w: dict(switches=x['switches']['mean'], p=holm[w], same_sign=all(X[w, d]['agreed return']['switches']['mean'] < 0 for d in SETS), accurate=x['right']['lo'] > -.5) for w, x in P.items()})
    for x in out['primary'].values(): x['met'] = x['switches'] < 0 and x['p'] < .05 and x['same_sign'] and x['accurate']
    out['confirmed'] = all(x['met'] for x in out['primary'].values()); out['single'] = {name: {f'{w}|{d}': word(x[name]['switches']) for (w, d), x in X.items()} for name in CONTRASTS}
    if '17|both|hold' in S: out['calmer output'] = {w: word(S[f'{w}|both|hold']['agreed return']['switches']) for w in P}
    return out


def report(S, M=None):
    f = lambda r: '%.3f [%.3f, %.3f]' % (r['mean'], r['lo'], r['hi']); g = lambda r: '%.0f%% [%.0f, %.0f]' % (100 * r['share'], 100 * r['lo'], 100 * r['hi']) if r else '-'
    for key, X in S.items():
        print(f'\n===== {key}'); i = X.get('immediate return')
        if i: print('  immediate return: %.2f changes, %.2f returns, %.3f changed choices, %.3f added switches, seen %s%s' % (i['changes'], i['returns'], i['changed'], i['added'], g(i.get('seen')), ', wait %.1f s per return' % i['wait_seconds'] if 'wait_seconds' in i else ''))
        for name, x in X.items():
            if name == 'immediate return': continue
            y = M[key][name] if M and key in M else None; own = f'switches {x["old"]["switches"]:.1f} -> {x["new"]["switches"]:.1f}: {f(x["switches"])}' + (' (model %.3f)' % y['switches']['mean'] if y else '') + f' | own {f(x["own"])} | ' if 'own' in x else ''
            print('  %-24s %sadded %.3f -> %.3f: %s%s, avoided %s | points %s | people %s' % (name, own, x['old']['added'], x['new']['added'], f(x['added']), ' (model %.3f)' % y['added']['mean'] if y else '', g(x.get('avoided')), f(x['right']), x['people']))


if __name__ == '__main__':
    what = sys.argv[1]; lock = HERE / 'lock.json'
    if not FAKE and lock.exists():
        for f, h in json.loads(lock.read_text())['sha256'].items(): assert sha(HERE / f) == h, f'{f} differs from the locked one'
    if what in ('decode', 'run'): assert FAKE or lock.exists(), 'not locked'
    if what == 'known': known()
    elif what == 'decode': decode(sys.argv[2:])
    elif what in ('expect', 'run'): replay(what)
    else:
        S = {f: statistics(dict(np.load(OUT / f'{f}.npz'))) for f in ('expected', 'observed') if (OUT / f'{f}.npz').exists()}
        if 'observed' in S: S['verdict'] = verdict(S['observed']); report(S['observed'], S.get('expected')); print('\nrules for the text:', json.dumps(S['verdict'], indent=1))
        else: report(S['expected'])
        (OUT / ('results.json' if 'observed' in S else 'expected.json')).write_text(json.dumps(S, indent=1)); say('统计完成')
