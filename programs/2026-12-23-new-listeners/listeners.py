"""Sixth test: do the three main findings hold in new listeners? See protocol.zh-CN.md.
Recordings: Zenodo 10803261 (Peking, 16 listeners, four talkers) and OpenNeuro ds004015 v1.0.2 (Oldenburg, 36 listeners, two talkers).

python -I -B listeners.py blocks        before the lock, from the tables of markers alone: ten-minute blocks of Oldenburg that can be used -> blocks.csv
python -I -B listeners.py fetch DIR     the recordings (Peking 2.5 GB; Oldenburg 2.9 GB, read twice and compared) -> recordings.json
python -I -B listeners.py prepare DIR   trials, filters, lower sampling rate, computed twice -> DIR/signals.npz, trials.csv
python -I -B listeners.py decode DIR    scores of every subset of four pairs, on the GPU, computed twice -> scores.npz, accuracy.json
python -I -B listeners.py run           choices under all swaps and under the failures of 79 nights, on the GPU, computed twice -> swaps.npz, nights.npz, layouts.npz, order.json
python -I -B listeners.py results       statistics and verdicts -> results.json

Decoders, weights, rules, model and intervals are those of the earlier tests; test_old.py applies the functions below to the recordings of the paper.
Runs on ys, one process. EXPERIMENTS: folder of the earlier experiments; OUT: results; STATUS: file for progress lines.
CHECKED=1: go on although the decoders are less accurate than expected, after a search for errors."""
import sys, os, io, csv, json, time, struct, hashlib, zipfile, itertools, importlib.util, http.client, urllib.request
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scipy import signal, stats
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
E, OUT = Path(os.environ.get('EXPERIMENTS', HERE.parent)), Path(os.environ.get('OUT', HERE))
SETS = {'Peking': (10, 8), 'Oldenburg': (8, 6)}                         # left-right pairs; pairs in use when the worst swap is measured (all but two, as in the paper)
CHANCE, LOWEST = {'Peking': 25., 'Oldenburg': 50.}, {'Peking': 30., 'Oldenburg': 55.}      # accuracy by chance; stop below the second limit and search for errors first
FEWEST = 20                                                             # usable windows of one minute that a listener must have
EARLIER = {'2026-12-23-home-nights/home.py': 'c54b8f256ae0c04a2ac6877b1495cc9cb311493080c11e74f39781e32f06e3ae',
           '2026-12-23-home-nights/states.csv': '9315b08380d0e7bea19aa56cbbc14c8e36163f9a4b0d7d0cdc964067107da763',
           '2026-12-23-real-nights/replay.py': '1bd3944951d9e6346f8c4d6832a8dd0db9067606ef0b174e6e6a04a08fe80846',
           '2026-12-22-nemar-joint-tuning/run.py': '544e12cefc25e454b745e49e1abb420cfc9c9fef2dd1c530314ba41bf1522325',
           '2026-12-08-nemar-fourtalker-loso/four_envelopes.npz': '9a0af1e7b42d5667af8289a9d4a6c4ee4d1ee043104880f781fb2069af03c76a'}


def say(text):
    print(text, flush=True)
    if os.environ.get('STATUS'):
        with open(os.environ['STATUS'], 'a') as h: h.write(time.strftime('%H:%M:%S ') + '第六次检验：' + text + '\n')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def earlier(name):
    """A program or file of an earlier test, only if it is unchanged."""
    f = E / name; assert sha(f) == EARLIER[name], f'{name} differs from the locked one'
    if f.suffix != '.py': return f
    s = importlib.util.spec_from_file_location(f'{f.stem}_{f.parent.name}'.replace('-', '_'), f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def replays():
    """The fifth test with its 79 nights, and the replay of the third test, also for eight pairs."""
    H = earlier('2026-12-23-home-nights/home.py'); H.OUT = earlier('2026-12-23-home-nights/states.csv').parent; R = H.earlier()
    S = np.array([sum(1 << i for i in s) for s in itertools.combinations(range(8), 4)], np.int64); R.GEO[8] = S, R.bits(S[:, None] & S); return H, R


# ---------------------------------------------------------------- recordings
BUCKET = 'https://s3.amazonaws.com/openneuro.org/ds004015/'
ARCHIVE, SIZE, MD5 = 'https://zenodo.org/api/records/10803261/files/ear_raw.zip/content', 2458959089, '1b5300d128a0d0b75cae639b703824a4'
FS, MINUTE, TEN = 500, 30000, 300000                                    # samples per second, per trial of Peking and per block of Oldenburg
OLD_NAMES = ['R08', 'R07', 'R06', 'R05', 'R04', 'R03', 'R02', 'R01', 'L08', 'L07', 'L06', 'L05', 'L04b', 'L04a', 'L04', 'L03', 'L02', 'L01']      # Oldenburg
PEK_NAMES = [f'UNI {i:02d}' for i in range(1, 33)] + [f'BIP {i:02d}' for i in range(1, 5)] + [f'AUX {i}-{j}' for i in (1, 2, 3) for j in (1, 2, 3)] + ['SpO2', 'PLETH', 'HRate', 'Stat', 'TRIGGERS', 'STATUS', 'Counter 2power24']
EIGHT = [OLD_NAMES.index(f'{ear}0{i}') for ear in 'LR' for i in range(1, 9)]       # contacts 1 to 8 on the left, then on the right; L04a and L04b have no partner
TEN_PAIRS = [10 + i for i in range(10)] + [9 - i for i in range(10)]    # the same order for Peking: UNI 11 to 20 are L1 to L8 with 4a and 4b, UNI 10 to 1 their partners, as in the paper


def read(url, first=None, last=None):
    """Bytes first to last of a file, or all of it; repeated after a failure."""
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={} if first is None else {'Range': f'bytes={first}-{last}'}), timeout=60) as r:
                if first is None or r.status == 206:
                    x = r.read()
                    if first is None or len(x) == last - first + 1: return x
        except (OSError, http.client.HTTPException): pass
        time.sleep(2 ** attempt / 2)
    raise RuntimeError(f'no answer for {url}')


def path(person, what): return f'sub-{person:03d}/eeg/sub-{person:03d}_task-AttendedSpeakerParadigmcEEGridAttention_{what}'


def blocks():
    """Oldenburg: blocks 1 to 5 (their speech envelopes were released) in which both books were equally loud and which were recorded to the end."""
    table = lambda f: list(csv.DictReader(io.StringIO(read(BUCKET + f).decode()), delimiter='\t')); rows = []
    for p in table('participants.tsv'):
        n = int(p['participant_id'][4:]); marks = [(float(e['onset']), e['value']) for e in table(path(n, 'events.tsv'))]; end = json.loads(read(BUCKET + path(n, 'eeg.json')))['RecordingDuration']
        assert [r['name'] for r in table(path(n, 'channels.tsv'))] == OLD_NAMES
        for b, a in enumerate((t for t, v in marks if v == 'StartTrigger'), 1):
            equal = p['orig_study'] == 'jaeger2020' or b == 1 or p['con_order'][b - 2] == 'O'; mode = {v for t, v in marks if a <= t < a + 600 and v in ('omni', 'beam')}; assert not mode or b == 1 or mode == {'omni' if equal else 'beam'}, (n, b, mode)
            if b <= 5 and equal and a + 600 <= end: assert not any(v == 'boundary' and a < t < a + 600 for t, v in marks); rows.append(dict(person=n, block=b, start=round(a * FS), attended=dict(left=1, right=2)[p['attended_ch']], study=p['orig_study']))
    with open(HERE / 'blocks.csv', 'w', newline='') as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(len(rows), 'blocks of', len({r['person'] for r in rows}), 'people')


def table_of_blocks(): return [{k: v if k == 'study' else int(v) for k, v in r.items()} for r in csv.DictReader(open(HERE / 'blocks.csv'))]


def fetch(raw):
    f, step, done, hash_ = raw / 'ear_raw.zip', 1 << 25, {}, lambda x: hashlib.sha256(x).hexdigest()
    with ThreadPoolExecutor(4) as pool:
        with open(f, 'wb') as h:
            for i, x in enumerate(pool.map(lambda a: read(ARCHIVE, a, min(a + step, SIZE) - 1), range(0, SIZE, step)), 1):
                h.write(x)
                if i % 15 == 0: say('北京大学的录音已下载 %.1f / 2.5 GB' % (i * step / 1e9))
        with open(f, 'rb') as h: assert hashlib.file_digest(h, 'md5').hexdigest() == MD5, 'not the released archive'
        done['ear_raw.zip'] = MD5; say('北京大学的录音下载完成，校验值相符')
        for book, part in itertools.product((1, 2), range(1, 6)): x = read(f'{BUCKET}stimuli/Mirkovic2016_{book}_{part}.mat'); assert x == read(f'{BUCKET}stimuli/Mirkovic2016_{book}_{part}.mat'); (raw / f'envelope_{book}_{part}.mat').write_bytes(x); done[f'envelope_{book}_{part}.mat'] = hash_(x)
        def one(q):
            a = q['start'] * 4 * len(OLD_NAMES); u, r = BUCKET + path(q['person'], 'eeg.fdt'), (a, a + TEN * 4 * len(OLD_NAMES) - 1); x = read(u, *r); assert hash_(x) == hash_(read(u, *r)), q
            name = f'{q["person"]:03d}-{q["block"]}.f4'; (raw / name).write_bytes(x); assert hash_((raw / name).read_bytes()) == hash_(x); return name, hash_(x)
        B = table_of_blocks()
        for i, (name, h) in enumerate(pool.map(one, B), 1):
            done[name] = h
            if i % 20 == 0 or i == len(B): say(f'奥尔登堡的录音已下载 {i} / {len(B)} 段')
    (OUT / 'recordings.json').write_text(json.dumps(done, indent=1)); say('下载完成')


def poly5(b):
    """Samples [time, 52] of one file of Peking (TMSi Poly5, version 2.03): 217 bytes, 136 bytes for each of 104 half signals, then blocks of 78 samples, each after 86 bytes."""
    (rate,), (halves, n), (count, per, size) = struct.unpack_from('<H', b, 114), struct.unpack_from('<HI', b, 119), struct.unpack_from('<IHH', b, 143)
    names = [b[217 + 136 * i + 1:217 + 136 * i + 41].decode().rstrip('\0 ') for i in range(0, halves, 2)]
    assert b.startswith(b'POLY SAMPLE FILEversion 2.03\r\n\x1a') and names == ['(Lo) ' + q for q in PEK_NAMES] and (rate, per, size) == (FS, 78, 78 * 52 * 4) and count == -(-n // per), 'not the expected file'
    first, step = 217 + 136 * halves, 86 + size; assert np.array_equal(np.ndarray((count,), '<u4', b, first, (step,)), np.arange(count) * per); x = np.empty((n, 52), '<f4')
    x[:(count - 1) * per] = np.ndarray((count - 1, per, 52), '<f4', b, first + 86, (step, 208, 4)).reshape(-1, 52); x[(count - 1) * per:] = np.ndarray((n - (count - 1) * per, 52), '<f4', b, first + (count - 1) * step + 86); return x


def trials(v, wrong={}):
    """First and last marker of the 40 trials from the trigger channel, after the authors' program cuteeg.m: 255 at rest, 255 minus the number of the trial for a few samples at its start and end. The first sample of a marker can still be
    on its way to the right value, so the last one counts, from where it first appears. wrong: markers that cuteeg.m corrects (number of the marker: trial). A trial counts if exactly one pair of its markers is 58 to 62 s apart."""
    v = v.astype(int); z = np.flatnonzero(v == 0); v = v[:z[0]] if len(z) else v; t = np.flatnonzero(v != 255); groups = np.split(t, np.flatnonzero(np.diff(t) >= 10) + 1) if len(t) else []; code = np.array([255 - v[g[-1]] for g in groups]); at = np.array([g[v[g] == v[g[-1]]][0] for g in groups])
    for i, c in wrong.items(): code[i - 1] = c
    out = {}
    for c in range(1, 41): p = [(a, b) for a, b in itertools.combinations(at[code == c].tolist(), 2) if 58 * FS <= b - a <= 62 * FS]; out[c] = p[0] if len(p) == 1 else None
    return out


def minute(x):
    """Four talkers: one trial [30000, 20] to 2-8 Hz and 64 samples per second."""
    x = signal.sosfiltfilt(signal.butter(4, (2, 8), 'bandpass', fs=FS, output='sos'), np.asarray(x, float), axis=0); return signal.resample_poly(x - x.mean(0), 16, 125, axis=0)


def slow(x, fs): return signal.sosfiltfilt(signal.butter(2, (1, 9), 'bandpass', fs=fs, output='sos'), np.asarray(x, float), axis=0, padtype='odd', padlen=12)      # two talkers: 1-9 Hz


def useful(x):
    """One minute of recording can be used: no missing values, and every subset of four pairs has a signal (a saturated amplifier returns constants)."""
    n = x.shape[1] // 2; flat = x.min(0) == x.max(0); return bool(np.isfinite(x).all() and (flat[:n] & flat[n:]).sum() < 4)


def envelope(x):
    """Released envelope (magnitude below 8 Hz, 64 samples per second) to 1-9 Hz and 20 samples per second, first 600 s."""
    x = signal.resample_poly(slow(x, 64)[:38400], 5, 16); return (x - x.mean()) / x.std(ddof=1)


def prepare(raw):
    A, B = zipfile.ZipFile(raw / 'ear_raw.zip'), table_of_blocks(); H = json.loads((OUT / 'recordings.json').read_text()); books = {(k, b): envelope(loadmat(raw / f'envelope_{k}_{b}.mat')['env_resampled'][:, 0]) for k in (1, 2) for b in range(1, 6)}; twice = []
    for order in (1, -1):                                               # everything twice, in another order, because the memory of ys may fail without a message
        X, ok, rows, Z, good = np.zeros((640, 3840, 20)), np.zeros(640, bool), [None] * 640, np.zeros((len(B), 12000, 16)), np.zeros((len(B), 10), bool)
        for p in range(16)[::order]:
            x = poly5(A.read(f'sub{p + 1}/sub{p + 1}.Poly5')); T = trials(x[:, PEK_NAMES.index('TRIGGERS')], {67: 12} if p == 4 else {})
            for c, t in T.items():
                i = 40 * p + c - 1; e = x[t[0]:t[0] + MINUTE, TEN_PAIRS] if t else x[:0, TEN_PAIRS]; ok[i] = len(e) == MINUTE and useful(e); rows[i] = dict(person=p + 1, trial=c, start=t and t[0], end=t and t[1], used=int(ok[i]))
                if ok[i]: X[i] = minute(e)
            say(f'北京大学第 {p + 1} 人：{ok[40 * p:40 * p + 40].sum()} 段可用')
        for i, q in list(enumerate(B))[::order]:
            b = (raw / f'{q["person"]:03d}-{q["block"]}.f4').read_bytes(); assert hashlib.sha256(b).hexdigest() == H[f'{q["person"]:03d}-{q["block"]}.f4']; e = np.frombuffer(b, '<f4').reshape(TEN, len(OLD_NAMES))[:, EIGHT]; good[i] = [useful(e[m:m + MINUTE]) for m in range(0, TEN, MINUTE)]
            if np.isfinite(e).all(): Z[i] = slow(e, FS)[::25]
            else: good[i] = False                                       # the filter would spread a missing value over the whole block
        say(f'奥尔登堡：{good.sum()} / {good.size} 分钟可用'); twice.append((X, ok, Z, good))
    assert all(np.array_equal(a, b) for a, b in zip(*twice)), 'the two calculations differ'; X[~ok] = np.random.default_rng(0).normal(size=(int((~ok).sum()), 3840, 20))      # trials left out get noise, which is never used
    Y = np.array([[books[k, q['block']] for k in (q['attended'], 3 - q['attended'])] for q in B]).transpose(0, 2, 1)       # attended book first; the left ear heard book 1, the right ear book 2
    some = good.any(1); np.savez(raw / 'signals.npz', X=X, ok=ok, Z=Z[some], Y=Y[some], good=good[some], person=np.array([q['person'] for q in B])[some], block=np.array([q['block'] for q in B])[some])
    rows += [dict(person=q['person'], trial=q['block'], start=q['start'], end=q['start'] + TEN, used=int(g.sum())) for q, g in zip(B, good)]
    with open(OUT / 'trials.csv', 'w', newline='') as f: w = csv.DictWriter(f, ['data', *rows[0]]); w.writeheader(); w.writerows(dict(data='Peking' if i < 640 else 'Oldenburg', **r) for i, r in enumerate(rows))
    say('录音已切分、滤波并降低采样率，两遍结果相同')


# ---------------------------------------------------------------- decoders
def four(T, X, ok, order):
    """Four talkers: scores [trials, subsets, talkers], attended talker first. The decoder of the paper (T): 33 lags of 1/64 s, covariance shrunk for every training listener; tested on one listener and one of four groups of mixtures, trained on the other listeners and groups."""
    import torch
    Y = np.load(earlier('2026-12-08-nemar-fourtalker-loso/four_envelopes.npz'))['envelopes'].astype(float); Y = Y - Y.mean(1, keepdims=True); Y /= Y.std(1, ddof=1, keepdims=True)
    F = T.Fit(X, Y); W = torch.zeros(210, 64, 660, device=F.dev); S = np.full((640, 210, 4), np.nan)
    for l in order:
        a = F.layout(l, ok); one = torch.eye(a[1], device=F.dev)
        for f in range(4):
            C, v, s, r = F.cov(a, T.TRI[f]); L = (1 - s)[:, None, None] * C + (s * v)[:, None, None] * one; w = torch.zeros(16, 660, device=F.dev); w[:, a[0]] = F.car(T.solve(L.sum(0) - L, r.sum(0) - r), 1); W[l, [4 * i + f for i in range(16)]] = w
        time.sleep(.02)
    for t in np.flatnonzero(ok): S[t] = T.corr(F.lag(torch.tensor(X[t], device=F.dev)) @ W[:, 4 * T.PID[t] + T.GRP[t]].T, torch.tensor(Y[t % 40], device=F.dev)).cpu().numpy(); time.sleep(.001)
    assert np.isfinite(S[ok]).all(); return S


def two(Z, Y, folds, order):
    """Two talkers: scores [recordings, ten windows of 60 s, subsets, talkers], attended talker first. The decoder of the paper: nine lags of 1/20 s, subset referenced to its mean and scaled to unit norm in every recording, covariance shrunk
    (Ledoit-Wolf) for every training listener. folds: for every recording the recordings of each training listener; training listeners count alike."""
    import torch
    torch.set_default_dtype(torch.float64); R, n, N = len(Z), Z.shape[1], Z.shape[2] // 2; S = list(itertools.combinations(range(N), 4)); Z, Y = (torch.as_tensor(q, device='cuda') for q in (Z, Y)); sets = sorted({s for f in folds for s in f})
    M, K = np.zeros((R, len(sets))), np.zeros((len(sets), R)); [M.__setitem__((r, sets.index(s)), 1 / len(f)) for r, f in enumerate(folds) for s in f]; [K.__setitem__((j, list(s)), 1.) for j, s in enumerate(sets)]; M, K = (torch.as_tensor(q, device='cuda') for q in (M, K))
    E_ = Y.reshape(R, 10, n // 10, 2); E_ = E_ - E_.mean(2, keepdim=True); E_ = E_ / E_.norm(dim=2, keepdim=True); m = n * K.sum(1); out = np.zeros((R, 10, len(S), 2)); total = lambda a: (K @ a.reshape(R, -1)).reshape(len(sets), *a.shape[1:]); one = torch.eye(72, device='cuda')
    for j in order:
        z = Z[:, :, [*S[j], *[N + i for i in S[j]]]]; z = z - z.mean(2, keepdim=True); z = z / z.square().sum((1, 2), keepdim=True).sqrt(); L = torch.zeros(R, n, 8, 9, device='cuda')
        for l in range(9): L[:, :n - l, :, l] = z[:, l:]
        L = L.reshape(R, n, 72); q = L.square().sum(2); s, G, u4, u3, c = (total(a) for a in (L.sum(1), L.mT @ L, q.square().sum(1), (q[:, None] @ L)[:, 0], (Y[:, None, :, 0] @ L)[:, 0]))
        mu = s / m[:, None]; g = G - m[:, None, None] * mu[:, :, None] * mu[:, None]; C = g / (m - 1)[:, None, None]; v = C.diagonal(dim1=1, dim2=2).mean(1); u = mu.square().sum(1); size = C.square().sum((1, 2))
        b4 = u4 + 4 * torch.einsum('ka,kab,kb->k', mu, G, mu) - 4 * (mu * u3).sum(1) + 2 * u * G.diagonal(dim1=1, dim2=2).sum(1) - 3 * m * u ** 2      # sum of the fourth powers of the lengths of the centered samples
        b = ((b4 - 2 * (C * g).sum((1, 2)) + m * size) / (size - 72 * v ** 2) / m ** 2).clamp(0, 1); C = (1 - b)[:, None, None] * C + (b * v)[:, None, None] * one
        w = torch.linalg.solve((M @ C.reshape(len(sets), -1)).reshape(R, 72, 72), M @ (c / m[:, None])); r = (L @ w[:, :, None]).reshape(R, 10, n // 10); r = r - r.mean(2, keepdim=True); r = r / r.norm(dim=2, keepdim=True); out[:, :, j] = torch.einsum('rwt,rwtk->rwk', r, E_).cpu().numpy(); time.sleep(.05)
    return out


def twice(f, n, what):
    a, b = f(range(n)), f(range(n)[::-1]); assert np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b)) < 1e-12, 'the two calculations differ'; say(what + '解码完成，两遍结果相同'); return a


def decode(raw):
    z = np.load(raw / 'signals.npz'); T = earlier('2026-12-22-nemar-joint-tuning/run.py'); X, ok = z['X'], z['ok']; P, B = z['person'], z['block']
    folds = [[tuple(np.flatnonzero((P == s) & (B != b)).tolist()) for s in np.unique(P) if s != p and ((P == s) & (B != b)).any()] for p, b in zip(P, B)]      # other listeners, other parts of the books
    F = dict(Peking=twice(lambda o: four(T, X, ok, o), 210, '北京大学'), Oldenburg=twice(lambda o: two(z['Z'], z['Y'], folds, o), 70, '奥尔登堡')); np.savez_compressed(OUT / 'scores.npz', **F, ok=ok, good=z['good'], person=P, block=B); right = {}
    for d, L in listeners().items():                                    # accuracy with all pairs and equal weights
        a = np.array([100 * (F.mean(1).argmax(1) == 0).mean() for F in L]); right[d] = dict(mean=a.mean(), sd=a.std(ddof=1), people=a.tolist(), windows=[len(F) for F in L]); say('%s：全部触点等权，准确率 %.1f%%（随机 %.0f%%）' % (d, a.mean(), CHANCE[d]))
    (OUT / 'accuracy.json').write_text(json.dumps(right, indent=1))


def listeners():
    """Scores [windows, subsets, talkers] of every new listener with at least FEWEST usable windows of one minute, attended talker first."""
    z = np.load(OUT / 'scores.npz'); L = dict(Peking=[z['Peking'][40 * p:40 * p + 40][z['ok'][40 * p:40 * p + 40]] for p in range(16)], Oldenburg=[z['Oldenburg'][z['person'] == p][z['good'][z['person'] == p]] for p in np.unique(z['person'])])
    return {d: [F for F in x if len(F) >= FEWEST] for d, x in L.items()}


# ---------------------------------------------------------------- choices
def worst(F, N, m, p):
    """Changed choices, in % of the windows, when two of m pairs are replaced by the two spare pairs: mean over all swaps; the person's own worst swap; the swap that is worst in one half of the windows, measured in the other half (mean over 1,000 random halves, both ways).
    [3, 41]: equal weights, then 40 draws of random weights for every subset and layout (exponential, rescaled). Draws and halves are those of the paper."""
    import torch
    L, S = (list(itertools.combinations(range(N), q)) for q in (m, 4)); on = np.array([[set(s) <= set(l) for s in S] for l in L]); i, j = np.array([(a, b) for a, b in itertools.combinations(range(len(L)), 2) if len(set(L[a]) & set(L[b])) == m - 2]).T
    W = np.array([on * 1.] + [on * np.random.default_rng([N, d]).exponential(size=on.shape) for d in range(40)]); W /= W.sum(2, keepdims=True); g = np.random.default_rng([2026122301, p - 1]); A = np.array([g.permutation(len(F)) < len(F) // 2 for _ in range(1000)]); out = []
    for way in (1, -1):
        s = torch.einsum('dls,tsk->dtlk', torch.as_tensor(W[:, ::way].copy(), device='cuda'), torch.as_tensor(np.ascontiguousarray(F), device='cuda')); top = s.topk(2, -1); assert float((top.values[..., 0] - top.values[..., 1]).min()) > 1e-12, 'tie'
        c = top.indices[..., 0]; c = c.flip(2) if way < 0 else c; x = (c[:, :, i] != c[:, :, j]).double(); held = torch.zeros(41, device='cuda', dtype=torch.float64)
        for a in (A, ~A)[::way]: a = torch.as_tensor(a, device='cuda').double(); n = a @ x; k = (n == n.amax(2, keepdim=True)).double(); b = 1 - a; held += (((b @ x) / b.sum(1)[:, None] * k).sum(2) / k.sum(2)).mean(1) / 2
        out.append(100 * torch.stack((x.mean((1, 2)), x.mean(1).amax(1), held)).cpu().numpy()); time.sleep(.01)
    assert np.abs(out[0] - out[1]).max() < 1e-9, 'the two calculations differ'; return out[0]


USED = [('all', 'equal'), ('wait', 'equal'), ('wait, five', 'equal'), ('five', 'equal'), ('five', 'half')]       # rules of the fifth test; "wait, five" is needed only for the check of Theorem A


def nights(H, R, L, n):
    """Listeners L with n stored pairs during the 79 nights: what the model expects and what the decisions show, {(kind, rule, weights, measure): [people, nights]}; person of every night; comparisons for Theorem A; random assignments."""
    keep = {}; names, P, D = H.plans('pairs', n, keep); P, D = {q: P[q] for q in USED}, {q: D[q] for q, w in USED if w == 'equal'}; pairs = {q: R.bits(b[:, 1] & 1023) for q, (_, (b, _)) in P.items()}; Q, checks = {}, []
    for F in L:
        y = np.zeros(len(F), int); x, c = H.seen(R, F, y, n, P, D, len(names) * H.DRAWS); checks.append(c)
        for kind, v in (('expected', H.expected(R, F, y, n, P)), ('observed', x)):
            for q, s in v.items():
                for f, u in H.nightly(len(names), P[q], *s, pairs[q]).items(): Q.setdefault((kind, *q, f), []).append(u)
    return {q: np.array(u) for q, u in Q.items()}, np.array([q[0] for q in names]), checks, {q.split('|', 1)[1]: u for q, u in keep.items()}


def run():
    a = json.loads((OUT / 'accuracy.json').read_text()); assert all(a[d]['mean'] >= LOWEST[d] for d in SETS) or 'CHECKED' in os.environ, 'decoders less accurate than expected: search for wrong times, labels or channels first'
    H, R = replays(); L = listeners(); W, Q, C, K = {}, {}, {}, {}
    for d, (n, m) in SETS.items():
        W[d] = np.array([worst(F, n, m, p) for p, F in enumerate(L[d], 1)]); say(f'{d}：各人最坏的换位已算完'); q, who, C[d], k = nights(H, R, L[d], n); K.update(k); Q.update({'|'.join((d, *j)): v for j, v in q.items()}); say(f'{d}：79 夜的重放已算完')
    np.savez_compressed(OUT / 'swaps.npz', **W); np.savez_compressed(OUT / 'nights.npz', who=who, **Q); np.savez_compressed(OUT / 'layouts.npz', **K); (OUT / 'order.json').write_text(json.dumps(C)); say('判断全部算完；定理 A 核对 %d 处，没有违反' % sum(x[0] for v in C.values() for x in v))


# ---------------------------------------------------------------- statistics
SWAP = ('all swaps', 'worst swap', 'worst swap, other windows')
PRIMARY = {1: 'equal against random weights, worst swap in other windows', 2: 'new arrivals half against equal weights, per change', 3: 'waiting against sqrt(1/2) x immediate return, per night'}
LIMIT = {2: -.5, 3: -1.}                                                # lowest acceptable accuracy difference in percentage points, as in the fifth test


def between(parts):
    """People are the units and datasets count alike: mean of the means, t interval with Satterthwaite's degrees of freedom."""
    v = [x.var(ddof=1) / len(x) / len(parts) ** 2 for x in parts]; V = sum(v); d = float(np.mean([x.mean() for x in parts])); assert V > 0; df = V ** 2 / sum(a * a / (len(x) - 1) for a, x in zip(v, parts)); h = stats.t.ppf(.975, df) * V ** .5
    return dict(mean=d, lo=float(d - h), hi=float(d + h), p=float(2 * stats.t.sf(abs(d) / V ** .5, df)), df=float(df), each=[float(x.mean()) for x in parts])


def statistics(H, R, W, Q, who, sets):
    """All contrasts for both datasets together and for each. W: swaps, Q: nights, who: person of every night."""
    both = lambda f, X: dict(both=f([X[d] for d in sets]), **{d: dict(f([X[d]]), below=int((np.nanmean(X[d].reshape(len(X[d]), -1), 1) < 0).sum()), people=len(X[d])) for d in sets}); S = dict(swaps={}, nights={})
    for i, q in enumerate(SWAP): S['swaps'][q] = dict(both(between, {d: W[d][:, i, 0] - W[d][:, i, 1:].mean(1) for d in sets}), equal={d: float(W[d][:, i, 0].mean()) for d in sets})
    for kind in ('observed', 'expected'):
        get = lambda d, a, f: Q[d, kind, *a, f]; over = lambda a, b, f, t=1.: both(R.estimate, {d: H.sleepers(get(d, a, f) - t * get(d, b, f), who) for d in sets}); wait, all_, five, half = ('wait', 'equal'), ('all', 'equal'), ('five', 'equal'), ('five', 'half')
        S['nights'][kind] = dict(half=over(half, five, 'per'), half_accuracy=over(half, five, 'right'), wait=over(wait, all_, 'changed', H.BOUND), wait_accuracy=over(wait, all_, 'right'), wait_plain=over(wait, all_, 'changed'),
                                 ratio=dict(both=H.fieller(R, *([H.sleepers(get(d, a, 'changed'), who) for d in sets] for a in (wait, all_))), **{d: H.fieller(R, *([H.sleepers(get(d, a, 'changed'), who)] for a in (wait, all_))) for d in sets}),
                                 means={d: {f'{a}, {b}': {f: float(np.nanmean(H.sleepers(get(d, (a, b), f), who))) for f in ('changes', 'changed', 'per', 'right')} for a, b in USED} for d in sets})
    N = S['nights']['observed']; J = {1: S['swaps'][SWAP[2]]['both'], 2: N['half']['both'], 3: N['wait']['both']}; top = 0.; S['primary'] = {}
    for i, j in enumerate(sorted(J, key=lambda j: J[j]['p'])):          # Holm's correction for three tests
        top = max(top, min(1., (3 - i) * J[j]['p'])); S['primary'][j] = dict(J[j], what=PRIMARY[j], holm=top, verdict='not distinguished' if top >= .05 else 'less' if max(J[j]['each']) < 0 else 'more' if min(J[j]['each']) > 0 else 'datasets disagree')
    for j, v in S['primary'].items(): a = {2: N['half_accuracy'], 3: N['wait_accuracy']}.get(j); v['holds'] = v['verdict'] == 'less' and (a is None or a['both']['lo'] > LIMIT[j])
    return S


def results():
    H, R = replays(); W, z = dict(np.load(OUT / 'swaps.npz')), dict(np.load(OUT / 'nights.npz')); who = z.pop('who'); S = statistics(H, R, W, {tuple(k.split('|')): v for k, v in z.items()}, who, list(SETS)); S['accuracy'] = json.loads((OUT / 'accuracy.json').read_text())
    S['theorem'] = {d: np.sum(v, 0).tolist() for d, v in json.loads((OUT / 'order.json').read_text()).items()}; (OUT / 'results.json').write_text(json.dumps(S, indent=1)); report(S); say('统计完成')


def report(S):
    f = lambda r: '%+.2f [%+.2f, %+.2f]' % (r['mean'], r['lo'], r['hi']); line = lambda r: f'both {f(r["both"])} p {r["both"]["p"]:.1e} | ' + ' | '.join(f'{d} {f(x)}, below in {x["below"]} of {x["people"]}' for d, x in r.items() if d not in ('both', 'equal'))
    for q, r in S['swaps'].items(): print(f'{q}: equal weights', {d: round(x, 2) for d, x in r['equal'].items()}, '| equal minus random', line(r))
    for kind, N in S['nights'].items():
        for q in ('half', 'half_accuracy', 'wait', 'wait_accuracy', 'wait_plain'): print(kind, q, line(N[q]))
        print(kind, 'waiting saves, %:', {d: '%.1f [%.1f, %.1f]' % (100 - 100 * x['ratio'], 100 - 100 * x['hi'], 100 - 100 * x['lo']) for d, x in N['ratio'].items()})
    for j, v in sorted(S['primary'].items()): print('primary', j, v['what'], f(v), 'Holm %.1e' % v['holm'], v['verdict'], '| holds' if v['holds'] else '| does not hold')


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'blocks': blocks()
    else:
        L = json.loads((HERE / 'lock.json').read_text())['sha256']; assert set(L) >= {'protocol.zh-CN.md', 'listeners.py', 'blocks.csv'} and all(sha(HERE / f) == h for f, h in L.items()), 'not the locked files'
        if what in ('run', 'results'): dict(run=run, results=results)[what]()
        else: raw = Path(sys.argv[2]); raw.mkdir(parents=True, exist_ok=True); dict(fetch=fetch, prepare=prepare, decode=decode)[what](raw)
