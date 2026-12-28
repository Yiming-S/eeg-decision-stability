"""Do weights that follow the noise measured in the current window beat equal weights? And how often do choices change if averaging is tuned like the joint decoder? See protocol.zh-CN.md.

python -I -B noise_weights.py noise     noise of every contact in every decoded window, from the original recordings, computed twice -> noise.npz
python -I -B noise_weights.py run       choices under equal and noise weights, from the stored scores of the paper -> noise_people.json; changed choices with tuned averaging -> tuned_people.json
python -I -B noise_weights.py results   -> noise_weights.json"""
import os, sys, csv, json, time, itertools
import numpy as np
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared as Z

LEARNED, FOUR, MOTOR = '2026-12-23-learned-weights-worst-swap/run.py', '2026-12-22-nemar-joint-tuning/run.py', '2026-12-22-bci2a-decision-stability/run.py'
RAW = {q: Path(os.environ.get(q, d)) for q, d in (('FOUR_RAW', '/mnt/data1/raw/NEMAR/nm001182/v1.0.5'), ('TRIAL_MAP', '/home/ys/fast/runs/EEGLayoutLab/2026-12-08-nemar-fourtalker-loso/trial_map.tsv'), ('TWO_RAW', '/home/ys/fast/runs/EEGLayoutLab/2026-12-08-earsaad-8ch-raw-loso/raw-trials'), ('MOTOR_RAW', '/mnt/data1/raw/NEMAR/nm000139/sourcedata'))}
VERSIONS = {'four-talker': ('original', 'refit'), 'motor imagery': ('all', 'clean'), 'two-talker': ('own', 'shared')}; SIZE = {'four-talker': (10, 8), 'motor imagery': (10, 8), 'two-talker': (9, 7)}
FEW = int(os.environ.get('FEW', 99)) if Z.FAKE else 99                  # tests only: the first people
LIMIT = .35                                                              # of the milder rule: no weight departs from equal by more than this share, as for the learned weights
RULES, MEASURES = ('noise', 'noise, within 35%'), ('accuracy', 'changed', 'changed_worst', 'error', 'error_worst')


# ---------------------------------------------------------------- noise in the recordings
def high(x, fs):
    """What is left above 20 Hz [samples, contacts]: notches at 50 and 100 Hz and a high-pass at 20 Hz as in the noise criterion of the nights, and a low-pass at 100 Hz, because motor imagery was recorded with this limit. Each filter forwards and backwards."""
    from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
    for s in (tf2sos(*iirnotch(50, 30, fs)), tf2sos(*iirnotch(100, 30, fs)), butter(4, 20, 'high', fs=fs, output='sos'), butter(4, 100, 'low', fs=fs, output='sos')): x = sosfiltfilt(s, x, axis=0)
    return x


def level(x, fs, starts, length):
    """Noise of every contact [windows, contacts]: variance above 20 Hz against the median of all contacts at the same moment. A contact without signal (more than half of the samples equal to the one before) has infinite noise."""
    y = high(np.asarray(x, float), fs); y = y - np.median(y, 1, keepdims=True); v = np.array([y[a:a + length].var(0) for a in starts]); dead = np.array([(np.diff(np.asarray(x[a:a + length], float), axis=0) == 0).mean(0) > .5 for a in starts]); return np.where(dead | (v == 0), np.inf, v)


def recorded(order):
    """Noise [windows, pairs, sides] of every person in the order of the stored scores of the paper (all windows, before any is left out)."""
    import scipy.io as sio
    N = {q: {} for q in VERSIONS}; go = lambda x: list(x)[::order]
    rows = [r for r in csv.DictReader(open(RAW['TRIAL_MAP']), delimiter='\t')]; cols = [10 + i for i in range(10)] + [9 - i for i in range(10)]                # position i: left contact 11 + i, right contact 10 - i of the array, as in the decoder
    for p in go(range(min(FEW, 16))):
        s = f'sub-{p + 1:03d}'; x = np.memmap(RAW['FOUR_RAW'] / s / 'eeg' / f'{s}_task-fourtalkeraad_acq-ear_eeg.eeg', dtype='<f4', mode='r').reshape(-1, 52); out = np.full((40, 10, 2), np.nan)
        for r in go(q for q in rows if q['subject'] == s): a = int(r['ear_start_sample']); out[int(r['trial_id']) - 1] = level(x[a:a + 30000][:, cols], 500, (0,), 30000)[0].reshape(2, 10).T
        assert not np.isnan(out).any(); N['four-talker'][p] = out
    Z.say('噪声：四人对话算完')
    for p in go(range(min(FEW, 15))):
        x = np.load(RAW['TWO_RAW'] / f'sub-{p + 1:02d}.npy', mmap_mode='r'); assert x.shape == (6, 600000, 19); N['two-talker'][p] = {t: level(x[t][:, :18], 1000, range(0, 600000, 60000), 60000).reshape(10, 2, 9).transpose(0, 2, 1) for t in go(range(6))}; N['two-talker'][p] = np.concatenate([N['two-talker'][p][t] for t in range(6)])
    Z.say('噪声：双人对话算完'); B = SimpleNamespace(CH='Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz'.split(), PAIRS=[('FC3', 'FC4'), ('FC1', 'FC2'), ('C5', 'C6'), ('C3', 'C4'), ('C1', 'C2'), ('CP3', 'CP4'), ('CP1', 'CP2'), ('P1', 'P2'), ('FCz', 'CPz'), ('Cz', 'Pz')]); cols = [B.CH.index(q[i]) for i in (0, 1) for q in B.PAIRS]
    for p in go(range(min(FEW, 9))):
        runs = [q for q in np.atleast_1d(sio.loadmat(RAW['MOTOR_RAW'] / f'A0{p + 1}E.mat', squeeze_me=True, struct_as_record=False)['data']) if np.size(q.trial)]; assert len(runs) == 6 and all(q.fs == 250 for q in runs); out = {}
        for i in go(range(6)): q = runs[i]; out[i] = level(np.asarray(q.X, float)[:, cols], 250, [int(t) - 1 + 625 for t in q.trial], 500).reshape(48, 2, 10).transpose(0, 2, 1)
        N['motor imagery'][p] = np.concatenate([out[i] for i in range(6)]); N[f'marked, {p}'] = np.concatenate([q.artifacts for q in runs]) != 0
    Z.say('噪声：运动想象算完'); return N


def noise():
    a, b = recorded(1), recorded(-1); out = {}
    for q in VERSIONS:
        for p in a[q]: assert np.array_equal(a[q][p], b[q][p]), 'the two calculations differ'; out[f'{q}|{p}'] = a[q][p]
    for p in a['motor imagery']: out[f'marked|{p}'] = a[f'marked, {p}']
    np.savez_compressed(Z.OUT / 'noise.npz', **out); Z.say('噪声：两遍一致')


# ---------------------------------------------------------------- weights and choices
def people(data, v):
    """For every person: stored scores [windows, subsets, candidates] of the paper, target, and the noise of every pair (mean of its two contacts) in the same windows."""
    N = np.load(Z.OUT / 'noise.npz'); i = VERSIONS[data].index(v); out = []
    if data == 'four-talker': z = np.load(Z.DATA / 'nemar_control.npz'); return [(z['F'][i][40 * p:40 * p + 40][k].astype(float), np.zeros(k.sum(), int), N[f'{data}|{p}'][k].mean(2)) for p in range(min(FEW, 16)) for k in [z['ok'][i][40 * p:40 * p + 40]]]
    if data == 'two-talker': q = [a for a, c in enumerate(c for m in range(4, 9) for c in itertools.combinations(range(9), m)) if len(c) == 4]; F = np.load(Z.DATA / 'two_scores.npz')[v][q][:, :, :, :, 0].astype(float).transpose(1, 2, 3, 0, 4); return [(F[p].reshape(60, 126, 2), np.zeros(60, int), N[f'{data}|{p}'].mean(2)) for p in range(min(FEW, 15))]
    z = np.load(Z.DATA / 'mi_scores.npz')
    for p in range(min(FEW, 9)): k = ~N[f'marked|{p}'] | (v == 'all'); F, y = z[f'{v}_{p + 1}_day2'][:, :210].astype(float), z[f'{v}_{p + 1}_day2_y'].astype(int); assert len(F) == k.sum(); out.append((F, y, N[f'{data}|{p}'][k].mean(2)))
    return out


def relative(noise, g, limit=None):
    """Weight of every subset in every layout, relative to equal weights [windows, layouts, subsets of the layout]: inverse of the mean noise of its contacts. Subsets with a contact without signal count nothing, unless this holds for all subsets of the layout. limit: departures from equal are shrunk until none exceeds it."""
    q = noise[:, [*map(list, g.S)]].mean(2); q = 1 / q[:, g.IN]; m = q.mean(2, keepdims=True); r = np.where(m > 0, q / np.where(m > 0, m, 1), 1.)
    if limit is None: return r
    far = abs(r - 1).max(2, keepdims=True); return 1 + (r - 1) * np.minimum(1, limit / np.maximum(far, 1e-300))


def choose(F, r, g):
    s = np.einsum('wls,wlsk->wlk', r / g.n, F[:, g.IN], optimize=True); t = np.sort(s, -1); assert (t[..., -1] - t[..., -2]).min() > 1e-13, 'tie'; return s.argmax(-1)


def run():
    os.environ.setdefault('MI', str(Z.DATA / 'mi_scores.npz')); T = Z.module(LEARNED); out = {}; tuned()
    for data, versions in VERSIONS.items():
        g = T.geometry(*SIZE[data])
        for v in versions:
            rows = []
            for p, (F, y, noise) in enumerate(people(data, v)):
                n = len(F); q = np.random.default_rng([T.SEED, p]); H = np.array([q.permutation(n) < n // 2 for _ in range(T.HALVES)]); one = np.ones((n, len(g.i))); row = {}      # the halves of the test of the learned weights
                for name, r in (('equal', np.ones((n, len(g.P), g.n))), *zip(RULES, (relative(noise, g), relative(noise, g, LIMIT)))):
                    twice = [T.measures(choose(F[a], r[a], g)[np.argsort(a)], y, g, one, one, H, H[:1]) for a in (np.arange(n), np.arange(n)[::-1])]; assert all(np.array_equal(twice[0][f], twice[1][f], equal_nan=True) for f in MEASURES), 'the two calculations differ'; row[name] = dict({f: float(twice[0][f]) for f in MEASURES}, departure=float(100 * ((r - 1) ** 2).mean() ** .5))
                row['windows'], row['windows with a contact without signal'] = n, int(np.isinf(noise).any(1).sum()); rows.append(row)
            out[f'{data}|{v}'] = rows; Z.say(f'按噪声加权：{data}，{v} 算完')
    Z.save('noise_people.json', out)


# ---------------------------------------------------------------- averaging with a tuned ridge
def stored(name, made_up): return np.load(Z.DATA / made_up if Z.FAKE else Z.earlier(name))


def tuned():
    """Changed choices (percent of the windows, mean over swaps of two pairs) per person: averaging, averaging with a tuned ridge, a tuned joint decoder for every layout, one joint decoder trained with pairs left out (part B of the analyses of 2026-12-24). Counted from stored scores."""
    out, swaps, inside = {}, {}, {}
    for q, (N, m) in SIZE.items():
        S, L = (list(itertools.combinations(range(N), k)) for k in (4, m)); inside[q] = [[S.index(s) for s in itertools.combinations(l, 4)] for l in L]; swaps[q] = [(a, b) for a, b in itertools.combinations(range(len(L)), 2) if len(set(L[a]) & set(L[b])) == m - 2]
    def changed(c, q): return float(100 * np.mean([(c[:, a] != c[:, b]).mean() for a, b in swaps[q]]))
    def mean(F, q): s = np.asarray(F, float)[:, inside[q]].mean(2); t = np.sort(s, -1); assert (t[..., -1] - t[..., -2]).min() > 1e-12, 'tie'; return s.argmax(-1)
    J, z = stored('2026-12-22-nemar-joint-tuning/scores.npz', 'joint_four.npz'), np.load(Z.DATA / 'nemar_control.npz'); q = 'four-talker'
    for i, v in enumerate(VERSIONS[q]):
        out[f'{q}|{v}'] = []
        for p in range(16): k = np.arange(40 * p, 40 * p + 40)[z['ok'][i][40 * p:40 * p + 40]]; out[f'{q}|{v}'].append({'averaging': changed(mean(J[f'{v}_full_F'][k], q), q), 'averaging, tuned': changed(mean(J[f'{v}_full_Ft'][k], q), q), 'joint, tuned': changed(J[f'{v}_full_Jt'][k].argmax(-1), q)})
    J, D, z, q = stored('2026-12-22-bci2a-joint-tuning/scores.npz', 'joint_motor.npz'), stored('2026-12-24-smoothing-dropout-sensitivity/dropout_motor.npz', 'dropout_motor.npz'), np.load(Z.DATA / 'mi_scores.npz'), 'motor imagery'
    for v in VERSIONS[q]: out[f'{q}|{v}'] = [{'averaging': changed(mean(z[f'{v}_{p}_day2'][:, :210], q), q), 'averaging, tuned': changed(mean(J[f'{v}_{p}_Ft'], q), q), 'joint, tuned': changed(J[f'{v}_{p}_Jt'].argmax(-1), q), 'one decoder': changed(D[f'{v}_{p}'].argmax(-1), q)} for p in range(1, 10)]
    J, D, q = stored('2026-12-22-earsaad-joint-tuning/scores.npz', 'joint_two.npz'), stored('2026-12-24-smoothing-dropout-sensitivity/dropout_two.npz', 'dropout_two.npz'), 'two-talker'
    for v in VERSIONS[q]: out[f'{q}|{v}'] = [{**{name: changed(J[f'{v}_14_{s}'][p] > 0, q) for name, s in (('averaging', 'T'), ('averaging, tuned', 'Tt'), ('joint, tuned', 'Jt'))}, 'one decoder': changed(D[f'{v}_scores'][p] > 0, q)} for p in range(15)]      # stored: attended minus other talker
    Z.save('tuned_people.json', out); Z.say('调参后的平均：算完')


# ---------------------------------------------------------------- means and intervals
def results():
    os.environ.setdefault('MI', str(Z.DATA / 'mi_scores.npz')); T = Z.module(LEARNED); P, Q, S = json.loads((Z.OUT / 'noise_people.json').read_text()), json.loads((Z.OUT / 'tuned_people.json').read_text()), dict(noise={}, tuned={})
    if not Z.FAKE:                                                       # equal weights must give the values on file
        far = 0.
        for f, sets in (('2026-12-23-learned-weights-worst-swap/people.csv', ('motor imagery', 'two-talker')), ('2026-12-23-learned-weights-worst-swap/four_talkers.csv', ('four-talker',))):
            for r in csv.DictReader(open(Z.earlier(f))):
                if r['rule'] == 'learned' and r['dataset'] in sets: far = max(far, *(abs(P[f'{r["dataset"]}|{r["version"]}'][int(r['person']) - 1]['equal'][m] - float(r[f'equal_{m}'])) for m in MEASURES))
        S['equal weights against the values on file'] = far; assert far < 1e-6, far
    for q, rows in P.items():
        S['noise'][q] = {'equal': {m: float(np.mean([r['equal'][m] for r in rows])) for m in MEASURES}, 'windows': sum(r['windows'] for r in rows), 'windows with a contact without signal': sum(r['windows with a contact without signal'] for r in rows), **{name: dict({m: Z.point([r[name][m] - r['equal'][m] for r in rows]) for m in MEASURES}, departure=float(np.mean([r[name]['departure'] for r in rows]))) for name in RULES}}
    for i, kind in enumerate(('first', 'second')):                       # the three datasets count alike
        for name in RULES: mean, h, df, p = T.combined([np.array([[r[name][m] - r['equal'][m] for m in MEASURES] for r in P[f'{q}|{v[i]}']]) for q, v in VERSIONS.items()]); S['noise'].setdefault(f'three datasets|{kind}', {})[name] = {m: dict(mean=float(a), lo=float(a - b), hi=float(a + b), p=float(c)) for m, a, b, c in zip(MEASURES, mean, h, p)}
    for q, rows in Q.items():
        S['tuned'][q] = {'means': {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, **{f'{a} minus {b}': Z.point([r[a] - r[b] for r in rows]) for a, b in (('averaging', 'joint, tuned'), ('averaging, tuned', 'joint, tuned'), ('averaging', 'one decoder'), ('averaging, tuned', 'one decoder')) if b in rows[0]}}
    Z.save('noise_weights.json', S); f = lambda r: '%+.2f [%.2f, %.2f]' % (r['mean'], r['lo'], r['hi'])
    for q, x in S['noise'].items():
        for name in RULES: print(f'{q:24s} {name:18s}', *(f'{m} {f(x[name][m])};' for m in MEASURES), 'departure %.0f%%' % x[name]['departure'] if 'departure' in x[name] else '')
        if 'windows' in x: print(' ' * 24, 'equal:', {m: round(x['equal'][m], 2) for m in MEASURES}, 'windows', x['windows'], 'with a contact without signal', x['windows with a contact without signal'])
    for q, x in S['tuned'].items(): print(q, {k: round(a, 2) for k, a in x['means'].items()}, *(f'{k}: {f(a)};' for k, a in x.items() if k != 'means'))
    print(S.get('equal weights against the values on file')); Z.say('按噪声加权：统计完成')


if __name__ == '__main__':
    what = sys.argv[1]
    if what in ('noise', 'run'): Z.locked()
    dict(noise=noise, run=run, results=results)[what]()
