"""Does averaging still change fewer choices than a joint decoder, both tuned, when one pair of contacts is replaced instead of two? Counted from stored scores. See protocol.zh-CN.md.

python -I -B one_pair.py run       -> people.json (on the GPU, everything twice)
python -I -B one_pair.py report    -> results.json and a table on the screen
Runs on ys, one process. EXPERIMENTS: folder of the earlier experiments; OUT: results; STATUS: file for progress lines; FAKE=1: EXPERIMENTS holds made-up scores."""
import os, sys, csv, json, time, hashlib, itertools
import numpy as np
from pathlib import Path
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
E, OUT, FAKE = Path(os.environ.get('EXPERIMENTS', HERE.parent)), Path(os.environ.get('OUT', HERE)), bool(os.environ.get('FAKE'))
FOUR, MOTOR, TWO, KEPT, TARGET, TUNED, DEAD = ('2026-12-22-nemar-joint-tuning/', '2026-12-22-bci2a-joint-tuning/', '2026-12-22-earsaad-joint-tuning/', '2026-12-22-bci2a-decision-stability/nemar_control.npz', '2026-12-22-bci2a-decision-stability/scores.npz', '2026-12-25-score-smoothing-noise-weights/tuned_people.json', '2026-12-25-score-smoothing-noise-weights/dead_contacts.json')
SETS = {'four-talker': (10, 8, ('original', 'refit')), 'motor imagery': (10, 8, ('all', 'clean')), 'two-talker': (9, 7, ('own', 'shared')), 'two-talker, eight pairs': (9, 8, ('own', 'shared'))}      # positions, pairs in use, first and second analysis
VALUES = ('changed, averaging', 'changed, joint', 'error, averaging', 'error, joint')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def earlier(name): f = E / name; assert FAKE or sha(f) == json.loads((HERE / 'lock.json').read_text())['earlier'][name], f'{name} differs from the known one'; return f


def say(text):
    print(text, flush=True)
    if os.environ.get('STATUS'):
        with open(os.environ['STATUS'], 'a') as h: h.write(time.strftime('%H:%M:%S ') + '只换一对触点：' + text + '\n')


def clear(x): s = np.sort(x, -1); assert (s[..., -1] - s[..., -2]).min() > 1e-12, 'a tie between candidates'; return x.argmax(-1)


def choices(data, version):
    """For every person: choices [windows, layouts] of averaging and of the joint decoder, both tuned, and the target of every window."""
    N, m, versions = SETS[data]; S, L = (list(itertools.combinations(range(N), k)) for k in (4, m)); inside = [[S.index(s) for s in itertools.combinations(l, 4)] for l in L]; mean = lambda F: F[:, inside].mean(2)
    if data == 'four-talker':
        z, ok = np.load(earlier(FOUR + 'scores.npz')), np.load(earlier(KEPT))['ok'][versions.index(version)]; F, J = z[f'{version}_full_Ft'], z[f'{version}_full_Jt']
        for p in range(16): k = 40 * p + np.flatnonzero(ok[40 * p:40 * p + 40]); yield clear(mean(F[k])), clear(J[k]), np.zeros(len(k), int)
    elif data == 'motor imagery':
        z, y = np.load(earlier(MOTOR + 'scores.npz')), np.load(earlier(TARGET))
        for p in range(1, 10): yield clear(mean(z[f'{version}_{p}_Ft'])), clear(z[f'{version}_{p}_Jt']), y[f'{version}_{p}_day2_y']
    else:                                                                # stored: attended minus other talker, already averaged
        z = np.load(earlier(TWO + 'scores.npz')); T, J = (z[f'{version}_{2 * m}_{k}'] for k in ('Tt', 'Jt')); two = lambda x: clear(np.stack([x, -x], -1))
        for p in range(15): yield two(T[p]), two(J[p]), np.zeros(len(T[p]), int)


def count(torch, a, j, y, M, N, order, size):
    """Sums over windows and swaps M -> N: changed choices of both methods, common correct starts, and errors of both after them."""
    out = torch.zeros(5, dtype=torch.int64, device='cuda')
    for q in range(0, len(order), size):
        k = order[q:q + size]; A, J, t = a[k], j[k], y[k][:, None]; start = (A[:, M] == t) & (J[:, M] == t); out += torch.stack([x.sum() for x in (A[:, M] != A[:, N], J[:, M] != J[:, N], start, start & (A[:, N] != t), start & (J[:, N] != t))])
    return out.tolist()


def known():
    """Stored values of every person: {(data, version, pairs replaced): [four VALUES]}."""
    T, out = json.loads(earlier(TUNED).read_text()), {}; rows = {f: list(csv.DictReader(open(earlier(f)))) for f in (FOUR + 'listeners.csv', MOTOR + 'people.csv', TWO + 'listeners.csv')}; e = ('error_Tt_vs_Jt', 'error_Jt_vs_Tt')
    for d, f in (('four-talker', FOUR + 'listeners.csv'), ('motor imagery', MOTOR + 'people.csv')):
        for v in SETS[d][2]: out[d, v, 2] = [[t['averaging, tuned'], t['joint, tuned'], *(float(r[k]) for k in e)] for t, r in zip(T[f'{d}|{v}'], [r for r in rows[f] if r['version'] == v], strict=True)]
    for d, n, pairs in (('two-talker', '14', 2), ('two-talker, eight pairs', '16', 1)):
        for v in SETS[d][2]: out[d, v, pairs] = [[float(r[k]) for k in ('change_Tt', 'change_Jt', *e)] for r in rows[TWO + 'listeners.csv'] if r['version'] == v and r['channels'] == n]
    for v in SETS['two-talker'][2]: assert all(abs(t['averaging, tuned'] - r[0]) < 1e-9 and abs(t['joint, tuned'] - r[1]) < 1e-9 for t, r in zip(T[f'two-talker|{v}'], out['two-talker', v, 2], strict=True))
    return out


def run():
    import torch
    old, out, seen = {} if FAKE else known(), {}, 0; cuda = lambda x: torch.as_tensor(np.ascontiguousarray(x), device='cuda')
    for data, (N, m, versions) in SETS.items():
        L = list(itertools.combinations(range(N), m)); apart = np.array([[len(set(a) - set(b)) for b in L] for a in L]); swaps = {n: np.nonzero(apart == n) for n in (1, 2) if (apart == n).any()}
        for v in versions:
            out[f'{data}, {v}'] = rows = []
            for p, (a, j, y) in enumerate(choices(data, v)):
                n = len(y); a, j, y = cuda(a), cuda(j), cuda(y); row = dict(person=p + 1, windows=n)
                for pairs, (M, K) in swaps.items():
                    turn = np.random.default_rng(p).permutation(len(M)); c = count(torch, a, j, y, cuda(M), cuda(K), cuda(np.arange(n)), 64); again = count(torch, a, j, y, cuda(M[turn]), cuda(K[turn]), cuda(np.arange(n)[::-1]), 50); assert c == again, 'the two counts differ'
                    row[str(pairs)] = dict(zip(VALUES, (100 * c[0] / n / len(M), 100 * c[1] / n / len(M), 100 * c[3] / c[2], 100 * c[4] / c[2])), starts=c[2])
                    if (data, v, pairs) in old: assert max(abs(x - row[str(pairs)][k]) for x, k in zip(old[data, v, pairs][p], VALUES)) < 1e-9, f'{data}, {v}, person {p + 1}: the stored values are not reproduced'; seen += 1
                rows.append(row); time.sleep(.02)
            say(f'{data}, {v}，{len(rows)} 人数完')
    (OUT / 'people.json').write_text(json.dumps(out, indent=1)); assert FAKE or seen == 2 * (16 + 9 + 15 + 15); say(f'全部数完，重现了 {seen} 组存下的值')


def band(x): x = np.asarray(x, float); h = student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), people=len(x), below=int((x < 0).sum()))


def report():
    X, out = json.loads((OUT / 'people.json').read_text()), {}; dead = np.array(json.loads(earlier(DEAD).read_text())['windows with a contact without signal']) > 0
    print('%-34s %6s %6s %10s %8s %26s %9s %26s' % ('', 'pairs', 'people', 'averaging', 'joint', 'averaging minus joint', 'fewer', 'post-swap error, difference'))
    for name, rows in X.items():
        for who, keep in (('', slice(None)), *((((', no dead contacts'), ~dead),) if name.startswith('two-talker') else ())):
            for pairs in ('1', '2'):
                if pairs not in rows[0]: continue
                v = np.array([[r[pairs][k] for k in VALUES] for r in rows])[keep]; c, e = band(v[:, 0] - v[:, 1]), band(v[:, 2] - v[:, 3]); out[f'{name}{who}|{pairs}'] = dict(means=dict(zip(VALUES, v.mean(0).tolist())), changed=c, error=e)
                print('%-34s %6s %6d %10.2f %8.2f %+10.2f [%+.2f, %+.2f] %5d of %d %+8.2f [%+.2f, %+.2f]' % (name + who, pairs, c['people'], *v.mean(0)[:2], c['mean'], c['lo'], c['hi'], c['below'], c['people'], e['mean'], e['lo'], e['hi']))
    (OUT / 'results.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    assert FAKE or all(sha(HERE / f) == h for f, h in json.loads((HERE / 'lock.json').read_text())['sha256'].items()), 'not the locked files'
    dict(run=run, report=report)[sys.argv[1]]()
