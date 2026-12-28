"""Fifth test: do the rules for failed contacts also hold in other nights? See protocol.zh-CN.md.
Recordings: OpenNeuro ds005185 v1.0.2 (EESM19), twelve dry contacts in both ears, 20 people, four nights each at home (79 of the 200 nights).

python -I -B home.py fetch DIR   ten seconds of every two minutes of the chosen nights (7.3 GB read; the ear contacts are kept in DIR for a while) -> recordings.json
python -I -B home.py score DIR   quality of every contact in every piece, on the GPU, computed twice -> pieces.npz
python -I -B home.py count       which contacts work, per ten minutes -> states.csv; how they fail -> nights.json
python -I -B home.py predict     layouts under every rule -> layouts.npz; what the model expects from equal-weight scores -> expected.npz, expected.json
python -I -B home.py run         stored decisions under these layouts, on the GPU, computed twice -> observed.npz, order.json
python -I -B home.py results     statistics and verdicts -> results.json

Two locks. No recording is read before protocol and programs are locked (lock-1.json, written by hand). No decision is computed before layouts and model values are (lock-2.json, written by "predict"; "run" refuses without it).
Runs on ys, one process. EXPERIMENTS: folder of the earlier experiments; DATA: stored scores; OUT: results; STATUS: file for progress lines.
CHECKED=1: go on although fewer than 80% of the contacts work in the laboratory nights, after unit and order of the channels were found to be right.
For tests only: FAKE=1 (made-up scores, never the stored ones; no first lock) together with SERVER (address of a local copy of made-up recordings); DRAWS, BOOT."""
import sys, os, re, csv, json, time, hashlib, itertools, importlib.util, http.client, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from scipy import signal, stats

HERE = Path(__file__).resolve().parent
E, OUT = Path(os.environ.get('EXPERIMENTS', HERE.parent)), Path(os.environ.get('OUT', HERE))
SPOTS = ('A', 'B', 'C', 'T', 'E', 'I')                                  # concha, tragus and ear canal; the same six on both sides
CONTACTS = [ear + s for ear in 'LR' for s in SPOTS]
SHORT, BLOCK, SOON = 24, 5, 12                                          # shortest night in blocks (4 h); pieces per block of ten minutes; "soon" is two hours
SEED = 2026122309
USABLE = .8                                                             # stop if a smaller share of the contacts works in the laboratory nights: published is 91%


def say(text):
    print(text, flush=True)
    if os.environ.get('STATUS'):
        with open(os.environ['STATUS'], 'a') as h: h.write(time.strftime('%H:%M:%S ') + '第五次检验：' + text + '\n')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


FAKE = bool(os.environ.get('FAKE'))
KNOWN = ('recordings.json', 'pieces.npz', 'states.csv', 'nights.json', 'layouts.npz', 'expected.npz', 'expected.json')      # files that must exist before a decision is computed


def first_lock():
    if FAKE: assert re.fullmatch(r'http://127\.0\.0\.1:\d+', os.environ.get('SERVER', '')), 'tests need a local server'; return
    assert not any(q in os.environ for q in ('SERVER', 'DRAWS', 'BOOT')), 'settings for tests'
    for f, h in json.loads((HERE / 'lock-1.json').read_text())['sha256'].items(): assert sha(HERE / f) == h, f'{f} differs from the locked one'


def second_lock(write=False):
    f, now = OUT / 'lock-2.json', {q: sha(OUT / q) for q in KNOWN if not FAKE or (OUT / q).exists()}
    if write and not f.exists(): f.write_text(json.dumps(dict(locked_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), checked='CHECKED' in os.environ, sha256=now), indent=1)); say('第二次锁定：触点状态、布局和模型预期已存好')
    else: assert f.exists() and json.loads(f.read_text())['sha256'] == now, 'no second lock, or files changed after it'


# ---------------------------------------------------------------- fetch
SET, SERVER = 'ds005185', os.environ.get('SERVER', 'https://s3.amazonaws.com/openneuro.org')
FS, LEN, EVERY, FIRST = 500, 5000, 120, 55                              # samples per second, samples per piece, seconds between pieces, start of the first piece
LARGEST, NIGHTS, AMOUNT = 7.3e9, 4, (79, 20, 19087)                      # largest download in bytes; nights per person; nights, people and pieces known from the list of files
local = threading.local()


def get(path, start=None, stop=None):
    """One request, repeated after a failure. Every thread keeps its connection."""
    kind, host, root = re.fullmatch(r'(https?)://([^/]+)(.*)', SERVER).groups()
    for attempt in range(7):
        try:
            if getattr(local, 'c', None) is None:
                local.c = (http.client.HTTPSConnection if kind == 'https' else http.client.HTTPConnection)(host, timeout=60)
            local.c.request('GET', root + path, headers={} if start is None else {'Range': f'bytes={start}-{stop}'})
            r = local.c.getresponse(); b = r.read()
            if r.status in (200, 206) and (start is None or len(b) == stop - start + 1): return b
        except (http.client.HTTPException, OSError): pass
        if getattr(local, 'c', None) is not None: local.c.close(); local.c = None
        time.sleep(2 ** attempt / 2)
    raise RuntimeError(f'no answer for {path}')


def listing():
    """Every recording of a night: person, night, part of the study, channels, whole samples, pieces."""
    keys, more = [], ''
    while True:
        x = get(f'/?list-type=2&prefix={SET}/sub-&max-keys=1000{more}').decode()
        keys += re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', x, re.S)
        t = re.search(r'<NextContinuationToken>([^<]+)<', x)
        if not t: break
        more = '&continuation-token=' + quote(t[1], safe='')
    names = {}
    for kind in ('PSG', 'earEEG'):
        rows = [l.split('\t') for l in get(f'/{SET}/acq-{kind}_channels.tsv').decode().splitlines() if l.strip()][1:]
        assert [r[0].strip() for r in rows[:12]] == ['E' + c for c in CONTACTS] and all(r[2].strip() == 'uV' for r in rows[:12]), rows
        names[kind] = len(rows)
    out = []
    for key, size in sorted(keys):
        m = re.fullmatch(SET + r'/sub-(\d+)/ses-(\d+)/eeg/sub-\1_ses-\2_task-sleep_acq-(PSG|earEEG)_eeg\.fdt', key)
        if not m: continue
        C = names[m[3]]; n = int(size) // (4 * C)                       # a file that ends within a sample is an incomplete upload: its whole samples are used
        out.append(dict(person=int(m[1]), night=int(m[2]), part='a' if m[3] == 'PSG' else 'b', key=key, channels=C, samples=n, whole=int(size) % (4 * C) == 0, starts=len(range(FIRST, int((n - LEN) / FS) + 1, EVERY))))
    return chosen(out)


def chosen(L):
    """Four nights of every person: the first four in which the person put in the ear pieces without help or, for people without such nights, the four set up in the laboratory. Recordings shorter than four hours are left out."""
    own = {q['person'] for q in L if q['part'] == 'b'}; L = [q for q in L if q['part'] == ('b' if q['person'] in own else 'a') and q['samples'] >= SHORT * BLOCK * EVERY * FS]
    return [q for q in L if sum(r['person'] == q['person'] and r['night'] < q['night'] for r in L) < NIGHTS]


def ordered(z, C):
    """Do the samples of C channels alternate in this stream? Then values C apart are closer to each other than values C - 1 or C + 1 apart."""
    d = [np.nanmedian(np.abs(z[l:] - z[:-l])) if np.isfinite(z[l:] - z[:-l]).any() else 0. for l in (C - 1, C, C + 1)]
    return None if max(d) == 0 else d[1] < min(d[0], d[2])


def fetch(raw):
    L = listing(); total = sum(q['starts'] * LEN * 4 * q['channels'] for q in L)
    say('%d 夜，%d 人，要下载 %.2f GB' % (len(L), len({q['person'] for q in L}), total / 1e9)); assert total <= LARGEST and (FAKE or (len(L), len({q['person'] for q in L}), sum(q['starts'] for q in L)) == AMOUNT), 'not the recordings of the protocol'
    H = raw / 'hashes.json'; done = json.loads(H.read_text()) if H.exists() else {}
    with ThreadPoolExecutor(8) as pool:
        for number, q in enumerate(L, 1):
            name = f'{q["person"]:03d}-{q["night"]:03d}'; f, C = raw / f'{name}.npy', q['channels']
            if not (f.exists() and name in done and done[name]['sha256'] == sha(f)):
                X = np.empty((q['starts'], LEN, 12), '<f4'); fits = [None] * q['starts']
                def piece(i):
                    a = (FIRST + EVERY * i) * FS * 4 * C; z = np.frombuffer(get('/' + q['key'], a, a + LEN * 4 * C - 1), '<f4')
                    X[i] = z.reshape(LEN, C)[:, :12]; fits[i] = ordered(z[:1000 * C].astype(float), C)
                list(pool.map(piece, range(q['starts']))); fits = [x for x in fits if x is not None]
                with open(f, 'wb') as h: np.save(h, X); h.flush(); os.fsync(h.fileno())
                assert np.array_equal(np.load(f), X, equal_nan=True); done[name] = dict(sha256=sha(f), fits=float(np.mean(fits)) if fits else 0.)
                with open(H, 'w') as h: json.dump(done, h); h.flush(); os.fsync(h.fileno())
            q['fits'], q['pieces_sha256'] = done[name]['fits'], done[name]['sha256']      # share of the pieces in which the channels alternate as stated; checksum of the pieces kept
            if number % 10 == 0 or number == len(L): say('已下载 %d / %d 夜' % (number, len(L)))
    (OUT / 'recordings.json').write_text(json.dumps(L, indent=1)); say('下载完成；通道次序不符的夜晚：%s' % [(q['person'], q['night']) for q in L if q['fits'] < .9])


# ---------------------------------------------------------------- score
LIMITS, TOO_LONG, WIDE = (20., 10.), .2, 100.                           # noise limits in microvolts (first: published rule), share of the time, standard deviation limit in microvolts
RATE, HALF_SECOND = 250, 125


def filters():
    """Two matrices for a whole piece: from 500 to 250 samples per second; and the same followed by notches at 50 and 100 Hz and a high-pass at 20 Hz, forwards and backwards."""
    down = signal.resample_poly(np.eye(LEN), 1, 2, axis=0, padtype='line'); y = np.eye(len(down))
    for s in [signal.tf2sos(*signal.iirnotch(f, 30, RATE)) for f in (50, 100)] + [signal.butter(4, 20, 'high', fs=RATE, output='sos')]: y = signal.sosfiltfilt(s, y, axis=0)
    return down, y @ down


def quality(x, D, F):
    """x [pieces, samples, contacts] in microvolts. For every contact: share of the time in which the noise above 20 Hz exceeds each limit in nearly all derivations
    (5th percentile over the references; the contact itself and missing samples count as above the limit); smallest standard deviation over the derivations; no signal."""
    import torch
    lost = ~torch.isfinite(x); x = torch.where(lost, 0., x); dead = ((x[:, 1:] == x[:, :-1]) | lost[:, 1:]).double().mean(1) > .5
    x = x - x.mean(1, keepdim=True); y, x = F @ x, D @ x; gone = lost[:, ::2] | lost[:, 1::2]; C, w = x.shape[2], HALF_SECOND
    i, j = (torch.as_tensor(a, device=x.device) for a in np.triu_indices(C, 1))
    e = (y[:, :, i] - y[:, :, j]).abs().cumsum(1); e = torch.cat((e[:, w - 1:w], e[:, w:] - e[:, :-w]), 1) / w; g = (gone[:, :, i] | gone[:, :, j])[:, w - 1:]; out = []
    for l in LIMITS:
        A = torch.ones((len(x), C, C), dtype=torch.float64, device=x.device); s = ((e > l) | g).double().mean(1); A[:, i, j] = s; A[:, j, i] = s; out.append(torch.quantile(A, .05, dim=2))
    v = x.transpose(1, 2) @ x / x.shape[1]; q = torch.diagonal(v, dim1=1, dim2=2); s = (q[:, :, None] + q[:, None] - 2 * v).clamp(min=0).sqrt()
    s = torch.where(torch.eye(C, dtype=torch.bool, device=x.device) | dead[:, :, None] | dead[:, None], np.inf, s)      # the contact itself and contacts without signal are no reference
    return *out, s.amin(2), dead


def score(raw):
    import torch
    L, done, keep = json.loads((OUT / 'recordings.json').read_text()), json.loads((raw / 'hashes.json').read_text()), {}; D, F = (torch.as_tensor(a.copy(), device='cuda') for a in filters())
    for number, q in enumerate(L, 1):
        name = f'{q["person"]:03d}-{q["night"]:03d}'; assert sha(raw / f'{name}.npy') == done[name]['sha256'], name; X = np.load(raw / f'{name}.npy').astype(float); n = len(X); twice = []
        for size, order in ((24, np.arange(n)), (20, np.arange(n)[::-1])):          # the memory of ys may fail without a message: compute twice, in another order and in other batches
            r = [None] * n
            for a in range(0, n, size):
                b = order[a:a + size]; z = [t.cpu().numpy() for t in quality(torch.as_tensor(X[b], device='cuda'), D, F)]; time.sleep(.02)
                for c, i in enumerate(b): r[i] = [t[c] for t in z]
            twice.append([np.array([v[a] for v in r]) for a in range(4)])
        assert all(np.allclose(a, b, rtol=1e-9, atol=1e-9) for a, b in zip(*twice)), f'{name}: the two calculations differ'
        for key, v in zip(('noise20', 'noise10', 'spread', 'dead'), twice[0]): keep[f'{name}_{key}'] = v.astype(bool if key == 'dead' else np.float32)
        if number % 10 == 0 or number == len(L): say('已判断 %d / %d 夜的触点' % (number, len(L)))
    np.savez_compressed(OUT / 'pieces.npz', **keep)


# ---------------------------------------------------------------- count
def working(Z, name, version):
    """Which contacts work [blocks, 12]. A piece is bad under the published noise rule or without signal; strict version: half the noise limit, or a standard deviation above 100 microvolts
    in every derivation. A contact works in a block of ten minutes if at most half of its pieces are bad. Pieces in which no contact has a signal are a fault of the device and left out,
    and so are blocks with fewer than three pieces. Blocks at either end in which at least 90% of the contacts are bad are cut (ear pieces not worn)."""
    dead = Z[f'{name}_dead']; bad = dead | ((Z[f'{name}_noise20'] > TOO_LONG) if version == 'published' else (Z[f'{name}_noise10'] > TOO_LONG) | (Z[f'{name}_spread'] > WIDE))
    n = len(bad) // BLOCK; V = ~dead.all(1)[:n * BLOCK].reshape(n, BLOCK); v = V.sum(1); b = (bad[:n * BLOCK].reshape(n, BLOCK, 12) & V[..., None]).sum(1) * 2 > v[:, None]
    at = np.flatnonzero(v >= 3); b = b[at]; worn = np.flatnonzero(b.mean(1) < .9)
    return (~b[worn[0]:worn[-1] + 1], at[worn[0]:worn[-1] + 1]) if len(worn) else (np.zeros((0, 12), bool), at[:0])


def read_states(version):
    """Nights that are long enough: list of (person, night, part) and their working contacts [blocks, 12]."""
    R = {}
    for r in csv.DictReader(open(OUT / 'states.csv')):
        if r['version'] == version: R.setdefault((int(r['person']), int(r['night']), r['part']), []).append([r[c] == '1' for c in CONTACTS])
    return {q: np.array(v) for q, v in R.items() if len(v) >= SHORT}


def one(U):
    """What the statistics need from one night, as one row of numbers."""
    T = len(U); l, r = U[:, :6], U[:, 6:]; P = (l & r).sum(1); wait, seen, ex = [], [], np.zeros((2, 2)); kind = np.zeros(3)
    for x in U.T:
        for a in np.flatnonzero(x[:-1] & ~x[1:]) + 1: back = np.flatnonzero(x[a:]); wait.append(back[0] if len(back) else T - a - 1); seen.append(len(back) > 0)
        before = np.maximum.accumulate(~x)[:-1][x[:-1]]; fails = ~x[1:][x[:-1]]; ex += [[(before == h).sum(), fails[before == h].sum()] for h in (False, True)]
        if not x.any(): kind[0] += T
        else: last = np.flatnonzero(x)[-1] + 1; kind[1] += T - last; kind[2] += (~x[:last]).sum()
    wait, seen, t = np.array(wait, int), np.array(seen, bool), np.arange(1, SOON + 1)[:, None]; at = ex[:, 0].sum() or 1.; new = [(a & ~b).sum() for a, b in zip((l & r)[:-1], (l & r)[1:])]
    return dict(contacts=U.mean(0), both=(l[:, :, None] & r[:, None]).mean(0), pairs=np.bincount(P, minlength=7) / T, first=P[0], failures=len(wait), hours=T / 6, kind=kind / T / 12, new=np.bincount([n for n in new if n], minlength=7),
                risk=(wait >= t).sum(1), back=((wait == t) & seen).sum(1), num=ex[1, 1] * ex[0, 0] / at, den=ex[0, 1] * ex[1, 0] / at)


def summary(m):
    """Statistics from the means m over nights and people (first axis: resamples)."""
    u, J = m['contacts'], m['both']; l, r = u[:, :6], u[:, 6:]; j = np.diagonal(J, axis1=1, axis2=2); C = J - l[:, :, None] * r[:, None]; off = ~np.eye(6, dtype=bool)
    with np.errstate(all='ignore'):
        return dict(usable=u.mean(1), contacts=u, both=j, together=(j - l * r).sum(1) / (np.minimum(l, r) - l * r).sum(1), site=np.diagonal(C, axis1=1, axis2=2).mean(1) - C[:, off].mean(1), pairs=m['pairs'], four=m['pairs'][:, 4:].sum(1), first=m['first'],
                    failures=m['failures'], hours=m['hours'], soon=1 - np.where(m['risk'] > 0, 1 - m['back'] / m['risk'], 1.).prod(1), again=m['num'] / m['den'], kind=m['kind'], new=m['new'])


def habit(N):
    """Are the same contacts bad from night to night? Rank correlation over the twelve contacts between the usable share tonight and the mean of the person's earlier nights, or the mean of all other people. Mean per person."""
    share = {q: x.mean(0) for q, x in N.items()}; rho = lambda a, b: stats.spearmanr(a, b)[0] if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan; out = {}; r12 = lambda x: np.round(x, 12)      # equal shares must stay equal after averaging
    for p in sorted({q[0] for q in N}):
        mine = [q for q in sorted(N) if q[0] == p]; others = np.mean([np.mean([share[q] for q in N if q[0] == o], 0) for o in {q[0] for q in N} - {p}], 0)
        r = np.array([(rho(r12(share[q]), r12(np.mean([share[x] for x in mine[:i]], 0))), rho(r12(share[q]), r12(others))) for i, q in enumerate(mine) if i]).reshape(-1, 2); r = r[~np.isnan(r).any(1)]
        if len(r): out[p] = r.mean(0)
    return np.array(list(out.values())).reshape(-1, 2)


def interval(value, B): return dict(value=np.asarray(value, float).tolist(), low=np.nanpercentile(B, 2.5, axis=0).tolist(), high=np.nanpercentile(B, 97.5, axis=0).tolist())


def count():
    L, Z, rows, res = json.loads((OUT / 'recordings.json').read_text()), np.load(OUT / 'pieces.npz'), [], {}
    for version in ('published', 'strict'):
        for q in L:
            if q['fits'] < .9: continue                                 # channels do not alternate as stated: the night is not used
            U, at = working(Z, f'{q["person"]:03d}-{q["night"]:03d}', version)
            rows += [dict(version=version, person=q['person'], night=q['night'], part=q['part'], block=int(a), **{c: int(v) for c, v in zip(CONTACTS, x)}) for a, x in zip(at, U)]
    with open(OUT / 'states.csv', 'w', newline='') as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for version in ('published', 'strict'):
        N = read_states(version); boot = int(os.environ.get('BOOT', 10000))
        for part in ('all', 'a', 'b'):                                  # every person counts alike: means over a person's nights, then over people; intervals from resampled people
            Q = {q: one(x) for q, x in N.items() if part in ('all', q[2])}; P = sorted({q[0] for q in Q})
            if len(P) < 3: continue
            M = {k: np.array([np.mean([v[k] for q, v in Q.items() if q[0] == p], 0) for p in P], float) for k in next(iter(Q.values()))}; g = np.random.default_rng(SEED); w = g.multinomial(len(P), np.full(len(P), 1 / len(P)), boot) / len(P)
            S, B = summary({k: v.mean(0, keepdims=True) for k, v in M.items()}), summary({k: np.tensordot(w, v, 1) for k, v in M.items()})
            res[f'{version}|{part}'] = dict(nights=len(Q), people=len(P), resamples=boot, **{k: interval(v[0], B[k]) for k, v in S.items()})
        h = habit(N); g = np.random.default_rng(SEED)
        if len(h) > 2: res[f'{version}|all']['habit'] = dict(people=len(h), **interval(h.mean(0), h[g.integers(0, len(h), (boot, len(h)))].mean(1)))
        res[f'{version}|used'] = {f'{q["person"]:03d}-{q["night"]:03d}': (q['person'], q['night'], q['part']) in N for q in L}
    x = np.concatenate([Z[f'{n}_spread'][~Z[f'{n}_dead']] for n in (f'{q["person"]:03d}-{q["night"]:03d}' for q in L)]); res['size'] = dict(zip(('low', 'median', 'high'), np.percentile(x[np.isfinite(x)], (5, 50, 95)).tolist()))
    (OUT / 'nights.json').write_text(json.dumps(res, indent=1)); say('触点统计完成')
    for k, r in res.items():
        if k == 'size': print('\nstandard deviation against the closest contact, microvolts, 5%%, 50%%, 95%% of the pieces: %.1f, %.1f, %.1f' % tuple(r.values())); continue
        if 'usable' not in r: print(k, 'not used:', [n for n, v in r.items() if not v]); continue
        t = lambda q, s=100: '%.1f [%.1f, %.1f]' % tuple(s * r[q][x] for x in ('value', 'low', 'high')); print(f'\n== {k}: {r["nights"]} nights, {r["people"]} people; hours', t('hours', 1))
        print('  usable contacts', t('usable'), '% | by contact', dict(zip(CONTACTS, np.round(100 * np.array(r['contacts']['value'])).astype(int).tolist())), '| both of a pair', np.round(100 * np.array(r['both']['value'])).astype(int).tolist())
        print('  working pairs 0..6, % of the time', np.round(100 * np.array(r['pairs']['value']), 1).tolist(), '| at least four', t('four'), '% | at the start', t('first', 1)); print('  failures per night', t('failures', 1), '| working again within two hours', t('soon'), '% | risk after an earlier failure, times', t('again', 1))
        print('  0 = ears independent, 1 = together', t('together', 1), '| extra covariance of the same site', t('site'), '| bad all night, lost for good, bad for a while, % of the time', np.round(100 * np.array(r['kind']['value']), 1).tolist(), '| pairs failing at the same time 1..6, per night', np.round(r['new']['value'][1:], 2).tolist())
        if 'habit' in r: print('  rank correlation with the own earlier nights and with other people', r['habit'])


# ---------------------------------------------------------------- layouts during the nights
LOCKED = {'2026-12-23-real-nights/replay.py': '1bd3944951d9e6346f8c4d6832a8dd0db9067606ef0b174e6e6a04a08fe80846'}


def earlier():
    """Scores, weights, model and intervals are those of the third and fourth tests."""
    f, h = next(iter(LOCKED.items())); assert sha(E / f) == h, f'{f} differs from the locked one'
    s = importlib.util.spec_from_file_location('replay', E / f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


k, DRAWS, HALF = 4, int(os.environ.get('DRAWS', 200)), .5               # pairs per stored subset; random assignments per night; weight of new arrivals
#        fewest pairs in use, blocks after which a recovered pair joins anyway (0: never); five: five pairs in use, spares join when one of them fails
RULES = {'all': (99, 0), 'wait': (4, 0), 'wait, five': (5, 0), **{f'wait {10 * h} min': (4, h) for h in (2, 3, 6, 12, 24)}, 'five': None}
HALVED = ('all', 'five', 'wait', 'wait, five')                          # rules that are also run with half weight for new arrivals
#           version of the states, units, second versions of the scores too
SETTINGS = {'pairs': ('published', 'pairs', True), 'strict': ('strict', 'pairs', False), 'single': ('published', 'single', False)}


def assigned(N, units, n, g):
    """Working stored pairs [nights x draws, blocks, n]. Pairs: the six recorded pairs, which work if both contacts do, stand for six of the n stored pairs, drawn at random; the others never work.
    Single: n of the twelve contacts, drawn at random, stand for one stored pair each. Also the drawn unit of every stored pair (-1: none)."""
    T = max(len(x) for x in N.values()); X, who = [], []
    for x in N.values():
        u = x[:, :6] & x[:, 6:] if units == 'pairs' else x; u = np.concatenate((u, np.zeros((T - len(u), u.shape[1]), bool))); u = np.concatenate((u, np.zeros((T, 1), bool)), 1)       # last column: never works
        ids = np.r_[np.arange(6), np.full(n - 6, -1)] if units == 'pairs' else np.arange(12); o = np.array([g.permutation(ids)[:n] for _ in range(DRAWS)]); who.append(o); X.append(u[:, o].transpose(1, 0, 2))
    return np.concatenate(X), np.array(who, np.int8)


def course(G, rule, g):
    """Pairs in use and new arrivals [nights, blocks, pairs] from the working pairs G. All rules start once four pairs work. Waiting rules: all that work start; a pair leaves when it fails; then, or while fewer than
    `fewest` are in use, every working pair joins; with a waiting time a pair also joins once it has worked that long. Five: a random choice of five starts, and a random spare joins when fewer are in use."""
    m, T, n = G.shape; A, N = np.zeros((2, m, T, n), bool); use = new = np.zeros((m, n), bool); begun = np.zeros(m, bool); age = np.zeros((m, n), int)
    for t in range(T):
        row = G[:, t]; start = ~begun & (row.sum(1) >= k); begun = begun | start; stay = use & row; age = np.where(row, age + 1, 0)
        if RULES[rule] is None: idle = row & ~stay; rank = np.where(idle, g.random((m, n)), 2.).argsort(1).argsort(1); now = stay | idle & (rank < (5 - stay.sum(1))[:, None])
        else: fewest, hold = RULES[rule]; join = (stay != use).any(1) | (stay.sum(1) < fewest); now = np.where(join[:, None], row, stay | row & (age >= hold) if hold else stay)
        now = now & begun[:, None]; changed = (now != use).any(1); new = np.where(changed[:, None], now & ~use, new) & ~start[:, None]; use = now; A[:, t], N[:, t] = use, new
    return A, N


def tally(night, *codes):
    """Distinct rows [night, codes] and their mean number per night."""
    x = night.astype(np.int64)
    for c in codes: x = x << 20 | c
    u, m = np.unique(x, return_counts=True); rows = [u >> 20 * i & (1 << 20) - 1 for i in range(len(codes))][::-1]; return np.stack((u >> 20 * len(codes), *rows), 1), m / DRAWS


def plans(setting, n, keep):
    """For every rule and weighting the changes [night, code before, code after] and blocks [night, code] with their mean number per night, and all changes with their draw. code = pairs in use as bits + 1024 x new arrivals."""
    version, units, _ = SETTINGS[setting]; N = read_states(version); g = np.random.default_rng([SEED, list(SETTINGS).index(setting), n]); G, who = assigned(N, units, n, g); two = 1 << np.arange(n); m = np.repeat(np.arange(len(N)), DRAWS); P, D = {}, {}
    keep[f'{setting}|{n}|assigned'] = who
    for rule in RULES:
        A, H = course(G, rule, g); a, h = (A @ two).astype(np.int64), (H @ two).astype(np.int64); can = A.sum(2) >= k; hit = can[:, 1:] & can[:, :-1] & (a[:, 1:] != a[:, :-1]); i, t = np.nonzero(hit); j, s = np.nonzero(can)
        if rule == 'five': keep[f'{setting}|{n}|five'] = a.astype(np.int16)
        for w in ('equal', 'half') if rule in HALVED else ('equal',):
            c = a + 1024 * h if w == 'half' else a; P[rule, w] = tally(m[i], c[i, t], c[i, t + 1]), tally(m[j], c[j, s])
            if w == 'equal': D[rule] = np.stack((i, c[i, t], c[i, t + 1]), 1)
    return list(N), P, D


def nightly(I, plan, changed, before, dropped, right, pairs):
    """Per night, from shares of the windows for every change (choice changed; right before; right before and wrong after) and every block (right)."""
    (e, a), (b, m) = plan; s = lambda i, w: np.bincount(i, w, I); T = s(b[:, 0], m); T = np.where(T > 0, T, np.nan); c, d, o = s(e[:, 0], a), s(e[:, 0], a * dropped), s(e[:, 0], a * before); ch = s(e[:, 0], a * changed)
    return dict(changes=c, changed=ch, per=100 * ch / np.where(c > 0, c, np.nan), dropped=d, lost=100 * d / np.where(o > 0, o, np.nan), right=100 * s(b[:, 0], m * right) / T, used=s(b[:, 0], m * pairs) / T)


# ---------------------------------------------------------------- model and decisions
def expected(R, F, y, n, P):
    """The same measures from the model of the paper: variances and mean lead of the target from the equal-weight scores of this person."""
    T, at = shapes(R, P); ch, right, lost, before = np.array(R.model(R.table(T, HALF, n), *R.variances(F, y, R.GEO[n][1]), F.shape[2])) / 100
    return {q: (ch[i], before[i], lost[i], right[j]) for q, (i, j) in at.items()}


def shapes(R, P, memo=[None, None]):
    """Positions are alike in the model: the distinct kinds of changes and blocks, and where every change and block belongs."""
    if memo[0] is not P:
        L = [np.concatenate((R.cases(e[:, 1], e[:, 2]), R.cases(b[:, 1], b[:, 1]))) for (e, _), (b, _) in P.values()]; T, at = np.unique(np.concatenate(L), axis=0, return_inverse=True); at = np.split(at.reshape(-1), np.cumsum([len(x) for x in L])[:-1])
        memo[:] = P, (T, {q: (x[:len(P[q][0][0])], x[len(P[q][0][0]):]) for q, x in zip(P, at)})
    return memo[1]


def pick(F, W):
    """Choices [weightings, windows], on the GPU, twice in different order, because the memory of ys may fail without a message."""
    import torch
    X = torch.as_tensor(np.ascontiguousarray(F.transpose(1, 0, 2).reshape(F.shape[1], -1)), device='cuda'); out = []
    for size, order in ((1500, np.arange(len(W))), (2000, np.arange(len(W))[::-1])):
        c = np.empty((len(W), len(F)), np.int8)
        for a in range(0, len(W), size):
            i = order[a:a + size]; s = (torch.as_tensor(W[i], device='cuda') @ X).reshape(len(i), *F.shape[::2]); top = s.topk(2, -1); assert float((top.values[..., 0] - top.values[..., 1]).min()) > 1e-12, 'tie'; c[i] = top.indices[..., 0].cpu().numpy()
        out.append(c); time.sleep(.01)
    assert (out[0] == out[1]).all(), 'the two calculations differ'; return out[0]


def weightings(R, P, n, memo=[None, None]):
    if memo[0] is not P: U = np.unique(np.concatenate([x for (e, _), (b, _) in P.values() for x in (e[:, 1], e[:, 2], b[:, 1])])); memo[:] = P, (U, R.weights(U, HALF, n))
    return memo[1]


def seen(R, F, y, n, P, D, m):
    """The same measures from the stored decisions of one person, and the check of Theorem A."""
    import torch
    U, W = weightings(R, P, n); c = torch.as_tensor(pick(F, W), device='cuda'); t = torch.as_tensor(y.astype(np.int8), device='cuda'); at = lambda x: torch.as_tensor(np.searchsorted(U, x), device='cuda'); hit = (c == t).double().mean(1).cpu().numpy(); out = {}
    for q, ((e, _), (b, _)) in P.items():
        i, j, z = at(e[:, 1]), at(e[:, 2]), []
        for size in (60000, 45000): z.append(np.concatenate([torch.stack(((x != w).double().mean(1), ((x == t) & (w != t)).double().mean(1))).cpu().numpy() for a in range(0, len(i), size) for x, w in [(c[i[a:a + size]], c[j[a:a + size]])]] or [np.zeros((2, 0))], 1))
        assert (z[0] == z[1]).all(), 'the two calculations differ'; l = np.searchsorted(U, e[:, 1]); out[q] = z[0][0], hit[l], z[0][1], hit[np.searchsorted(U, b[:, 1])]
    return out, order(c, at, D, m)


def order(c, at, D, m):
    """Theorem A in every night, draw and window: waiting changes no more choices than any other rule of its class, and more pairs at least never fewer. Number of comparisons, and of those in which waiting changed fewer than all at once."""
    import torch
    N = {}                                                              # m: nights x draws, also those without a change
    for rule, e in D.items():
        if rule == 'five': continue
        x = torch.zeros((m, c.shape[1]), dtype=torch.int16, device='cuda'); i, j, d = at(e[:, 1]), at(e[:, 2]), torch.as_tensor(e[:, 0], device='cuda')
        for a in range(0, len(i), 60000): x.index_add_(0, d[a:a + 60000], (c[i[a:a + 60000]] != c[j[a:a + 60000]]).short())
        N[rule] = x
    for a, b in [('wait', 'wait, five'), ('wait, five', 'all')] + [('wait', r) for r in N if r.endswith('min')]: assert bool((N[a] <= N[b]).all()), f'Theorem A is violated: {a}, {b}'
    time.sleep(.01); return [N['all'].numel(), int((N['wait'] < N['all']).sum())]


def replay(what):
    R = earlier(); R.inputs(); keep, Q, checks = {}, {}, {}
    if what == 'run': second_lock(); Y = dict(np.load(OUT / 'layouts.npz'))
    elif not FAKE: r = json.loads((OUT / 'nights.json').read_text())['published|a']['usable']['value']; assert r >= USABLE or 'CHECKED' in os.environ, f'only {r:.0%} of the contacts usable in the laboratory nights (published: 91%): look for a wrong unit or order first'
    for setting, (_, _, second) in SETTINGS.items():
        for n in (10, 9):
            N, P, D = plans(setting, n, keep); pairs = {q: R.bits(b[:, 1] & 1023) for q, (_, (b, _)) in P.items()}
            if what == 'run': assert all(np.array_equal(Y[f'{setting}|{n}|{q}'], keep[f'{setting}|{n}|{q}']) for q in ('assigned', 'five')), 'the layouts are not the stored ones'
            for data in [d for d in R.PAIRS if R.PAIRS[d] == n]:
                for v in R.VERSIONS[data][:2 if second else 1]:
                    M = {}
                    for p, (F, y) in enumerate(R.people(data, v), 1):
                        if what == 'predict': x = expected(R, F, y, n, P)
                        else: x, checks[f'{setting}|{data}|{v}|{p}'] = seen(R, F, y, n, P, D, len(N) * DRAWS)
                        for q, s in x.items():
                            for f, u in nightly(len(N), P[q], *s, pairs[q]).items(): M.setdefault((*q, f), []).append(u)
                    for (rule, w, f), u in M.items(): u = np.array(u); Q[f'{setting}|{data}|{v}|{rule}|{w}|{f}'] = u[0] if f in ('changes', 'used') else u       # [people, nights]; changes and pairs in use are the same for all people
                    say(('模型预期' if what == 'predict' else '判断') + f'：{setting}，{data}，{v} 完成')
        Q[f'{setting}|nights'] = np.array([(p, u, 'ab'.index(q)) for p, u, q in N])
    if what == 'predict': np.savez_compressed(OUT / 'layouts.npz', **keep); np.savez_compressed(OUT / 'expected.npz', **Q); S = statistics(R, Q); (OUT / 'expected.json').write_text(json.dumps(S, indent=1)); report(S); say('模型预期完成'); second_lock(write=True)
    else: np.savez_compressed(OUT / 'observed.npz', **Q); (OUT / 'order.json').write_text(json.dumps(checks, indent=1)); say('判断完成；定理 A 逐一核对 %d 处，没有违反' % sum(x[0] for x in checks.values()))


# ---------------------------------------------------------------- statistics
BOUND, LOSS, FLOOR, FIT = .5 ** .5, -1., -.5, (.75, 1.25)               # Proposition 2(b); acceptable differences in accuracy: against all at once, and against five pairs or equal weights; limits for recorded / expected
PRIMARY = {'A': (('wait', 'equal'), ('all', 'equal'), 'changed', BOUND, LOSS), 'B': (('wait', 'equal'), ('five', 'equal'), 'changed', 1., FLOOR), 'C': (('five', 'half'), ('five', 'equal'), 'per', 1., FLOOR)}
ENOUGH = 10                                                             # fewer people with a decision: no verdict
CONTRASTS = [((r, 'equal'), ('all', 'equal')) for r in RULES if r != 'all'] + [(('wait', 'equal'), ('five', 'equal')), (('wait, five', 'equal'), ('five', 'equal'))] + [((r, 'half'), (r, 'equal')) for r in HALVED]


def sleepers(x, who):
    """Means over the nights of every person who slept, so that these people count alike [people, sleepers]. Nights without a value are left out."""
    with np.errstate(all='ignore'): return np.stack([np.nanmean(x[:, who == p], 1) if (~np.isnan(x[:, who == p])).any() else np.full(len(x), np.nan) for p in np.unique(who)], 1)


def fieller(R, a, b):
    """Interval of the ratio of two means: the ratios q for which a - q b does not differ from zero."""
    f = lambda q, side: R.estimate([x - q * y for x, y in zip(a, b)])[side]; mid = np.mean([x.mean(0).mean() for x in a]) / np.mean([x.mean(0).mean() for x in b]); out = []
    for side, lo, hi in (('lo', mid - 3, mid), ('hi', mid, mid + 3)):   # a - q b falls with q: its lower end is zero at the lower limit of the ratio, its upper end at the upper limit
        for _ in range(60): q = (lo + hi) / 2; lo, hi = (q, hi) if f(q, side) > 0 else (lo, q)
        out.append((lo + hi) / 2)
    return dict(ratio=float(mid), lo=out[0], hi=out[1])


def statistics(R, Q):
    S = {}
    for setting, (_, _, second) in SETTINGS.items():
        w = Q[f'{setting}|nights']; parts = {'all': w[:, 2] >= 0, 'a': w[:, 2] == 0, 'b': w[:, 2] == 1} if setting == 'pairs' else {'all': w[:, 2] >= 0}
        for which in range(2 if second else 1):
            for part, use in parts.items():
                if len(np.unique(w[use, 0])) < 3 or (which and part != 'all'): continue
                at = lambda d, q, f: Q[f'{setting}|{d}|{R.VERSIONS[d][which]}|{q[0]}|{q[1]}|{f}']; raw = lambda d, q, f: (lambda x: x if x.ndim == 2 else np.repeat(x[None], len(at(d, q, 'right')), 0))(at(d, q, f))[:, use]      # [people, nights]
                get = lambda d, q, f: sleepers(raw(d, q, f), w[use, 0])
                name = setting + ('' if part == 'all' else f', part {part}') + (', second scores' if which else ''); s = S[name] = dict(nights=int(use.sum()), sleepers=len(np.unique(w[use, 0])), means={}, contrasts={}, ratios={}); s['with_decisions'] = int((~np.isnan(get(R.MAIN[0], ('all', 'equal'), 'right')[0])).sum())
                for d in R.PAIRS:
                    for q in [(r, 'equal') for r in RULES] + [(r, 'half') for r in HALVED]: s['means'][f'{d}|{q[0]}|{q[1]}'] = {f: float(np.nanmean(get(d, q, f))) for f in ('changes', 'used', 'changed', 'per', 'lost', 'right')}
                def contrast(a, b, f, times=1.):
                    X = {d: sleepers(raw(d, a, f) - times * raw(d, b, f), w[use, 0]) for d in R.PAIRS}; r = dict(attention=R.estimate([X[d] for d in R.MAIN]), **{d: R.estimate([X[d]]) for d in R.PAIRS})
                    for d in R.PAIRS: r[d].update(people_below=int((np.nanmean(X[d], 1) < 0).sum()), people=len(X[d]), sleepers_below=int((X[d].mean(0) < 0).sum()))
                    return r
                for a, b in CONTRASTS: s['contrasts'][f'{a[0]}, {a[1]} - {b[0]}, {b[1]}'] = {f: contrast(a, b, f) for f in ('changed', 'per', 'lost', 'right')}
                s['bound'] = contrast(*PRIMARY['A'][:4])
                for r in RULES:
                    if r != 'all': a, b = ({d: get(d, (z, 'equal'), 'changed') for d in R.PAIRS} for z in (r, 'all')); s['ratios'][r] = dict(attention=fieller(R, [a[d] for d in R.MAIN], [b[d] for d in R.MAIN]), **{d: fieller(R, [a[d]], [b[d]]) for d in R.PAIRS})
                s['primary'] = verdicts(s) if setting == 'pairs' and part == 'all' and s['with_decisions'] >= ENOUGH else {}
    return S


def verdicts(s):
    """The three primary contrasts, corrected with Holm's method, and the limits for the accuracy."""
    name = lambda j: '%s, %s - %s, %s' % (*PRIMARY[j][0], *PRIMARY[j][1]); J = {j: (s['bound'] if j == 'A' else s['contrasts'][name(j)][PRIMARY[j][2]])['attention'] for j in PRIMARY}; V, top = {}, 0.
    for i, j in enumerate(sorted(J, key=lambda j: J[j]['p'])): top = max(top, min(1., (len(J) - i) * J[j]['p'])); V[j] = dict(J[j], holm=top)
    for j, v in V.items():
        acc = s['contrasts'][name(j)]['right']['attention']; v['verdict'] = 'not distinguished' if v['holm'] >= .05 else 'less' if max(v['each']) < 0 else 'more' if min(v['each']) > 0 else 'datasets disagree'
        v.update(accuracy=acc, accuracy_kept=acc['lo'] > PRIMARY[j][4], holds=v['verdict'] == 'less' and acc['lo'] > PRIMARY[j][4])
    return dict(sorted(V.items()))


def results():
    R = earlier(); Q = {f: dict(np.load(OUT / f'{f}.npz')) for f in ('observed', 'expected')}; o, m = (statistics(R, Q[f]) for f in ('observed', 'expected')); size = {}
    for name, x in o.items():                                           # recorded / expected: saving of both waiting rules against all at once, and of new arrivals half against equal weights
        for d in R.PAIRS:
            for r in ('wait', 'wait, five'): size[f'{name}|{d}|{r}'] = [1 - z[name]['ratios'][r][d]['ratio'] for z in (o, m)]
            size[f'{name}|{d}|new arrivals half'] = [z[name]['contrasts']['five, half - five, equal']['per'][d]['mean'] for z in (o, m)]
    S = dict(observed=o, expected=m, size={q: dict(recorded=a, expected=b, ratio=a / b, fits=FIT[0] <= a / b <= FIT[1]) for q, (a, b) in size.items()}, theorem={s: [sum(x[i] for q, x in T.items() if q.startswith(s + '|')) for i in range(2)] for T in [json.loads((OUT / 'order.json').read_text())] for s in SETTINGS})
    (OUT / 'results.json').write_text(json.dumps(S, indent=1)); report(o, m); print('\nsize', json.dumps({q: x for q, x in S['size'].items() if q.startswith('pairs|')}, indent=1)); print('Theorem A holds in every night, draw and window; comparisons, and those in which waiting changed fewer choices than all at once:', S['theorem']); say('统计完成')


def report(o, m=None):
    f = lambda r: '%+.3f [%+.3f, %+.3f]' % (r['mean'], r['lo'], r['hi'])
    for name, s in o.items():
        print(f'\n===== {name}: {s["nights"]} nights, {s["sleepers"]} sleepers')
        for q, x in s['means'].items():
            d, r, w = q.split('|'); e = m[name]['means'][q] if m else x; b, g = s['means'][f'{d}|all|equal'], (m or o)[name]['means'][f'{d}|all|equal']
            print('  %-36s changes %.2f, in use %.2f | changed per night %.3f (%+.1f%%; model %+.1f%%), per change %.2f | accuracy %.2f (%+.2f; model %+.2f) | lost %.2f' % (q, x['changes'], x['used'], x['changed'], 100 * (x['changed'] / b['changed'] - 1), 100 * (e['changed'] / g['changed'] - 1), x['per'], x['right'], x['right'] - b['right'], e['right'] - g['right'], x['lost']))
        for q, c in s['contrasts'].items():
            for z, r in c.items(): print('  %-36s %-8s attention %s p %.1e | %s' % (q, z, f(r['attention']), r['attention']['p'], ' | '.join('%s %s, below for %d of %d people and %d of %d sleepers' % (d, f(r[d]), r[d]['people_below'], r[d]['people'], r[d]['sleepers_below'], r[d]['nights']) for d in list(r)[1:])))
        for q, r in s['ratios'].items(): print('  %-16s saves, %%: ' % q + ' | '.join('%s %.1f [%.1f, %.1f]' % (d, 100 - 100 * x['ratio'], 100 - 100 * x['hi'], 100 - 100 * x['lo']) for d, x in r.items()))
        for j, v in s['primary'].items(): print('  primary', j, f(v), 'p %.1e, Holm %.1e:' % (v['p'], v['holm']), v['verdict'], '| accuracy', f(v['accuracy']), 'kept' if v['accuracy_kept'] else 'not shown to be kept', '| holds' if v['holds'] else '| does not hold')


if __name__ == '__main__':
    what = sys.argv[1]; first_lock()
    if what in ('fetch', 'score'): raw = Path(sys.argv[2]); raw.mkdir(parents=True, exist_ok=True); dict(fetch=fetch, score=score)[what](raw)
    elif what in ('predict', 'run'): replay(what)
    else: dict(count=count, results=results)[what]()
