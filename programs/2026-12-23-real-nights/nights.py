"""Part 1: how do contacts around the ear fail during real nights? See protocol-1.zh-CN.md.
Public recordings: OpenNeuro ds005207 v1.0.0 (cEEGrid on both ears, 250 Hz, one night per person). Only ten seconds of every two minutes are read, by range requests.
python -I -B nights.py fetch DIR   raw pieces of all people to DIR (about 1.2 GB, temporary), list of contacts to people.json
python -I -B nights.py score DIR   quality of every contact in every piece, on the GPU, computed twice -> pieces.npz
python -I -B nights.py count       state of every contact per ten minutes and all statistics -> states.csv, nights.json
Runs on ys: one process, small batches with pauses. OUT: folder of the results; STATUS: file for progress lines (shown on the monitor of ys)."""
import sys, os, re, csv, json, time, hashlib, http.client, threading, queue, numpy as np
from pathlib import Path
from scipy import signal, stats
HERE = Path(__file__).resolve().parent; OUT = Path(os.environ.get('OUT', HERE))
FS, LEN, EVERY, FIRST, APPROVED = 250, 2500, 120, 55, 1.25e9                                   # samples per second, samples per piece, seconds between pieces, start of the first piece, largest download in bytes
SITES = ('1', '2', '3', '4', '4A', '4B', '5', '6', '7', '8'); CONTACTS = ['L' + s for s in SITES] + ['R' + s for s in SITES if s not in ('4A', '4B')]   # R4a is ground and R4b reference, so they have no signal of their own
SHARE = dict(zip(CONTACTS, (.7, .6, .6, .5, .6, .6, .5, .2, .2, .4, .7, .7, .7, .5, .8, .5, .4, .4)))   # Sterr et al. 2018, Fig. 2
LIMITS, TOO_LONG, WIDE = (20., 10.), .2, 100.                                                 # noise limits in microvolts (first: published rule), share of the time, standard deviation limit in microvolts
BLOCK, SHORT, OFF, SOON = 5, 24, .9, 12                                                       # pieces per block (ten minutes), shortest night in blocks (4 h), share of bad contacts that marks an array not worn, blocks within which a contact recovers "soon" (2 h)
BOOT, SEED = int(os.environ.get('BOOT', 10000)), 2026122303                                   # BOOT is lowered only in tests; nights.json keeps the number used
def say(text):                           # progress line, also for the status window
    print(text, flush=True); f = os.environ.get('STATUS')
    if f:
        with open(f, 'a') as h: h.write(time.strftime('%H:%M:%S ') + '真实夜间失效：' + text + '\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# ---------- fetch ----------
HOST, ROOT, SET = 's3.amazonaws.com', '/openneuro.org/', 'ds005207'
def get(c, path, start=None, stop=None):
    for a in range(7):
        try:
            c.request('GET', path, headers={} if start is None else {'Range': f'bytes={start}-{stop}'}); r = c.getresponse(); b = r.read()
            if r.status in (200, 206) and (start is None or len(b) == stop - start + 1): return b
        except (http.client.HTTPException, OSError): pass
        c.close(); time.sleep(2 ** a)
    raise RuntimeError(f'no answer for {path}')
def fetch(raw):
    c = http.client.HTTPSConnection(HOST, timeout=60); keys, more = [], ''
    while True:
        x = get(c, f'{ROOT}?list-type=2&prefix={SET}/sub-&max-keys=1000{more}').decode(); keys += [(k, int(s)) for k, s in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', x, re.S)]; t = re.search(r'<NextContinuationToken>([^<]+)<', x)
        if not t: break
        from urllib.parse import quote; more = '&continuation-token=' + quote(t[1], safe='')
    people, total = {}, 0
    for k, size in keys:
        m = re.fullmatch(SET + r'/(sub-\d+)/ses-\d+/eeg/\1_ses-\d+_task-sleep_acq-cEEGrid_eeg\.fdt', k)
        if not m: continue
        head = ROOT + k[:-len('eeg.fdt')]; rows = [l.split('\t') for l in get(c, head + 'channels.tsv').decode().replace('\r', '\n').split('\n') if l.strip()][1:]; info = json.loads(get(c, head + 'eeg.json')); names = [r[0].strip().upper() for r in rows]
        n = size // (4 * len(names)); assert size % (4 * len(names)) == 0 and info['SamplingFrequency'] == FS and abs(n / FS - info['RecordingDuration']) < 3, (m[1], size, len(names), info)
        eeg = [i for i, r in enumerate(rows) if r[1].strip().upper() == 'EEG']; assert eeg and all(names[i] in CONTACTS for i in eeg) and len({names[i] for i in eeg}) == len(eeg) and all(rows[i][2].strip() in ('uV', '\u00b5V', '\u03bcV') for i in eeg), (m[1], rows)
        starts = list(range(FIRST, int(n / FS - LEN / FS) + 1, EVERY)); total += len(starts) * LEN * 4 * len(names); people[m[1]] = dict(key=k, channels=len(names), eeg=eeg, names=[names[i] for i in eeg], seconds=n / FS, starts=len(starts))
    say('%d 人，要下载 %.2f GB' % (len(people), total / 1e9)); assert total <= APPROVED; (OUT / 'people.json').write_text(json.dumps(people, indent=1)); H = raw / 'hashes.json'; done = json.loads(H.read_text()) if H.exists() else {}
    for number, (p, q) in enumerate(people.items(), 1):
        f = raw / f'{p}.npy'
        if f.exists() and done.get(p) == sha(f): continue
        W = 4 * q['channels']; X = np.empty((q['starts'], LEN, q['channels']), '<f4'); jobs = queue.Queue(); [jobs.put(i) for i in range(q['starts'])]; wrong = []
        def work():
            h = http.client.HTTPSConnection(HOST, timeout=60)
            while True:
                try: i = jobs.get_nowait()
                except queue.Empty: return
                try: a = (FIRST + EVERY * i) * FS * W; X[i] = np.frombuffer(get(h, ROOT + q['key'], a, a + LEN * W - 1), '<f4').reshape(LEN, q['channels'])
                except Exception as e: wrong.append(e); return
        T = [threading.Thread(target=work) for _ in range(4)]; [t.start() for t in T]; [t.join() for t in T]; assert not wrong and jobs.empty(), wrong
        with open(f, 'wb') as h: np.save(h, X); h.flush(); os.fsync(h.fileno())
        assert np.array_equal(np.load(f), X, equal_nan=True); done[p] = sha(f)
        with open(H, 'w') as h: json.dump(done, h); h.flush(); os.fsync(h.fileno())
        say('已下载 %d / %d 人' % (number, len(people)))

# ---------- score ----------
CUT = [signal.tf2sos(*signal.iirnotch(f, 30, FS)) for f in (50, 100)] + [signal.butter(4, 20, 'high', fs=FS, output='sos')]
def filters():                           # notches at 50 and 100 Hz and high-pass at 20 Hz, each forwards and backwards, for a whole piece as one matrix [samples, samples]
    y = np.eye(LEN)
    for s in CUT: y = signal.sosfiltfilt(s, y, axis=0)
    return y.copy()
def quality(x, F):                       # x [pieces, samples, contacts] in microvolts, F filters, both on the GPU. For every contact: share of the time in which the noise above 20 Hz exceeds each limit in nearly all derivations (5th percentile over the references, the contact itself counts as 1); smallest standard deviation over the derivations; no signal
    import torch; lost = ~torch.isfinite(x); x = torch.where(lost, 0., x); dead = ((x[:, 1:] == x[:, :-1]) | lost[:, 1:]).double().mean(1) > .5; x = x - x.mean(1, keepdim=True); y = F @ x
    C = x.shape[2]; i, j = (torch.as_tensor(a, device=x.device) for a in np.triu_indices(C, 1)); w = FS // 2; e = (y[:, :, i] - y[:, :, j]).abs().cumsum(1); e = torch.cat((e[:, w - 1:w], e[:, w:] - e[:, :-w]), 1) / w; out = []   # mean size over half a second
    for l in LIMITS: A = torch.ones((len(x), C, C), dtype=torch.float64, device=x.device); s = (e > l).double().mean(1); A[:, i, j] = s; A[:, j, i] = s; out.append(torch.quantile(A, .05, dim=2))
    v = x.transpose(1, 2) @ x / LEN; q = torch.diagonal(v, dim1=1, dim2=2); s = (q[:, :, None] + q[:, None] - 2 * v).clamp(min=0).sqrt(); s = s + torch.diag(torch.full((C,), np.inf, dtype=torch.float64, device=x.device)).nan_to_num(nan=0., posinf=np.inf); return *out, s.amin(2), dead
def score(raw):
    import torch; people, done, keep = json.loads((OUT / 'people.json').read_text()), json.loads((raw / 'hashes.json').read_text()), {}; F = torch.as_tensor(filters(), device='cuda')
    for number, (p, q) in enumerate(people.items(), 1):
        assert sha(raw / f'{p}.npy') == done[p], p; X = np.load(raw / f'{p}.npy')[:, :, q['eeg']].astype(float); n = len(X); twice = []
        for size, order in ((40, np.arange(n)), (32, np.arange(n)[::-1])):                    # the memory of ys may fail without a message: compute twice, in another order and in other batches
            r = [None] * n
            for a in range(0, n, size):
                k = order[a:a + size]; z = [t.cpu().numpy() for t in quality(torch.as_tensor(X[k], device='cuda'), F)]; time.sleep(.03)
                for b, i in enumerate(k): r[i] = [t[b] for t in z]
            twice.append([np.array([v[a] for v in r]) for a in range(4)])
        assert all(np.allclose(a, b, rtol=1e-9, atol=1e-9) for a, b in zip(*twice)), f'{p}: the two calculations differ'
        for name, v in zip(('noise20', 'noise10', 'spread', 'dead'), twice[0]): keep[f'{p}_{name}'] = v.astype(bool if name == 'dead' else np.float32)
        say('已判断 %d / %d 人的触点' % (number, len(people)))
    np.savez_compressed(OUT / 'pieces.npz', **keep)

# ---------- count ----------
def flags(Z, p, version):                # bad contact in every piece: published noise rule or no signal; strict version: half the noise limit, or a standard deviation above 100 microvolts in every derivation
    return Z[f'{p}_dead'] | ((Z[f'{p}_noise20'] > TOO_LONG) if version == 'published' else (Z[f'{p}_noise10'] > TOO_LONG) | (Z[f'{p}_spread'] > WIDE))
def night(bad, dead, names):             # usable [blocks, 18 contacts]: at most half of the pieces of ten minutes bad. Pieces without any signal are a fault of the device and left out, and so are blocks with fewer than three pieces. Blocks at either end in which nearly all contacts are bad are cut (array not worn)
    n = len(bad) // BLOCK; ok = ~dead.all(1); B, V = bad[:n * BLOCK].reshape(n, BLOCK, -1), ok[:n * BLOCK].reshape(n, BLOCK); v = V.sum(1); b = (B & V[..., None]).sum(1) * 2 > v[:, None]; at = np.flatnonzero(v >= 3); b = b[at]; off = b.mean(1) >= OFF; worn = np.flatnonzero(~off)
    if not len(worn): return np.zeros((0, len(CONTACTS)), bool), at[:0]
    s = slice(worn[0], worn[-1] + 1); U = np.zeros((s.stop - s.start, len(CONTACTS)), bool); U[:, [CONTACTS.index(c) for c in names]] = ~b[s]; return U, at[s]
def pairs(U): return np.stack([U[:, CONTACTS.index('L' + s)] & (U[:, CONTACTS.index('R' + s)] if 'R' + s in CONTACTS else True) for s in SITES], 1)   # a pair works if both contacts do; 4a and 4b by the left contact alone
L8, R8 = ([CONTACTS.index(e + s) for s in SITES if s not in ('4A', '4B')] for e in 'LR')
def one(U, listed):                      # what every statistic needs from one night
    T = len(U); u = U.mean(0); J = (U[:, L8, None] & U[:, None, R8]).mean(0); P = pairs(U).sum(1); r = dict(u=u, J=J, P=np.bincount(P, minlength=11) / T, first=P[0]); wait, seen, dur = [], [], []; ex = np.zeros((2, 2)); kind = np.zeros(4)
    for c in range(U.shape[1]):
        x = U[:, c]; f = np.flatnonzero(x[:-1] & ~x[1:]) + 1; back = [np.flatnonzero(x[a:]) for a in f]; wait += [b[0] if len(b) else T - a for a, b in zip(f, back)]; seen += [len(b) > 0 for b in back]
        once = np.maximum.accumulate(~x); g = once[:-1][x[:-1]].astype(int); e = ~x[1:][x[:-1]]; ex += np.array([[(g == h).sum(), e[g == h].sum()] for h in (0, 1)])
        if c not in listed: kind[0] += T
        elif not x.any(): kind[1] += T
        else: last = np.flatnonzero(x)[-1] + 1; kind[2] += T - last; kind[3] += (~x[:last]).sum()
    new = [int((a & ~b).sum()) for a, b in zip(pairs(U)[:-1], pairs(U)[1:])]; return dict(r, wait=np.array(wait, int), seen=np.array(seen, bool), ex=ex, kind=kind / T / U.shape[1], new=np.bincount([n for n in new if n], minlength=11))
def soon(wait, seen):                    # share of the failed contacts that work again within two hours (Kaplan-Meier: a night can end first)
    s = 1.
    for t in range(1, SOON + 1): n = (wait >= t).sum(); s *= 1 - ((wait == t) & seen).sum() / n if n else 1.
    return 1 - s
def summary(Q):                          # all statistics of a set of nights
    u, J = np.mean([q['u'] for q in Q], 0), np.mean([q['J'] for q in Q], 0); l, r = u[L8], u[R8]; j = np.diag(J); C = J - np.outer(l, r); D = (j - l * r).sum() / (np.minimum(l, r) - l * r).sum(); ex = np.array([q['ex'] for q in Q]); T = ex[:, :, 0].sum(1); T = np.where(T > 0, T, 1); num, den = (ex[:, 1, 1] * ex[:, 0, 0] / T).sum(), (ex[:, 0, 1] * ex[:, 1, 0] / T).sum()
    return dict(share=u, both=j, apart=l * r, same=np.minimum(l, r), together=D, site=np.diag(C).mean() - C[~np.eye(8, dtype=bool)].mean(), count=np.mean([q['P'] for q in Q], 0), eight=np.mean([q['P'][8:].sum() for q in Q]), four=np.mean([q['P'][4:].sum() for q in Q]), first=np.mean([q['first'] for q in Q]), usable=u.mean(), soon=soon(np.concatenate([q['wait'] for q in Q]), np.concatenate([q['seen'] for q in Q])), again=num / den if den else np.nan, failures=np.mean([len(q['wait']) for q in Q]), kind=np.mean([q['kind'] for q in Q], 0), new=np.sum([q['new'] for q in Q], 0))
def count():
    people, Z = json.loads((OUT / 'people.json').read_text()), np.load(OUT / 'pieces.npz'); res, rows = {}, []
    for version in ('published', 'strict'):
        Q, info = [], {}
        for p, q in people.items():
            U, at = night(flags(Z, p, version), Z[f'{p}_dead'], q['names']); info[p] = dict(hours=len(U) / 6, listed=len(q['names']), used=len(U) >= SHORT)
            rows += [dict(version=version, person=p, block=int(a), **{c: int(v) for c, v in zip(CONTACTS, x)}) for a, x in zip(at, U)]
            if len(U) >= SHORT: Q.append(one(U, [CONTACTS.index(c) for c in q['names']])); info[p].update(share=float(U.mean()), pairs_first=int(Q[-1]['first']), pairs_mean=float(pairs(U).sum(1).mean()), failures=len(Q[-1]['wait']))
        S = summary(Q); g = np.random.default_rng(SEED); B = [summary([Q[i] for i in g.integers(0, len(Q), len(Q))]) for _ in range(BOOT)]
        res[version] = dict(nights=len(Q), resamples=BOOT, people=info, **{k: dict(value=np.asarray(v).tolist(), low=np.nanpercentile([b[k] for b in B], 2.5, axis=0).tolist(), high=np.nanpercentile([b[k] for b in B], 97.5, axis=0).tolist()) for k, v in S.items()}, published_order=float(stats.spearmanr(S['share'], [SHARE[c] for c in CONTACTS])[0]))
    with open(OUT / 'states.csv', 'w', newline='') as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    (OUT / 'nights.json').write_text(json.dumps(res, indent=1)); report(res); say('统计完成')
def report(res):
    for v, r in res.items():
        t = lambda k, s=100: '%.1f [%.1f, %.1f]' % tuple(s * r[k][q] for q in ('value', 'low', 'high')); print(f'\n== {v}: {r["nights"]} nights')
        for p, q in r['people'].items(): print('  %s %4.1f h, %2d contacts listed' % (p, q['hours'], q['listed']), '' if not q['used'] else ', usable %.0f%%, pairs at the start %d, mean %.1f, failures of single contacts %d' % (100 * q['share'], q['pairs_first'], q['pairs_mean'], q['failures']), '' if q['used'] else '(too short, not used)')
        print('  usable share of the time, percent:', ' '.join('%s %.0f' % (c, 100 * x) for c, x in zip(CONTACTS, r['share']['value'])), '| rank correlation with the published shares %.2f' % r['published_order'])
        print('  both contacts of pairs 1-8 usable:', np.round(100 * np.array(r['both']['value'])).astype(int), 'if the ears failed independently:', np.round(100 * np.array(r['apart']['value'])).astype(int), 'if together:', np.round(100 * np.array(r['same']['value'])).astype(int))
        print('  0 = ears independent, 1 = together:', t('together', 1), '| extra covariance of the same site: ' + t('site')); print('  usable contacts', t('usable'), '%% | pairs at the start %s | at least eight pairs %s %% of the time, at least four %s %%' % (t('first', 1), t('eight'), t('four'))); print('  number of usable pairs 0..10, percent of the time:', np.round(100 * np.array(r['count']['value']), 1))
        print('  failures per night', t('failures', 1), '| working again within two hours', t('soon'), '% | risk after an earlier failure, times', t('again', 1)); print('  share of all contact time: never connected, bad all night, lost for good, bad for a while:', np.round(100 * np.array(r['kind']['value']), 1)); print('  pairs that fail at the same time, 1..10:', r['new']['value'][1:])
if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'count': count()
    else: raw = Path(sys.argv[2]); raw.mkdir(parents=True, exist_ok=True); dict(fetch=fetch, score=score)[what](raw)
