"""NEMAR four-talker: tuned joint decoding and a split-window swap test. See protocol.zh-CN.md.
Stages: prep (recordings to 64 Hz), check (reproduce archived scores, no new outcome shown), fit (GPU), analyse."""
import os, sys, json, csv, itertools, math, time
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent
RAW = Path('/mnt/data1/raw/NEMAR/nm001182/v1.0.5'); SRC = Path('/home/ys/fast/runs/EEGLayoutLab/2026-12-08-nemar-fourtalker-loso')
N, NL, NT = 10, 33, 3840
SUB = list(itertools.combinations(range(N), 4)); PAR = list(itertools.combinations(range(N), 8)); LAY = SUB + PAR
W70 = np.array([[set(s) <= set(p) for s in SUB] for p in PAR], float) / 70
OV = np.array([[len(set(a) - set(b)) for b in PAR] for a in PAR]); EA, EB = np.nonzero(OV == 2)            # 1,260 directed swaps
LAM = 10.0 ** np.arange(-6, 2.01, .5)                                                                    # ridge relative to the mean eigenvalue
WIN = {'full': (0, NT), 'h1': (0, NT // 2 - NL + 1), 'h2': (NT // 2, NT)}                                    # first part stops 0.5 s early so no lag crosses the switch
PID = np.arange(640) // 40; GRP = np.arange(640) % 4                                                       # listener and speech group of each trial
SEED, BOOT = 2026122016, 100000; TMP = Path(os.environ.get('JOINT_TMP', D))   # preprocessed recordings and layout-wise parts
VER = ('original', 'refit')
BCI = '2026-12-22-bci2a-decision-stability'; ext = lambda f: D / f if (D / f).exists() else D.parent / BCI / f   # archived inputs kept with the earlier experiment

def prep_one(p):
    from scipy.signal import butter, resample_poly, sosfiltfilt
    s = f'sub-{p + 1:03d}'; f = RAW / s / 'eeg' / f'{s}_task-fourtalkeraad_acq-ear_eeg.eeg'; x = np.memmap(f, dtype='<f4', mode='r').reshape(-1, 52); sos = butter(4, (2, 8), 'bandpass', fs=500, output='sos'); out = np.zeros((40, NT, 20))
    cols = [10 + i for i in range(10)] + [9 - i for i in range(10)]                                      # position i: left UNI 11+i, right UNI 10-i
    for r in csv.DictReader(open(SRC / 'trial_map.tsv'), delimiter='\t'):
        if r['subject'] != s: continue
        a = int(r['ear_start_sample']); e = np.asarray(x[a:a + 30000][:, cols], float); assert e.shape == (30000, 20) and np.isfinite(e).all() and r['attended_idx'] == '0' and int(r['envelope_id']) == int(r['trial_id']) - 1
        e = sosfiltfilt(sos, e, axis=0); e -= e.mean(0); out[int(r['trial_id']) - 1] = resample_poly(e, 16, 125, axis=0)
    return out
def prep():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex: X = np.concatenate(list(ex.map(prep_one, range(16))))
    Y = np.load(SRC / 'four_envelopes.npz')['envelopes'].astype(float); Y = Y - Y.mean(1, keepdims=True); Y /= Y.std(1, ddof=1, keepdims=True); np.savez(TMP / 'prep.npz', X=X, Y=Y)

class Fit:
    def __init__(s, X, Y, dev=None):
        import torch; global torch_; torch_ = torch; dev = dev or ('cuda' if torch.cuda.is_available() else 'cpu'); torch.set_default_dtype(torch.float64); s.dev = dev
        if dev == 'cuda': torch.cuda.set_per_process_memory_fraction(.25)
        s.X, s.Y = X, Y; s.G = torch.zeros(640, NL * 20, NL * 20, device=dev); s.s = torch.zeros(640, NL * 20, device=dev); s.K = torch.zeros(640, NL * 20, 4, device=dev); s.n2 = torch.zeros(640, 255, device=dev); s.fo = torch.zeros(640, 255, device=dev); s.th = torch.zeros(640, NL * 20, 255)
        M = torch.zeros(20, 255, device=dev)
        for l, q in enumerate(LAY): M[[*q, *[i + 10 for i in q]], l] = 1
        c = M.sum(0)
        for t in range(640):
            x = torch.tensor(X[t], device=dev); B = s.lag(x); q = (x * x) @ M - (x @ M) ** 2 / c; cs = torch.cat([torch.zeros(1, 255, device=dev), q.cumsum(0)]); hi = torch.clamp(torch.arange(NT, device=dev) + NL, max=NT); e = cs[hi] - cs[:-1]
            s.G[t] = B.T @ B; s.s[t] = B.sum(0); s.K[t] = B.T @ torch.tensor(Y[t % 40], device=dev); s.n2[t] = q.sum(0); s.fo[t] = (e * e).sum(0); s.th[t] = (B.T @ e).cpu()
        s.Yn = torch.tensor(Y, device=dev).norm(dim=1); assert (s.n2 > 0).all()
    def lag(s, x):
        B = torch_.zeros(NT, x.shape[1], NL, device=s.dev)
        for l in range(NL): B[:NT - l, :, l] = x[l:]
        return B.reshape(NT, -1)
    @staticmethod
    def car(v, ax=0):                                                                                    # subtract the mean over the layout's channels along axis ax (channel, lag flattened)
        v = v.movedim(ax, -1); u = v.reshape(*v.shape[:-1], -1, NL); return (u - u.mean(-2, keepdim=True)).reshape(v.shape).movedim(-1, ax)
    def layout(s, l, ok):                                                                                # sums per listener and speech group
        T = torch_; q = LAY[l]; ch = [*q, *[i + 10 for i in q]]; ix = torch_.tensor([c * NL + k for c in ch for k in range(NL)], device=s.dev); p = len(ix); w = torch_.tensor(ok, device=s.dev, dtype=T.float64) / s.n2[:, l].sqrt(); g = T.tensor(np.eye(4)[GRP[:40]].T, device=s.dev)
        A = T.zeros(16, 4, p, p, device=s.dev); st = {k: T.zeros(16, 4, p, device=s.dev) for k in ('tot', 'thr', 'cr')}; fo = T.zeros(16, 4, device=s.dev); n = T.zeros(16, 4, device=s.dev)
        for i in range(16):
            r = slice(40 * i, 40 * i + 40); wi = g * w[r]; Gi = s.G[r][:, ix][:, :, ix].reshape(40, -1); A[i] = s.car(s.car(((g * w[r] ** 2) @ Gi).reshape(4, p, p), 1), 2)
            st['tot'][i] = s.car(wi @ s.s[r][:, ix], 1); st['cr'][i] = s.car(wi @ s.K[r][:, ix, 0], 1); st['thr'][i] = s.car((g * w[r] ** 3) @ s.th[r][:, ix.cpu(), l].to(s.dev), 1); fo[i] = (g * w[r] ** 4) @ s.fo[r, l]; n[i] = NT * (g @ (w[r] > 0).double())
        return ix, p, A, st, fo, n
    def cov(s, a, groups):                                                                               # per-listener covariance and archived Ledoit-Wolf shrinkage over the given speech groups
        ix, p, A, st, fo, n = a; g = list(groups); G = A[:, g].sum(1); m0 = n[:, g].sum(1); tot = st['tot'][:, g].sum(1); mu = tot / m0[:, None]; S = G - tot[:, :, None] * mu[:, None]; C = S / (m0 - 1)[:, None, None]; v = C.diagonal(dim1=1, dim2=2).sum(1) / p; m2 = (mu * mu).sum(1)
        de = ((C ** 2).sum((1, 2)) - p * v ** 2) / p; f = fo[:, g].sum(1) + 4 * (T_quad(mu, G) - (mu * st['thr'][:, g].sum(1)).sum(1)) + 2 * m2 * G.diagonal(dim1=1, dim2=2).sum(1) - 3 * m0 * m2 ** 2
        b = (f - 2 * (C * S).sum((1, 2)) + m0 * (C ** 2).sum((1, 2))) / (p * m0 ** 2); return C, v, (b / de).clamp(0, 1), st['cr'][:, g].sum(1)
    def quad(s, ix, H, t):                                                                               # centred scores for trials t and weights H [p, k]: numerator [t, 4, k], squared norm [t, k]
        G = s.G[t][:, ix][:, :, ix]; a = s.s[t][:, ix] @ H; k = s.K[t][:, ix]; GH = G @ H; return (k.mT @ H), (GH * H).sum(1) - a * a / NT
def T_quad(m, G): return torch_.einsum('ia,iab,ib->i', m, G, m)
def solve(R, r): return torch_.cholesky_solve(r[..., None], torch_.linalg.cholesky(R))[..., 0]
TRI = [tuple(g for g in range(4) if g != f) for f in range(4)]; PR = list(itertools.combinations(range(16), 2)); GP = list(itertools.combinations(range(4), 2))
def outer(F, a):                                                                                         # weights [64 folds, 1 + len(LAM), p]: archived shrinkage first, then the ridge path
    p = a[1]; I = torch_.eye(p, device=F.dev); O = torch_.zeros(64, 1 + len(LAM), p, device=F.dev)
    for f in range(4):
        C, v, sh, r = F.cov(a, TRI[f]); L = (1 - sh)[:, None, None] * C + (sh * v)[:, None, None] * I; f0 = [4 * i + f for i in range(16)]; rr = r.sum(0) - r; O[f0, 0] = solve(L.sum(0) - L, rr); R = C.sum(0) - C; vv = v.sum() - v
        for k, lam in enumerate(LAM): O[f0, k + 1] = solve(R + lam * vv[:, None, None] * I, rr)
    return F.car(O, 2)
def inner(F, a, Q):                                                                                      # Q[outer listener, trial, outer speech group, lambda, candidate]
    ix, p = a[:2]; I = torch_.eye(p, device=F.dev); P = torch_.tensor(PR, device=F.dev)
    for ex in GP:
        C, v, _, r = F.cov(a, [g for g in range(4) if g not in ex]); H = torch_.zeros(120, p, len(LAM), device=F.dev)
        for c in range(0, 120, 60):
            i, j = P[c:c + 60].T; R = C.sum(0) - C[i] - C[j]; vv = v.sum() - v[i] - v[j]; rr = r.sum(0) - r[i] - r[j]
            for k, lam in enumerate(LAM): H[c:c + 60, :, k] = solve(R + lam * vv[:, None, None] * I, rr)
        H = F.car(H, 1)
        for q in range(16):
            m = [k for k, pr in enumerate(PR) if q in pr]; o = [sum(PR[k]) - q for k in m]; t = np.array([40 * q + u for u in range(40) if u % 4 in ex]); h = H[m].permute(1, 0, 2).reshape(p, -1); nu, sq = F.quad(ix, h, torch_.tensor(t, device=F.dev)); z = nu / (sq.sqrt()[:, None] * F.Yn[t % 40][:, :, None]); z = z.reshape(len(t), 4, 15, -1).permute(2, 0, 3, 1).cpu().numpy()
            for u, tt in enumerate(t): Q[o, tt, ex[1] if tt % 4 == ex[0] else ex[0]] = z[:, u]
def corr(U, Y):                                                                                          # U [rows, k], Y [rows, 4]
    U = U - U.mean(0); Y = Y - Y.mean(0); return (U.T @ Y) / (U.norm(dim=0)[:, None] * Y.norm(dim=0))
def score(F, Gw):                                                                                        # Gw [layout, fold, model, 660] -> [window, trial, layout, model, 4]
    L, _, K, _ = Gw.shape; S = np.zeros((3, 640, L, K, 4))
    for t in range(640):
        B = F.lag(torch_.tensor(F.X[t], device=F.dev)); U = B @ Gw[:, 4 * PID[t] + GRP[t]].reshape(L * K, -1).T.to(F.dev); y = torch_.tensor(F.Y[t % 40], device=F.dev)
        for w, (a, b) in enumerate(WIN.values()): S[w, t] = corr(U[a:b], y[a:b]).reshape(L, K, 4).cpu().numpy()
    return S
def stat(c, prefix=''):                                                                                  # c [trials, 45] correctness: accuracy, and probability of staying correct across a swap
    return c.mean(), (c[:, EA] & c[:, EB]).mean()
def work(F, name, ok, ls):                                                                               # outer weights, inner scores and reconstruction sizes for a list of layouts
    t0 = time.time(); Gw = torch_.zeros(len(ls), 64, 1 + len(LAM), NL * 20, device='cpu'); Q = np.zeros((len(ls), 16, 640, 4, len(LAM), 4), np.float32); nr = np.zeros((len(ls), 640, 64))
    for j, l in enumerate(ls):
        a = F.layout(l, ok); o = outer(F, a); Gw[j][:, :, a[0].cpu()] = o.cpu(); inner(F, a, Q[j])
        for i in range(16): r = slice(40 * i, 40 * i + 40); nr[j, r] = F.quad(a[0], o[:, 0].T, r)[1].sqrt().cpu().numpy()
        if j % 8 == 0 or j == len(ls) - 1: print(name, 'layout', j + 1, 'of', len(ls), '%.0f s' % (time.time() - t0), flush=True)
    return Gw, Q, nr
def part():                                                                                              # python3 run.py part K N: every N-th layout, both versions
    k, n = int(sys.argv[2]), int(sys.argv[3]); z = np.load(TMP / 'prep.npz'); ok = np.load(ext('nemar_control.npz'))['ok']; F = Fit(z['X'], z['Y']); ls = list(range(k, 255, n))
    for v, name in enumerate(VER): Gw, Q, nr = work(F, name, ok[v], ls); np.savez(TMP / f'part_{name}_{k:02d}.npz', ls=ls, Gw=Gw.numpy(), Q=Q, nr=nr)
def fit():
    z = np.load(TMP / 'prep.npz'); ar = np.load(ext('nemar_control.npz')); t0 = time.time(); F = Fit(z['X'], z['Y']); print('moments %.0f s' % (time.time() - t0), flush=True); out, path, sel = {}, [], {}
    for v, name in enumerate(VER):
        ok = ar['ok'][v]; P = [np.load(f) for f in sorted(TMP.glob(f'part_{name}_*.npz'))]
        if P:
            ls = np.concatenate([p['ls'] for p in P]); assert sorted(ls) == list(range(255)); o = np.argsort(ls); Gw = torch_.tensor(np.concatenate([p['Gw'] for p in P])[o]); Q = np.concatenate([p['Q'] for p in P])[o]; nr = np.concatenate([p['nr'] for p in P])[o][:210]
        else: Gw, Q, nr = work(F, name, ok, range(255)); nr = nr[:210]
        n16 = F.n2[:, 210:].sqrt().cpu().numpy(); fx = torch_.zeros(45, 64, 1, NL * 20)                    # one fixed 16-channel filter: subset filters scaled by their mean training reconstruction size
        for f in range(64):
            tr = ok & (PID != f // 4) & (GRP != f % 4); s = (nr[:, tr, f][:, :, None] / n16[tr][None]).mean(1)
            for m in range(45): i = np.nonzero(W70[m])[0]; fx[m, f, 0] = (Gw[i, f, 0] / torch_.tensor(s[i, m])[:, None]).mean(0)
        S = score(F, Gw); X = score(F, fx)[..., 0, :]; assert abs(S[0][ok][:, :210, 0] - ar['F'][v][ok]).max() < 1e-8 and abs(S[0][ok][:, 210:, 0] - ar['J'][v][ok]).max() < 1e-8; print(name, 'archived scores reproduced %.0f s' % (time.time() - t0), flush=True)
        pick = np.zeros((64, 3), int); tab = np.zeros((64, len(LAM), 4))
        for f in range(64):
            tr = np.nonzero(ok & (PID != f // 4) & (GRP != f % 4))[0]; q = Q[:, f // 4, tr, f % 4]; cj = (q[210:].argmax(-1) == 0); cs = (np.tensordot(W70, q[:210], 1).argmax(-1) == 0)
            for k in range(len(LAM)): tab[f, k] = *stat(cj[:, :, k].T), *stat(cs[:, :, k].T)
            best = lambda c: int(np.nonzero(tab[f, :, c] >= tab[f, :, c].max() - 1e-12)[0][-1])           # ties go to the stronger ridge
            pick[f] = best(0), best(1), best(2)
        fo = 4 * PID + GRP; ii = np.arange(640); J, S8 = S[:, :, 210:], S[:, :, :210]; out[f'{name}_pick'] = pick; out[f'{name}_inner'] = tab
        for w, wn in enumerate(WIN):
            out[f'{name}_{wn}_F'] = S8[w, :, :, 0]; out[f'{name}_{wn}_J'] = J[w, :, :, 0]; out[f'{name}_{wn}_Jt'] = J[w, ii, :, pick[fo, 0] + 1]; out[f'{name}_{wn}_Js'] = J[w, ii, :, pick[fo, 1] + 1]; out[f'{name}_{wn}_Ft'] = S8[w, ii, :, pick[fo, 2] + 1]; out[f'{name}_{wn}_X'] = X[w]
        for k in range(1 + len(LAM)):                                                                    # descriptive ridge path on the outer test
            cj = J[0, :, :, k].argmax(-1); ct = np.einsum('ps,tsc->tpc', W70, S8[0, :, :, k]).argmax(-1)
            for i in range(16):
                r = ok & (PID == i)
                for nm, c in (('joint', cj[r]), ('mean', ct[r])): g = c == 0; path.append(dict(version=name, ridge='archived' if k == 0 else LAM[k - 1], method=nm, listener=i + 1, accuracy=100 * g.mean(), disagreement=100 * (c[:, EA] != c[:, EB]).mean(), own_start_error=100 * (g[:, EA] & ~g[:, EB]).sum() / g[:, EA].sum()))
        np.savez_compressed(D / 'scores.npz', **out); save('ridge_path.csv', path); print(name, 'done %.0f s' % (time.time() - t0), flush=True); del Gw, Q, S
def save(f, rows):
    with open(D / f, 'w', newline='') as h: w = csv.DictWriter(h, rows[0].keys()); w.writeheader(); w.writerows(rows)

# ---------- analysis ----------
def family(M):                                                                                          # M [16 listeners, contrasts]: mean, simultaneous 95% CI and pointwise 95% CI, as in the manuscript
    d = np.random.default_rng(SEED).multinomial(16, np.ones(16) / 16, BOOT) / 16; mu = M.mean(0); b = d @ M; sd = b.std(0, ddof=1); c = np.quantile(np.abs((b - mu) / np.where(sd > 0, sd, 1)).max(1), .95); lo, hi = np.quantile(b, [.025, .975], axis=0)
    return dict(mean=mu.tolist(), sim_lo=(mu - c * sd).tolist(), sim_hi=(mu + c * sd).tolist(), lo=lo.tolist(), hi=hi.tolist(), critical=float(c), better=(M > 0).sum(0).tolist())
def swap(A, B, a=None, b=None):                                                                          # error of A and B after a swap from common correct starts; a, b: decisions after the swap if they differ from the start
    s = ((A == 0) & (B == 0))[:, EA]; a = A if a is None else a; b = B if b is None else b; g = lambda q: (q[:, EB] if q.shape[1] == 45 else q); return 100 * (s & (g(a) != 0)).sum() / s.sum(), 100 * (s & (g(b) != 0)).sum() / s.sum()
def load(z, name, w): m = lambda F: np.einsum('ps,tsc->tpc', W70, F); g = lambda k: z[f'{name}_{w}_{k}']; return dict(J=g('J'), T=m(g('F')), Jt=g('Jt'), Js=g('Js'), Tt=m(g('Ft')), X=g('X'))
def analyse():
    z = np.load(D / 'scores.npz'); ok = np.load(ext('nemar_control.npz'))['ok']; R, per = {}, []; acc = lambda c: 100 * (c == 0).mean()
    e2, e2s, e1, fixd = [], [], [], []
    for v, name in enumerate(VER):
        full, h1, h2 = (load(z, name, w) for w in WIN); r2, r2s, r1, rf = [], [], [], []
        for i in range(16):
            t = ok[v] & (PID == i); c = {k: q[t].argmax(-1) for k, q in full.items()}; row = dict(version=name, listener=i + 1, windows=int(t.sum()), **{f'accuracy_{k}': acc(q) for k, q in c.items()}, **{f'disagreement_{k}': 100 * (q[:, EA] != q[:, EB]).mean() for k, q in c.items()})
            for a, b in (('J', 'T'), ('Jt', 'T'), ('Jt', 'Tt'), ('Js', 'T'), ('Js', 'Tt'), ('J', 'X'), ('T', 'X'), ('J', 'Jt')): row[f'error_{a}_vs_{b}'], row[f'error_{b}_vs_{a}'] = swap(c[a], c[b])
            d = lambda a, b: row[f'error_{a}_vs_{b}'] - row[f'error_{b}_vs_{a}']; r2.append([d('Jt', 'T'), d('Jt', 'Tt'), row['accuracy_T'] - row['accuracy_Jt'], row['accuracy_Tt'] - row['accuracy_Jt']]); r2s.append([d('Js', 'T'), d('Js', 'Tt'), d('J', 'Jt'), row['accuracy_Jt'] - row['accuracy_J']])
            row['same_choice_T_X'] = 100 * (c['T'] == c['X']).mean(); rf.append([d('J', 'X'), d('X', 'T') if 'error_X_vs_T' in row else 0, row['accuracy_X'] - row['accuracy_J'], row['accuracy_X'] - row['accuracy_T']])
            u = {}                                                                                       # split window: layout M in the first part, N in the second
            for k in ('J', 'T', 'Jt', 'Tt'):
                a, b = h1[k][t], h2[k][t]; keep = a.argmax(-1); new = b.argmax(-1); pool = (a[:, EA] + b[:, EB]).argmax(-1); stay = (a + b).argmax(-1); u[k] = keep, new, pool; row |= {f'split_keep_{k}': acc(keep), f'split_new_{k}': acc(new), f'split_pool_{k}': acc(pool), f'split_noswap_{k}': acc(stay)}
            for a, b in (('J', 'T'), ('Jt', 'Tt')): row[f'split_error_new_{a}'], row[f'split_error_new_{b}'] = swap(u[a][0], u[b][0], u[a][1], u[b][1]); row[f'split_error_pool_{a}'], row[f'split_error_pool_{b}'] = swap(u[a][0], u[b][0], u[a][2], u[b][2])
            r1.append([row['split_pool_T'] - row['split_keep_T'], row['split_error_pool_J'] - row['split_error_pool_T'], row['split_pool_T'] - row['split_pool_J']]); per.append(row)
        e2.append(r2); e2s.append(r2s); e1.append(r1); fixd.append(rf)
    names = {'tuned': ['error Jt-T', 'error Jt-Tt', 'accuracy T-Jt', 'accuracy Tt-Jt'], 'tuned_secondary': ['error Js-T', 'error Js-Tt', 'error J-Jt', 'accuracy Jt-J'], 'split': ['accuracy pooled-kept, T', 'error after pooling J-T', 'accuracy pooled T-J'], 'fixed_filter': ['error J-X', 'error X-T', 'accuracy X-J', 'accuracy X-T']}
    for k, q in (('tuned', e2), ('tuned_secondary', e2s), ('split', e1), ('fixed_filter', fixd)): R[k] = dict(contrasts=[f'{n}, {w}' for w in VER for n in names[k]], **family(np.concatenate([np.array(x) for x in q], 1)))
    old = family(np.array([[r['accuracy_T'] - r['accuracy_J'], r['disagreement_J'] - r['disagreement_T'], r['error_J_vs_T'] - r['error_T_vs_J']] for r in per]).reshape(2, 16, 3).transpose(1, 0, 2).reshape(16, 6)); R['table1_replay'] = old
    for v, name in enumerate(VER): m = [r for r in per if r['version'] == name]; R[f'means_{name}'] = {k: float(np.mean([r[k] for r in m])) for k in m[0] if k not in ('version', 'listener')}; R[f'ridge_{name}'] = {k: np.bincount(z[f'{name}_pick'][:, j], minlength=len(LAM)).tolist() for j, k in enumerate(('Jt', 'Js', 'Tt'))}
    e = R['tuned']; s = [(e['sim_lo'][4 * v], e['sim_hi'][4 * v]) for v in (0, 1)]; R['decision_tuned'] = 'averaging more stable' if all(a > 0 for a, _ in s) else 'joint more stable' if all(b < 0 for _, b in s) else 'not separated'
    s = [(e['sim_lo'][4 * v + 1], e['sim_hi'][4 * v + 1]) for v in (0, 1)]; R['decision_same_tuning'] = 'averaging more stable' if all(a > 0 for a, _ in s) else 'joint more stable' if all(b < 0 for _, b in s) else 'not separated'
    e = R['split']; g = lambda j: all(e['sim_lo'][3 * v + j] > 0 for v in (0, 1)); R['decision_split'] = dict(new_data_beats_keeping=g(0), averaging_fewer_errors_after_pooling=g(1), averaging_more_accurate_after_pooling=g(2))
    e = R['fixed_filter']; R['decision_fixed'] = all(e['sim_hi'][4 * v + 1] <= 1 for v in (0, 1)) and all(R[f'means_{n}']['same_choice_T_X'] >= 95 for n in VER)
    save('listeners.csv', per); json.dump(R, open(D / 'results.json', 'w'), indent=1); print(json.dumps({k: R[k] for k in R if not k.startswith('means')}, indent=1))
def formula():                                                                                           # the score-change formula on decoders it was not developed on, and the same model with the target's mean lead added
    import torch as T; dev = 'cuda' if T.cuda.is_available() else 'cpu'; dev == 'cuda' and T.cuda.set_per_process_memory_fraction(.25); f64 = T.float64; z = np.load(D / 'scores.npz'); ok = np.load(ext('nemar_control.npz'))['ok']; gen = T.Generator(dev).manual_seed(20261222); xs = np.linspace(0, math.sqrt(2), 142); h = np.zeros(142); rows, res, DES = [], {}, []
    for _ in range(5):
        G, K = (T.randn(2_000_000, 4, generator=gen, device=dev) for _ in range(2)); c = G.argmax(1)
        for i, x in enumerate(xs): r = 1 - x * x / 2; h[i] += (c != (r * G + math.sqrt(max(0, 1 - r * r)) * K).argmax(1)).double().mean().item() / 5
    for m in list(range(4, 10)) + ['joint']:
        P = PAR if m == 'joint' else list(itertools.combinations(range(N), m)); k = 8 if m == 'joint' else m; W = None if m == 'joint' else T.tensor([[set(s) <= set(q) for s in SUB] for q in P], device=dev, dtype=f64); A = np.array([[len(set(p) - set(q)) for q in P] for p in P])
        DES += [(m, k, d, None if W is None else W / W.sum(1, keepdim=True), *np.nonzero(A == d)) for d in range(1, (2 if m == 'joint' else min(k, N - k)) + 1)]
    def lead(X, e, q):                                                                                   # exchangeable noise around the mean score of the target and its rivals
        mu = X.mean((0, 1)); v = ((X - mu) ** 2).sum(-1).mean().item(); r = 1 - q / (2 * v); mu = (mu / math.sqrt(v / 3)).float(); return (((G + mu).argmax(1)) != (r * G + math.sqrt(max(0, 1 - r * r)) * K + mu).argmax(1)).double().mean().item()
    def one(name, parts):                                                                                # parts: per person (subset scores or None, 16-channel scores)
        o, f, l, use = [], [], [], [q for q in DES if q[0] == 'joint' or parts[0][0] is not None]
        for F, J in parts:
            a = []
            for m, k, d, W, i, j in use:
                X = J if W is None else T.einsum('ps,tsc->tpc', W, F); X = X - X.mean(-1, keepdim=True); c = X.argmax(-1); e = (X ** 2).sum(-1).mean().item(); q = sum(((X[u:u + 64][:, i] - X[u:u + 64][:, j]) ** 2).sum().item() for u in range(0, len(X), 64)) / (len(X) * len(i)); a.append([(c[:, i] != c[:, j]).double().mean().item(), np.interp(math.sqrt(q / e), xs, h), lead(X, e, q)])
            a = 100 * np.array(a); o.append(a[:, 0]); f.append(a[:, 1]); l.append(a[:, 2])
        o, f, l = (np.mean(q, 0) for q in (o, f, l)); g = lambda e: dict(mae=float(abs(e).mean()), max=float(abs(e).max()), bias=float(e.mean())); res[name] = dict(designs=len(use), formula=g(f - o), with_lead=g(l - o)); rows.extend(dict(data=name, kind='joint' if q[0] == 'joint' else 'mean', channels=2 * q[1], replaced=2 * q[2], observed=o[k], formula=f[k], with_lead=l[k]) for k, q in enumerate(use))
    t = lambda q: T.tensor(q, device=dev, dtype=f64)
    for v, name in enumerate(VER):
        for lab, a, b in (('archived', 'F', 'J'), ('tuned', 'Ft', 'Jt'), ('stability-tuned joint', None, 'Js'), ('fixed filter', None, 'X')): one(f'{name}, {lab}', [(None if a is None else t(z[f'{name}_full_{a}'][ok[v] & (PID == i)]), t(z[f'{name}_full_{b}'][ok[v] & (PID == i)])) for i in range(16)])
    q = np.load(ext('bci2a_scores.npz') if (D / 'bci2a_scores.npz').exists() else D.parent / BCI / 'scores.npz')
    def first(p): y = q[f'all_{p}_day2_y']; i = (y[:, None] + np.arange(4)) % 4; S = np.take_along_axis(q[f'all_{p}_day2'], i[:, None].repeat(255, 1), 2); return t(S[:, :210]), t(S[:, 210:])
    one('motor imagery', [first(p) for p in range(1, 10)]); save('formula.csv', rows); json.dump(res, open(D / 'formula.json', 'w'), indent=1); print(json.dumps(res, indent=1))
def check():                                                                                             # agreement with archived scores and with direct least squares; prints differences only
    z = np.load(TMP / 'prep.npz'); ar = np.load(ext('nemar_control.npz')); F = Fit(z['X'], z['Y']); X, Y = z['X'], z['Y']
    for l in (0, 254):
        for v in (0, 1):
            ok = ar['ok'][v]; t0 = time.time(); a = F.layout(l, ok); o = outer(F, a); Gw = torch_.zeros(1, 64, 1, NL * 20); Gw[0, :, 0][:, a[0].cpu()] = o[:, 0].cpu(); S = score(F, Gw)[0, :, 0, 0]; A = ar['F'][v][:, l] if l < 210 else ar['J'][v][:, l - 210]; print('layout', l, VER[v], 'archived score difference %.1e' % abs(S - A)[ok].max(), '%.1f s' % (time.time() - t0), flush=True)
    l, v = 210, 1; ok = ar['ok'][v]; a = F.layout(l, ok); Q = np.zeros((16, 640, 4, len(LAM), 4), np.float32); t0 = time.time(); inner(F, a, Q); print('inner folds, one 16-channel layout %.1f s' % (time.time() - t0)); q = LAY[l]; ch = [*q, *[i + 10 for i in q]]; bad = 0
    def dm(t): x = X[t][:, ch]; x = x - x.mean(1, keepdims=True); x = x / np.linalg.norm(x); B = np.zeros((NT, 16, NL)); [B.__setitem__((slice(0, NT - j), slice(None), j), x[j:]) for j in range(NL)]; return B.reshape(NT, -1)
    for (p, f), (h, g), k in (((3, 1), (9, 2), 4), ((12, 0), (6, 3), 11)):                                  # outer fold, inner held-out cell, ridge index
        R = 0; r = 0; vs = 0
        for i in range(16):
            if i in (p, h): continue
            t = [40 * i + u for u in range(40) if u % 4 not in (f, g) and ok[40 * i + u]]; B = np.concatenate([dm(u) for u in t]); y = np.concatenate([Y[u % 40][:, 0] for u in t]); C = np.cov(B.T); R = R + C; vs += np.trace(C) / len(C); r = r + B.T @ y
        w = np.linalg.solve(R + LAM[k] * vs * np.eye(len(R)), r)
        for u in range(40):
            if u % 4 == g: s = np.corrcoef(dm(40 * h + u) @ w, Y[u].T)[0, 1:]; bad = max(bad, abs(s - Q[p, 40 * h + u, f, k]).max())
    print('inner scores against direct least squares: largest difference %.1e' % bad)
if __name__ == '__main__': {'prep': prep, 'check': check, 'part': part, 'fit': fit, 'analyse': analyse, 'formula': formula}[sys.argv[1]]()
