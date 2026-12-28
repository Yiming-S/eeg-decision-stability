"""Decision stability under electrode substitution on BCI Competition IV 2a.
Stages: selftest (synthetic), control (NEMAR), decode, analyse. See protocol.zh-CN.md. GPU, double precision."""
import sys, json, csv, itertools, math, time
from pathlib import Path
import numpy as np, torch
D = Path(__file__).resolve().parent
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if dev == 'cuda': torch.cuda.set_per_process_memory_fraction(0.25)
torch.set_default_dtype(torch.float64)
CH = 'Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz'.split()
PAIRS = [('FC3','FC4'),('FC1','FC2'),('C5','C6'),('C3','C4'),('C1','C2'),('CP3','CP4'),('CP1','CP2'),('P1','P2'),('FCz','CPz'),('Cz','Pz')]
N = 10
SUB = list(itertools.combinations(range(N), 4)); PAR = list(itertools.combinations(range(N), 8))
OVERLAP = (1.17968954, -0.65945991)      # overlap-only curve, fixed from the 19 averaging designs of NEMAR (original)
SEED, BOOT = 20261222, 100000

# ---------- decoding: tangent space + shrinkage LDA, batched over layouts ----------
def eigh(A, chunk=2000):
    s = A.shape; A = A.reshape(-1, s[-1], s[-1]); w, V = zip(*[torch.linalg.eigh(A[i:i+chunk]) for i in range(0, len(A), chunk)])
    return torch.cat(w).reshape(s[:-1]), torch.cat(V).reshape(s)
def fun(A, f):
    w, V = eigh((A + A.mT) / 2); return (V * f(w)[..., None, :]) @ V.mT
def karcher(C, tol=1e-9, it=100):        # C [L, n, p, p]
    M = C.mean(1)
    for _ in range(it):
        w, V = eigh(M); h = (V * w.sqrt()[:, None]) @ V.mT; g = (V * w.rsqrt()[:, None]) @ V.mT
        S = fun(g[:, None] @ C @ g[:, None], torch.log).mean(1); M = h @ fun(S, torch.exp) @ h
        if S.norm(dim=(1, 2)).max() < tol: return M
    raise RuntimeError('mean did not converge')
def tangent(C, M):
    g = fun(M, lambda w: w.rsqrt()); S = fun(g[:, None] @ C @ g[:, None], torch.log); p = S.shape[-1]
    i, j = torch.triu_indices(p, p, device=S.device); return S[..., i, j] * torch.where(i == j, 1., math.sqrt(2.))
def lda(Z, y):                           # equal priors, pooled within-class covariance with Ledoit-Wolf shrinkage to a scaled identity; Z [L, n, q]
    mu = torch.stack([Z[:, y == c].mean(1) for c in range(4)], 1); X = Z - mu[:, y]; n, q = X.shape[1:]; G = X.mT @ X; X2 = X * X; tr = X2.sum(1) / n; a = tr.sum(1) / q
    d_ = (G ** 2).sum((1, 2)) / n ** 2; b_ = (X2.sum(2) ** 2).sum(1); b = (b_ / n - d_) / (q * n); d = (d_ - 2 * a * tr.sum(1) + q * a ** 2) / q
    s = (torch.minimum(b, d) / d)[:, None, None]; cov = (1 - s) * G / n + s * a[:, None, None] * torch.eye(q, device=Z.device); W = torch.linalg.solve(cov, mu.mT).mT
    return W, -.5 * (W * mu).sum(-1)
def contrasts(sets):                     # orthonormal contrasts inside each layout (equivalent to its own average reference)
    H = []
    for s in sets:
        ch = [CH.index(c) for i in s for c in PAIRS[i]]; c = len(ch); B = torch.zeros(c - 1, 22)
        for k in range(1, c): B[k-1, ch[:k]] = 1 / math.sqrt(k * (k + 1)); B[k-1, ch[k]] = -k / math.sqrt(k * (k + 1))
        H.append(B)
    return torch.stack(H).to(dev)
def fit_score(C, y, tr, te):             # C [n, 22, 22]; returns [n_te, 255, 4]
    out = []
    for sets in (SUB, PAR):
        H = contrasts(sets)[:, None]; A = H @ C[tr] @ H.mT; M = karcher(A); W, b = lda(tangent(A, M), y[tr]); Z = tangent(H @ C[te] @ H.mT, M)
        out.append((Z @ W.mT + b[:, None]).transpose(0, 1))
    return torch.cat(out, 1)
def load(f):
    import scipy.io as sio
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [8, 30], 'bandpass', fs=250, output='sos'); C, y, a, r = [], [], [], []
    runs = [q for q in np.atleast_1d(sio.loadmat(f, squeeze_me=True, struct_as_record=False)['data']) if np.size(q.trial)]; assert len(runs) == 6
    for k, q in enumerate(runs):
        X = np.asarray(q.X[:, :22], float); assert np.isfinite(X).all() and q.fs == 250; X = sosfiltfilt(sos, X, axis=0)
        for t, l, z in zip(q.trial, q.y, q.artifacts):
            e = X[int(t) - 1 + 625:int(t) - 1 + 1125]; assert len(e) == 500; e = e - e.mean(0); C.append(e.T @ e / 499); y.append(int(l) - 1); a.append(int(z)); r.append(k)
    assert len(y) == 288 and np.bincount(y).tolist() == [72] * 4
    return [torch.tensor(np.array(q), device=dev) for q in (C, y, a, r)]
def decode():
    S = {}; t0 = time.time()
    for p in range(1, 10):
        T, E = load(D / 'data' / f'A0{p}T.mat'), load(D / 'data' / f'A0{p}E.mat')
        for v in ('all', 'clean'):
            kT = T[2] == 0 if v == 'clean' else T[2] >= 0; kE = E[2] == 0 if v == 'clean' else E[2] >= 0
            S[f'{v}_{p}_day2'] = fit_score(torch.cat([T[0], E[0]]), torch.cat([T[1], E[1]]), torch.cat([kT, kE & False]).nonzero()[:, 0], torch.cat([kT & False, kE]).nonzero()[:, 0]).cpu().numpy()
            S[f'{v}_{p}_day2_y'] = E[1][kE].cpu().numpy(); o, yy = [], []
            for k in range(6):
                te = (kT & (T[3] == k)).nonzero()[:, 0]; o.append(fit_score(T[0], T[1], (kT & (T[3] != k)).nonzero()[:, 0], te).cpu().numpy()); yy.append(T[1][te].cpu().numpy())
            S[f'{v}_{p}_day1'] = np.concatenate(o); S[f'{v}_{p}_day1_y'] = np.concatenate(yy)
        print('participant', p, 'done %.0f s' % (time.time() - t0), flush=True)
    np.savez_compressed(D / 'scores.npz', **S)

# ---------- analysis ----------
def designs():
    for m in range(4, 10):
        P = list(itertools.combinations(range(N), m)); W = torch.tensor([[float(set(s) <= set(q)) for s in SUB] for q in P], device=dev); W /= W.sum(1, keepdim=True)
        A = torch.tensor([[len(set(p) - set(q)) for q in P] for p in P], device=dev)
        for d in range(1, min(m, N - m) + 1): yield 'mean', m, d, W, (A == d).nonzero().T
    A = torch.tensor([[len(set(p) - set(q)) for q in PAR] for p in PAR], device=dev)
    for d in (1, 2): yield 'joint', 8, d, None, (A == d).nonzero().T
DES = list(designs())
cen = lambda X: X - X.mean(-1, keepdim=True)
def tables(F, J):                        # target is candidate 0; returns per design: x, disagreement, accuracy, own-start post-swap error, D
    out = []
    for k, m, d, W, (a, b) in DES:
        X = cen(J if k == 'joint' else torch.einsum('ps,wsc->wpc', W, F)); c = X.argmax(-1); e = (X ** 2).sum(-1).mean()
        q = sum(((X[i:i+64][:, a] - X[i:i+64][:, b]) ** 2).sum(-1).sum() for i in range(0, len(X), 64)) / (len(X) * len(a)); ca, cb = c[:, a], c[:, b]; s = ca == 0
        out.append([torch.sqrt(q / e).item(), (ca != cb).double().mean().item(), (c == 0).double().mean().item(), ((cb != 0) & s).sum().item() / max(1, s.sum().item()), q.item()])
    return np.array(out)
def curve(n=10_000_000):
    g = torch.Generator(dev).manual_seed(SEED); xs = np.linspace(0, math.sqrt(2), 142); h = np.zeros(142); B = 2_000_000
    for _ in range(n // B):
        G = torch.randn(B, 4, generator=g, device=dev, dtype=torch.float32); K = torch.randn(B, 4, generator=g, device=dev, dtype=torch.float32); c = G.argmax(1)
        for i, x in enumerate(xs): r = 1 - x * x / 2; h[i] += (c != (r * G + math.sqrt(max(0, 1 - r * r)) * K).argmax(1)).double().mean().item() * B / n
    return lambda x: np.interp(x, xs, h)
def rates(cTM, cJM, cTN, cJN):           # start share, then joint probabilities of common start and error, disagreement
    s = (cTM == 0) & (cJM == 0); f = lambda q: q.double().mean().item()
    return np.array([f(s), f(s & (cTN != 0)), f(s & (cJN != 0)), f(cTM != cTN), f(cJM != cJN)])
def head(F, J, y=None, n=8_000_000):     # observed and Gaussian-predicted rates on common correct starts, swap (8, 2)
    W, (a, b) = next((q[3], q[4]) for q in DES if q[:3] == ('mean', 8, 2)); T, J = cen(torch.einsum('ps,wsc->wpc', W, F)), cen(J)
    Z = torch.cat([T[:, a], J[:, a], T[:, b], J[:, b]], -1); ob = rates(*[Z[..., i:i+4].argmax(-1) for i in (0, 4, 8, 12)]); g = torch.Generator(dev).manual_seed(SEED + 1)
    def gauss(Q):
        Q = Q.reshape(-1, 16); mu = Q.mean(0); R = Q - mu; w, V = torch.linalg.eigh(R.T @ R / len(R)); L = (V * w.clamp(min=0).sqrt()).T; o = 0; B = 1_000_000
        for _ in range(n // B): Y = mu + torch.randn(B, 16, generator=g, device=dev) @ L; o = o + rates(*[Y[:, i:i+4].argmax(1) for i in (0, 4, 8, 12)]) * B / n
        return o
    pr = gauss(Z); cl = pr if y is None else sum(gauss(Z[y == c]) * (y == c).double().mean().item() for c in range(4))
    f = lambda q: np.array([100 * q[1] / q[0], 100 * q[2] / q[0], 100 * (q[2] - q[1]) / q[0], 100 * q[3], 100 * q[4], 100 * q[0]])
    return f(ob), f(pr), f(cl)           # mean %, joint %, joint minus mean, disagreement mean, joint, start share
def energy(F):                           # share of centred 8-channel score energy by interaction degree 0..4
    O = torch.tensor([[len(set(a) - set(b)) for b in SUB] for a in SUB], device=dev); w, V = torch.linalg.eigh((O == 1).double()); X = cen(F); o = []
    for l in sorted({round(q) for q in w.tolist()}, reverse=True): U = V[:, (w - l).abs() < 1e-6]; o.append((torch.einsum('sk,wsc->wkc', U, X) ** 2).sum().item())
    return np.array(o) / sum(o)
def summarise(parts, prior=None):        # parts: per-person (F, J, y); prior: day-1 scores that supply the moments
    g = curve(); n = len(parts); src = prior or parts; ob = np.array([tables(*p[:2]) for p in parts]); mo = ob if prior is None else np.array([tables(*p[:2]) for p in prior])
    for r in (ob, mo):                   # the theorem must hold for every person and design
        for i, q in enumerate(DES):
            if q[0] == 'mean': assert (r[:, i, 4] <= q[2] * (4 / q[1]) ** 2 * r[:, 0, 4] * (1 + 1e-9)).all()
    B = np.random.default_rng(SEED).integers(0, n, (BOOT, n)); ci = lambda x: [float(x.mean())] + [float(q) for q in np.quantile(x[B].mean(1), [.025, .975])]
    q = np.array([d / m for _, m, d, *_ in DES]); o = 100 * ob[:, :, 1]; f = 100 * g(mo[:, :, 0]); ov = 100 * (OVERLAP[0] * q + OVERLAP[1] * q * q); err = f.mean(0) - o.mean(0)
    H = [head(*p) for p in parts]; Hp = H if prior is None else [head(*p) for p in prior]; O = np.array([h[0] for h in H]); P = np.array([h[1] for h in Hp]); C = np.array([h[2] for h in Hp]); lo = []
    for i in range(len(DES)):            # overlap curve refitted inside this data set, leaving the design out
        k = np.arange(len(DES)) != i; c = np.linalg.lstsq(np.c_[q[k], q[k] ** 2], o.mean(0)[k], rcond=None)[0]; lo.append(c[0] * q[i] + c[1] * q[i] ** 2 - o.mean(0)[i])
    gap = P[:, 2] - O[:, 2]; r = dict(n=n, formula_mae=float(abs(err).mean()), formula_max=float(abs(err).max()), formula_bias=float(err.mean()), overlap_mae=float(abs(ov - o.mean(0)).mean()), overlap_refit_loo_mae=float(np.abs(lo).mean()),
        observed_mean=ci(O[:, 0]), observed_joint=ci(O[:, 1]), observed_drop=ci(O[:, 2]), predicted_mean=ci(P[:, 0]), predicted_joint=ci(P[:, 1]), predicted_drop=ci(P[:, 2]), gap=ci(gap), byclass_drop=ci(C[:, 2]), byclass_gap=ci(C[:, 2] - O[:, 2]),
        disagreement_mean=ci(O[:, 3]), disagreement_joint=ci(O[:, 4]), start_share=ci(O[:, 5]), energy=np.mean([energy(p[0]) for p in parts], 0).tolist())
    r['C1'] = r['formula_mae'] <= 2.0; r['C2'] = bool(np.sign(r['predicted_drop'][0]) == np.sign(r['observed_drop'][0]) and abs(r['gap'][0]) <= 1.5 and r['gap'][1] <= 0 <= r['gap'][2]); r['C3'] = r['formula_mae'] < r['overlap_mae']
    des = [dict(kind=k, channels=2 * m, replaced=2 * d, x=mo[:, i, 0].mean(), observed=o[:, i].mean(), formula=f[:, i].mean(), overlap=ov[i], accuracy=100 * ob[:, i, 2].mean(), postswap_own=100 * ob[:, i, 3].mean()) for i, (k, m, d, *_) in enumerate(DES)]
    per = [dict(person=i + 1, obs_mean=O[i, 0], obs_joint=O[i, 1], obs_drop=O[i, 2], pred_mean=P[i, 0], pred_joint=P[i, 1], pred_drop=P[i, 2], acc_mean16=100 * ob[i, 17, 2], acc_joint16=100 * ob[i, 20, 2], start_share=O[i, 5]) for i in range(n)]
    return r, des, per
def target_first(S, y):
    S = torch.tensor(S, device=dev); y = torch.tensor(y, device=dev); i = (y[:, None] + torch.arange(4, device=dev)) % 4; S = S.gather(2, i[:, None].expand(-1, 255, -1)); return S[:, :210], S[:, 210:], y
def analyse():
    z = np.load(D / 'scores.npz'); res = {}
    for v in ('all', 'clean'):
        d1, d2 = ([target_first(z[f'{v}_{p}_{d}'], z[f'{v}_{p}_{d}_y']) for p in range(1, 10)] for d in ('day1', 'day2'))
        for name, prior in (('same_day', None), ('prospective', d1)):
            r, des, per = summarise(d2, prior); res[f'{v}_{name}'] = r
            for tag, rows in (('designs', des), ('people', per)):
                with open(D / f'{tag}_{v}_{name}.csv', 'w', newline='') as h: w = csv.DictWriter(h, rows[0].keys()); w.writeheader(); w.writerows(rows)
            print(v, name, json.dumps(r, indent=1), flush=True)
    json.dump(res, open(D / 'results.json', 'w'), indent=1)
def control():                           # NEMAR positive control: must return the archived 16.31 / 20.59 / 4.28
    z = np.load(D / 'nemar_control.npz'); t = lambda q: torch.tensor(q, device=dev)
    for v in (0, 1):
        r, *_ = summarise([(t(z['F'][v][(z['L'] == i) & z['ok'][v]]), t(z['J'][v][(z['L'] == i) & z['ok'][v]]), None) for i in range(16)]); print('NEMAR', v, json.dumps(r), flush=True)
        assert abs(r['observed_mean'][0] - (16.31, 16.91)[v]) < .006 and abs(r['observed_joint'][0] - (20.59, 20.57)[v]) < .006
def selftest():                          # synthetic covariances, saved for the CPU comparison with pyriemann / sklearn
    g = np.random.default_rng(0); A = g.normal(size=(4, 22, 22)) * .15; y = np.repeat(np.arange(4), 40); C = []
    for c in y: X = (np.eye(22) + A[c]) @ g.normal(size=(22, 200)) ; C.append(X @ X.T / 199)
    C = np.array(C); i = g.permutation(160); t0 = time.time(); S = fit_score(torch.tensor(C, device=dev), torch.tensor(y, device=dev), torch.tensor(i[:120], device=dev), torch.tensor(i[120:], device=dev)); print('fit', time.time() - t0, 's; accuracy', (S.argmax(-1).cpu().numpy() == y[i[120:], None]).mean())
    np.savez(D / 'selftest.npz', C=C, y=y, i=i, S=S.cpu().numpy())
if __name__ == '__main__': {'selftest': selftest, 'control': control, 'decode': decode, 'analyse': analyse}[sys.argv[1]]()
