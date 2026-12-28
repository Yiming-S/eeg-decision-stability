"""Probability that the choice changes when electrodes are replaced, from the size of the score change. No fitted parameters."""
import itertools, numpy as np
from functools import lru_cache
from scipy.stats import norm
from scipy.interpolate import RegularGridInterpolator
H = .05; T = np.arange(-7, 7 + H / 2, H); XS = np.linspace(0, np.sqrt(2), 58); DL = np.arange(-40, 81)          # grid; relative change x; target lead in steps of H
@lru_cache(None)
def table(K):                            # change probability on the grid (x, lead) for K candidates with equal independent Gaussian noise; the target's mean is higher by the lead
    n = len(T); out = np.zeros((len(XS), len(DL))); p = norm.pdf(T)
    def shift(A, d): B = np.pad(A, 100, mode='edge'); return B[100 - d:100 - d + n, 100 - d:100 - d + n]       # A(u - dH, v - dH)
    for i, x in enumerate(XS[1:], 1):
        r = 1 - x * x / 2; s = np.sqrt(1 - r * r); f = p[:, None] * norm.pdf((T[None] - r * T[:, None]) / s) / s; f = f / f.sum()
        c = p[:, None] * norm.cdf((T[None] - r * T[:, None]) / s) * H; F = np.cumsum(c, 0) - c / 2
        for j, d in enumerate(DL): Fd, fd = shift(F, d), np.pad(f, 100)[100 - d:100 - d + n, 100 - d:100 - d + n]; out[i, j] = 1 - (fd * F ** (K - 1)).sum() - (K - 1) * (f * Fd * F ** (K - 2)).sum()
    return RegularGridInterpolator((XS, DL * H), out)
def change(K, rho, lead):
    if K == 2 and np.ndim(lead) == 0 and lead == 0: return np.arccos(np.clip(rho, -1, 1)) / np.pi             # two candidates: closed form
    x = np.sqrt(2 * np.clip(1 - rho, 0, 1)); return table(K)(np.stack(np.broadcast_arrays(x, np.clip(lead, DL[0] * H, DL[-1] * H)), -1))
def parts(X):                            # X [windows, layouts, K], target first: change-rate matrix, score products, noise products, leads (all per layout pair)
    X = X - X.mean(-1, keepdims=True); K = X.shape[-1]; c = X.argmax(-1); n = len(X); C = np.eye(K)[c].transpose(1, 0, 2).reshape(X.shape[1], -1); D = 1 - C @ C.T / n; Z = X.transpose(1, 0, 2).reshape(X.shape[1], -1); m = X.mean(0); G = Z @ Z.T / n; return D, G, G - m @ m.T, m[:, 0] * K / (K - 1), K
VAR = ('pooled', 'pooled + lead', 'pairwise', 'pairwise + lead')
def predict(q, i, j):                    # observed rate and the four versions, averaged over the layout pairs i, j
    D, G, R, m, K = q; g, v = np.diag(G), np.diag(R); s = np.sqrt(v / (K - 1)); dl = m / s
    rp = 1 - (g[i] + g[j] - 2 * G[i, j]).mean() / (g[i] + g[j]).mean(); vp = (v[i] + v[j]).mean() / 2; rl = 1 - (v[i] + v[j] - 2 * R[i, j]).mean() / (2 * vp); lp = (m[i] + m[j]).mean() / 2 / np.sqrt(vp / (K - 1))
    return np.array([D[i, j].mean(), float(change(K, rp, 0.)), float(change(K, rl, lp)), change(K, G[i, j] / np.sqrt(g[i] * g[j]), 0.).mean(), change(K, R[i, j] / np.sqrt(v[i] * v[j]), (dl[i] + dl[j]) / 2).mean()]) * 100
def designs(N, k0, joint):               # averages of k0-pair subsets over m pairs, then joint decoders on m pairs; replaced pairs d
    for kind, ms in (('mean', range(k0, N)), ('joint', joint)):
        for m in ms:
            P = list(itertools.combinations(range(N), m)); A = np.array([[len(set(p) - set(q)) for q in P] for p in P]); yield from ((kind, m, d, P, *np.nonzero(np.triu(A == d))) for d in range(1, min(m, N - m) + 1))
def weights(N, k0, P): S = list(itertools.combinations(range(N), k0)); W = np.array([[set(s) <= set(p) for s in S] for p in P], float); return W / W.sum(1, keepdims=True)
