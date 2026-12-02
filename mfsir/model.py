"""mFSIR: multi-label feature selection via implicit regularization.


"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors


def heat_graph_laplacian(X, k=5):
    """Laplacian L = D - S of the symmetric k-NN heat-kernel graph, S_ij = exp(-||x_i - x_j||^2 / tau),
    with tau the median squared distance to the k nearest neighbors (Section 3.4)."""
    n = X.shape[0]
    k = int(min(k, n - 1))
    dist, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    d2, idx = dist[:, 1:] ** 2, idx[:, 1:]
    tau = max(float(np.median(d2)), 1e-12)
    S = sp.csr_matrix((np.exp(-d2 / tau).ravel(), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    S = S.maximum(S.T).tocsr()
    return (sp.diags(np.asarray(S.sum(axis=1)).ravel()) - S).tocsr()


def spectral_norm_sq(X, n_iter=50, seed=0):
    """||X||_2^2 by power iteration (used in the step size (6))."""
    v = np.random.default_rng(seed).standard_normal(X.shape[1])
    for _ in range(n_iter):
        v = X.T @ (X @ v)
        v /= np.linalg.norm(v) + 1e-300
    return float(np.linalg.norm(X @ v) ** 2)


def mfsir(X, Y, alpha=0.1, beta=0.01, varpi=1e-2, T=3200, l_frac=0.5, k=5, eta0=0.5, seed=0,
          checkpoints=None, early_stop=False):
    """Feature scores s_j = ||(G o H)_j:||_2 (4) after T iterations of Algorithm 1.

    X : standardized features (n, m); Y : binary labels (n, q).
    If `checkpoints` is a list of iteration counts, returns {t: scores} for each of them.
    If `early_stop` is True, stops before T when the set of the 30% top-ranked features, checked every
    10 iterations, is unchanged for 5 consecutive checks.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, m = X.shape
    l = int(np.ceil(l_frac * Y.shape[1]))
    rng = np.random.default_rng(seed)
    V = rng.random((n, l)) * 0.1
    B = rng.random((l, Y.shape[1])) * 0.1
    L = heat_graph_laplacian(X, k)
    max_deg = float(L.diagonal().max())

    G = np.full((m, l), np.sqrt(2.0) * varpi)          # initialization (2)
    H = np.zeros((m, l))
    s2 = spectral_norm_sq(X)
    XW = np.zeros((n, l))                              # X (G o H), computed once per iteration
    stops = set(checkpoints) if checkpoints else {T}
    n_top, top, same = int(np.ceil(0.3 * m)), None, 0
    out = {}

    for t in range(1, max(stops) + 1):
        # (G, H) update (5) with the step size (6); R is the gradient of 1/2 ||XW - V||_F^2 in W
        R = X.T @ (XW - V)
        eta = eta0 / (s2 * float(np.max(G * G + H * H)) + float(np.max(np.abs(R))) + 1e-12)
        R *= eta
        dG = R * H
        H -= R * G
        G -= dG
        W = G * H
        XW = X @ W

        # V update (7)
        grad_V = 2 * ((V - XW) + alpha * ((V @ B - Y) @ B.T) + beta * (L @ V))
        lam_V = 2 * (1 + alpha * float((B * B).sum()) + 2 * beta * max_deg)
        V -= grad_V / lam_V
        np.maximum(V, 0.0, out=V)

        # B update (8)
        grad_B = 2 * alpha * (V.T @ (V @ B - Y))
        lam_B = 2 * alpha * float((V * V).sum()) + 1e-12
        B -= grad_B / lam_B
        np.maximum(B, 0.0, out=B)

        if t in stops:
            out[t] = np.sqrt((W * W).sum(axis=1))
        if early_stop and t % 10 == 0:
            new = frozenset(np.argpartition(-np.sqrt((W * W).sum(axis=1)), n_top - 1)[:n_top].tolist())
            same = same + 1 if new == top else 0
            top = new
            if same >= 5:
                break
    if early_stop:
        scores = np.sqrt((W * W).sum(axis=1))
        return {**out, t: scores} if checkpoints else scores
    return out if checkpoints else out[T]
