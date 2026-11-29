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
          checkpoints=None):
    """Feature scores s_j = ||(G o H)_j:||_2 (4) after T iterations of Algorithm 1.

    X : standardized features (n, m); Y : binary labels (n, q).
    If `checkpoints` is a list of iteration counts, returns {t: scores} for each of them.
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
    XtX = X.T @ X if n > m else None
    stops = set(checkpoints) if checkpoints else {T}
    out = {}

    for t in range(1, max(stops) + 1):
        # (G, H) update (5) with the step size (6); R is the gradient of 1/2 ||XW - V||_F^2 in W
        W = G * H
        R = XtX @ W - X.T @ V if XtX is not None else X.T @ (X @ W - V)
        eta = eta0 / (s2 * float(np.max(G ** 2 + H ** 2)) + float(np.max(np.abs(R))) + 1e-12)
        G, H = G - eta * (R * H), H - eta * (R * G)

        # V update (7)
        W = G * H
        grad_V = 2 * ((V - X @ W) + alpha * ((V @ B - Y) @ B.T) + beta * (L @ V))
        lam_V = 2 * (1 + alpha * float((B * B).sum()) + 2 * beta * max_deg)
        V = np.maximum(V - grad_V / lam_V, 0.0)

        # B update (8)
        grad_B = 2 * alpha * (V.T @ (V @ B - Y))
        lam_B = 2 * alpha * float((V * V).sum()) + 1e-12
        B = np.maximum(B - grad_B / lam_B, 0.0)

        if t in stops:
            out[t] = np.sqrt(((G * H) ** 2).sum(axis=1))
    return out if checkpoints else out[T]
