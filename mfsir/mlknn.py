"""
ML-kNN classifier (Zhang and Zhou, 2007)xx.

"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class MLkNNModel:
    P1: np.ndarray      # (L,)   prior P(label present)
    P0: np.ndarray      # (L,)
    Pc1: np.ndarray     # (L, k+1) posterior P(c neighbours | label present)
    Pc0: np.ndarray     # (L, k+1)
    nn: NearestNeighbors
    Ytr: np.ndarray
    k: int


def train(Xtr, Ytr, k, s=1.0):
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Ytr = (np.asarray(Ytr) > 0).astype(np.int64)
    N, L = Ytr.shape
    k = int(min(k, N - 1))

    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xtr)
    _, idx = nn.kneighbors(Xtr)
    idx = idx[:, 1:]                      # drop self

    # C[i, l] = number of neighbours of i carrying label l
    C = Ytr[idx].sum(axis=1)             # (N, L)

    P1 = (s + Ytr.sum(axis=0)) / (2 * s + N)
    P0 = 1.0 - P1

    Pc1 = np.zeros((L, k + 1))
    Pc0 = np.zeros((L, k + 1))
    for l in range(L):
        y1 = Ytr[:, l] == 1
        cl = C[:, l]
        # histogram of neighbour-counts conditioned on label presence/absence
        for c in range(k + 1):
            cc = cl == c
            Pc1[l, c] = s + np.count_nonzero(cc & y1)
            Pc0[l, c] = s + np.count_nonzero(cc & ~y1)
        Pc1[l] /= max(Pc1[l].sum(), 1e-12)
        Pc0[l] /= max(Pc0[l].sum(), 1e-12)

    return MLkNNModel(P1=P1, P0=P0, Pc1=Pc1, Pc0=Pc0, nn=nn, Ytr=Ytr, k=k)


def predict_conf(Xte, model: MLkNNModel):
    """Return confidence matrix conf (Nt, L)."""
    Xte = np.asarray(Xte, dtype=np.float64)
    _, idx = model.nn.kneighbors(Xte, n_neighbors=model.k)
    C = model.Ytr[idx].sum(axis=1)       # (Nt, L)
    L = model.Ytr.shape[1]
    conf = np.zeros((Xte.shape[0], L))
    for l in range(L):
        c = C[:, l]
        num = model.P1[l] * model.Pc1[l, c]
        den = num + model.P0[l] * model.Pc0[l, c]
        conf[:, l] = num / np.maximum(den, 1e-12)
    return conf


def threshold_pcut(conf, Ytrain):
    """Top-K per instance with K = round(avg label cardinality of training set)."""
    Ytrain = np.asarray(Ytrain) > 0
    K = max(1, int(round(Ytrain.sum(axis=1).mean())))
    Nt, L = conf.shape
    K = min(K, L)
    pred = np.zeros((Nt, L), dtype=bool)
    order = np.argsort(-conf, axis=1, kind="stable")[:, :K]
    rows = np.repeat(np.arange(Nt), K)
    pred[rows, order.reshape(-1)] = True
    return pred
