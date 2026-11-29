"""
Evaluation protocol of the paper: top-ranked features, ML-kNN (k = 10, s = 1), eight measures.

"""
from __future__ import annotations

import numpy as np

from . import mlknn
from .metrics import eight_metrics


def select(scores, frac):
    """Indices of the ceil(frac * m) top-ranked features."""
    k = max(1, int(np.ceil(frac * len(scores))))
    return np.sort(np.argsort(-np.asarray(scores))[:k])


def evaluate(scores, frac, Xtr, Ytr, Xte, Yte, k=10):
    idx = select(scores, frac)
    model = mlknn.train(Xtr[:, idx], Ytr, k, 1.0)
    conf = mlknn.predict_conf(Xte[:, idx], model)
    pred = mlknn.threshold_pcut(conf, Ytr)
    return eight_metrics(conf, pred, Yte)
