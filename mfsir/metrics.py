"""
Multi-label evaluation measures.

"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# threshold-based metrics (need binary predictions)
# --------------------------------------------------------------------------
def hamming_loss(pred, Y):
    pred = np.asarray(pred) > 0
    Y = np.asarray(Y) > 0
    return float(np.count_nonzero(pred ^ Y) / Y.size)


def macro_f1(pred, Y):
    pred = np.asarray(pred) > 0
    Y = np.asarray(Y) > 0
    tp = np.count_nonzero(pred & Y, axis=0)
    fp = np.count_nonzero(pred & ~Y, axis=0)
    fn = np.count_nonzero(~pred & Y, axis=0)
    denom = 2 * tp + fp + fn
    f1 = np.where(denom == 0, 0.0, (2 * tp) / np.maximum(denom, 1))
    return float(f1.mean())


def micro_f1(pred, Y):
    """Micro-averaged F1: pool TP/FP/FN over all labels then compute F1."""
    pred = np.asarray(pred) > 0
    Y = np.asarray(Y) > 0
    tp = np.count_nonzero(pred & Y)
    fp = np.count_nonzero(pred & ~Y)
    fn = np.count_nonzero(~pred & Y)
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom else 0.0


# --------------------------------------------------------------------------
# ranking metrics (need real-valued confidences)
# --------------------------------------------------------------------------
def _pos_neg_iter(Y):
    Y = np.asarray(Y) > 0
    for i in range(Y.shape[0]):
        pos = np.where(Y[i])[0]
        neg = np.where(~Y[i])[0]
        yield i, pos, neg


def ranking_loss_matlab(conf, Y):
    """Ranking loss with ties counted as full errors (MATLAB reference implementation)."""
    conf = np.asarray(conf, dtype=np.float64)
    vals = []
    for i, pos, neg in _pos_neg_iter(Y):
        if pos.size == 0 or neg.size == 0:
            vals.append(0.0)
            continue
        cpos = conf[i, pos][:, None]
        cneg = conf[i, neg][None, :]
        err = np.count_nonzero(cpos <= cneg)
        vals.append(err / (pos.size * neg.size))
    return float(np.mean(vals))


def ranking_loss(conf, Y):
    """Standard ranking loss: a tie (cpos == cneg) is counted as half an error."""
    conf = np.asarray(conf, dtype=np.float64)
    vals = []
    for i, pos, neg in _pos_neg_iter(Y):
        if pos.size == 0 or neg.size == 0:
            vals.append(0.0)
            continue
        cpos = conf[i, pos][:, None]
        cneg = conf[i, neg][None, :]
        err = np.count_nonzero(cpos < cneg) + 0.5 * np.count_nonzero(cpos == cneg)
        vals.append(err / (pos.size * neg.size))
    return float(np.mean(vals))


def one_error(conf, Y):
    conf = np.asarray(conf, dtype=np.float64)
    Y = np.asarray(Y) > 0
    top = np.argmax(conf, axis=1)
    hit = Y[np.arange(Y.shape[0]), top]
    # instances with no positive label are excluded
    has_pos = Y.any(axis=1)
    if not has_pos.any():
        return 0.0
    return float(1.0 - hit[has_pos].mean())


def coverage(conf, Y):
    """Normalised coverage in [0,1]: how far down the ranked list to cover all
    true labels, divided by (L-1)."""
    conf = np.asarray(conf, dtype=np.float64)
    Y = np.asarray(Y) > 0
    L = Y.shape[1]
    order = np.argsort(-conf, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(conf.shape[0])[:, None]
    ranks[rows, order] = np.arange(L)[None, :]   # 0-based rank of each label
    vals = []
    for i, pos, _ in _pos_neg_iter(Y):
        if pos.size == 0:
            continue
        vals.append(ranks[i, pos].max())
    if not vals:
        return 0.0
    return float(np.mean(vals) / (L - 1))


def average_precision(conf, Y):
    conf = np.asarray(conf, dtype=np.float64)
    Y = np.asarray(Y) > 0
    L = Y.shape[1]
    order = np.argsort(-conf, axis=1, kind="stable")
    ranks = np.empty((conf.shape[0], L), dtype=np.int64)
    rows = np.arange(conf.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, L + 1)[None, :]   # 1-based rank
    vals = []
    for i, pos, _ in _pos_neg_iter(Y):
        if pos.size == 0:
            continue
        rp = np.sort(ranks[i, pos])
        prec = (np.arange(1, rp.size + 1)) / rp
        vals.append(prec.mean())
    return float(np.mean(vals)) if vals else 0.0


def macro_auc(conf, Y):
    """Label-wise (macro) AUC, averaged over labels with both classes present."""
    conf = np.asarray(conf, dtype=np.float64)
    Y = np.asarray(Y) > 0
    aucs = []
    for l in range(Y.shape[1]):
        y = Y[:, l]
        npos = np.count_nonzero(y)
        nneg = y.size - npos
        if npos == 0 or nneg == 0:
            continue
        # AUC via rank statistic (Mann-Whitney U)
        order = np.argsort(conf[:, l], kind="stable")
        ranks = np.empty(y.size)
        ranks[order] = np.arange(1, y.size + 1)
        # average ranks for ties
        s = conf[:, l]
        # handle ties by averaging ranks
        _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
        csum = np.cumsum(counts)
        start = csum - counts
        avg_rank = (start + csum + 1) / 2.0
        ranks = avg_rank[inv]
        auc = (ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)
        aucs.append(auc)
    return float(np.mean(aucs)) if aucs else 0.0


def precision_at_k(conf, Y, k=5):
    conf = np.asarray(conf, dtype=np.float64)
    Y = np.asarray(Y) > 0
    L = Y.shape[1]
    k = min(k, L)
    topk = np.argsort(-conf, axis=1, kind="stable")[:, :k]
    rows = np.arange(conf.shape[0])[:, None]
    hits = Y[rows, topk].sum(axis=1)
    return float((hits / k).mean())


def ndcg_at_k(conf, Y, k=5):
    conf = np.asarray(conf, dtype=np.float64)
    Y = np.asarray(Y) > 0
    L = Y.shape[1]
    k = min(k, L)
    order = np.argsort(-conf, axis=1, kind="stable")[:, :k]
    rows = np.arange(conf.shape[0])[:, None]
    gains = Y[rows, order]
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (gains * discount).sum(axis=1)
    vals = []
    for i in range(conf.shape[0]):
        npos = min(int(Y[i].sum()), k)
        if npos == 0:
            continue
        idcg = discount[:npos].sum()
        vals.append(dcg[i] / idcg)
    return float(np.mean(vals)) if vals else 0.0


def core_three(conf, pred, Y):
    return {
        "ranking_loss": ranking_loss_matlab(conf, Y),
        "hamming_loss": hamming_loss(pred, Y),
        "macro_f1": macro_f1(pred, Y),
    }


# the seven measures reported in the tables (subset accuracy is added by the callers)
def seven_metrics(conf, pred, Y):
    return {
        "hamming_loss": hamming_loss(pred, Y),
        "ranking_loss": ranking_loss_matlab(conf, Y),
        "one_error": one_error(conf, Y),
        "coverage": coverage(conf, Y),
        "average_precision": average_precision(conf, Y),
        "micro_f1": micro_f1(pred, Y),
        "macro_f1": macro_f1(pred, Y),
    }


def subset_accuracy(pred, Y):
    return float(np.mean(np.all(pred == Y, axis=1)))


def eight_metrics(conf, pred, Y):
    out = seven_metrics(conf, pred, Y)
    out["subset_accuracy"] = subset_accuracy(pred, Y)
    return out
