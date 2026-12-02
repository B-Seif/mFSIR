"""Run mFSIR with fixed hyper-parameters on one dataset (five-fold cross-validation, ML-kNN).

Example:
    python run_mfsir.py --dataset emotions
    python run_mfsir.py --dataset medical --alpha 0.1 --beta 0.01 --varpi 1e-2 --T 3200 --out results/medical.json
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import time

import numpy as np

from mfsir import mfsir
from mfsir.data import REGISTRY, folds, standardize
from mfsir.evaluation import evaluate

SEED = 1000
FRACS = [0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.30]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(REGISTRY))
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--varpi", type=float, default=1e-2)
    ap.add_argument("--T", type=int, default=3200)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--early-stop", action="store_true", help="stop when the top 30%% features are stable")
    ap.add_argument("--out", default=None, help="JSON file for the per-fold results")
    a = ap.parse_args()

    results = {}
    for f, (Xtr, Ytr, Xte, Yte) in enumerate(folds(a.dataset, a.folds, seed=SEED)):
        t0 = time.time()
        scores = mfsir(standardize(Xtr), Ytr, alpha=a.alpha, beta=a.beta, varpi=a.varpi, T=a.T, seed=SEED + f,
                       early_stop=a.early_stop)
        dt = time.time() - t0
        results[f] = {"seconds": dt, "scores": scores.tolist(),
                      "by_frac": {str(int(round(100 * r))): evaluate(scores, r, Xtr, Ytr, Xte, Yte) for r in FRACS}}
        print(f"fold {f}: AP@30% = {results[f]['by_frac']['30']['average_precision']:.4f} ({dt:.1f} s)")

    keys = list(results[0]["by_frac"]["30"])
    print(f"\n{a.dataset}, 30% of the features, mean +/- std over {a.folds} folds")
    for k in keys:
        v = [results[f]["by_frac"]["30"][k] for f in results]
        print(f"  {k:18s} {np.mean(v):.4f} +/- {np.std(v, ddof=1):.4f}")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump({"dataset": a.dataset, "params": vars(a), "folds": results}, fh)


if __name__ == "__main__":
    main()
