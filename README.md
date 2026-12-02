# mFSIR: multi-label feature selection via implicit regularization

Reference implementation of mFSIR and of the evaluation protocol used in the paper
"Multi-label feature selection via implicit regularization and latent label semantics".

## Contents

| File | Content |
|---|---|
| `mfsir/data.py` | reading of the MULAN ARFF datasets, five-fold splits, standardization |
| `mfsir/model.py` | mFSIR (Algorithm 1; equation numbers refer to Section 3 of the paper) |
| `mfsir/mlknn.py`, `mfsir/metrics.py`, `mfsir/evaluation.py` | ML-kNN and the eight evaluation measures |
| `run_mfsir.py` | runs mFSIR with fixed hyper-parameters on one dataset |

## Installation

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Tested with Python 3.9, NumPy 2.0.2, SciPy 1.13.1 and scikit-learn 1.6.1.

## Data

Download the datasets from the MULAN repository (https://mulan.sourceforge.net/datasets-mlc.html)
and place them in `data/` (or set `MFSIR_DATA_DIR`) with the following layout:

```
data/Emotions/emotions.arff        data/Emotions/emotions.xml
data/Scene/scene.arff              data/Scene/scene.xml
data/Yeast/yeast.arff              data/Yeast/yeast.xml
data/birds/birds.arff              (train and test files concatenated)
data/genbase/genbase.arff          data/genbase/genbase.xml
data/enron/enron.arff
data/Medical/medical.arff          data/Medical/medical.xml
data/Langlog/LLOG-F.arff
data/CAL500/CAL500.arff            data/CAL500/CAL500.xml
data/Corel16k/Corel16k001.arff     data/Corel16k/Corel16k001.xml
data/tmc2007-500/tmc2007-500.arff  data/tmc2007-500/tmc2007-500.xml
data/Bibtex/bibtex.arff            data/Bibtex/bibtex.xml
```

## Usage

```
python run_mfsir.py --dataset emotions
python run_mfsir.py --dataset medical --alpha 0.1 --beta 0.01 --varpi 1e-2 --T 3200 --out results/medical.json
```

Default hyper-parameters: alpha = 0.1, beta = 0.01, varpi = 1e-2, T = 3200, l = ceil(q/2), 5-NN graph.
With `--early-stop`, the iterations stop before T once the 30% top-ranked features no longer change
(checked every 10 iterations, unchanged for 5 consecutive checks).
The script prints the mean and standard deviation over the five folds of the eight measures at
30% of the features, and stores the feature scores and the measures for 1% to 30% of the features
in the JSON file given by `--out`.

To use mFSIR on other data:

```python
from mfsir import mfsir
from mfsir.data import standardize
scores = mfsir(standardize(X_train), Y_train)    # higher score = more relevant feature
```

## Reproducibility

All random choices are seeded (fold assignment, subsampling of the training folds larger than
4,000 instances, initialization of the latent blocks), and every run is single-threaded.
With the default hyper-parameters, `run_mfsir.py` gives the following average precision and
macro-F1 (mean over the five folds, 30% of the features):

| Dataset | AP | Macro-F1 |
|---|---|---|
| emotions | 0.743 | 0.561 |
| scene | 0.857 | 0.743 |
| yeast | 0.752 | 0.377 |
| birds | 0.478 | 0.097 |
| genbase | 0.986 | 0.364 |
| enron | 0.643 | 0.102 |
| medical | 0.820 | 0.240 |
| langlog | 0.313 | 0.045 |
| cal500 | 0.492 | 0.123 |
| corel16k | 0.266 | 0.035 |
| tmc2007 | 0.750 | 0.304 |
| bibtex | 0.446 | 0.199 |

## License

MIT (see `LICENSE`).
