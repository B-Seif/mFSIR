"""
Loading of the MULAN multi-label benchmark datasets from their ARFF files.

"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
DATASETS_ROOT = os.environ.get("MFSIR_DATA_DIR",
                               os.path.normpath(os.path.join(_THIS, "..", "data")))


@dataclass(frozen=True)
class DatasetSpec:
    key: str           # lowercase key used everywhere downstream
    display: str       # display name
    arff: str          # path relative to DATASETS_ROOT
    xml: str | None    # label xml relative to DATASETS_ROOT, or None
    n_features: int    # expected number of features
    n_labels: int      # expected number of labels
    label_pos: str     # 'xml' | 'head' | 'tail'  (used when xml is None)


REGISTRY: dict[str, DatasetSpec] = {
    "bibtex":    DatasetSpec("bibtex", "bibtex", "Bibtex/bibtex.arff", "Bibtex/bibtex.xml", 1836, 159, "xml"),
    "corel16k":  DatasetSpec("corel16k", "Corel16k", "Corel16k/Corel16k001.arff", "Corel16k/Corel16k001.xml", 500, 153, "xml"),
    "emotions":  DatasetSpec("emotions", "emotions", "Emotions/emotions.arff", "Emotions/emotions.xml", 72, 6, "xml"),
    "enron":     DatasetSpec("enron", "Enron", "enron/enron.arff", None, 1001, 53, "tail"),
    "langlog":   DatasetSpec("langlog", "Language log", "Langlog/LLOG-F.arff", None, 1004, 75, "head"),
    "medical":   DatasetSpec("medical", "medical", "Medical/medical.arff", "Medical/medical.xml", 1449, 45, "xml"),
    "scene":     DatasetSpec("scene", "scene", "Scene/scene.arff", "Scene/scene.xml", 294, 6, "xml"),
    "tmc2007":   DatasetSpec("tmc2007", "tmc2007", "tmc2007-500/tmc2007-500.arff", "tmc2007-500/tmc2007-500.xml", 500, 22, "xml"),
    "yeast":     DatasetSpec("yeast", "Yeast", "Yeast/yeast.arff", "Yeast/yeast.xml", 103, 14, "xml"),
    "cal500":    DatasetSpec("cal500", "CAL500", "CAL500/CAL500.arff", "CAL500/CAL500.xml", 68, 174, "xml"),
    "genbase":   DatasetSpec("genbase", "genbase", "genbase/genbase.arff", "genbase/genbase.xml", 1185, 27, "xml"),
    "birds":     DatasetSpec("birds", "birds", "birds/birds.arff", None, 260, 19, "tail"),
}

ORDER = ["emotions", "scene", "yeast", "birds", "genbase", "enron", "medical", "langlog",
         "cal500", "corel16k", "tmc2007", "bibtex"]


def _parse_arff_header(path):
    """Return (attribute_names, is_nominal_flags, nominal_value_lists, data_offset).

    nominal_value_lists[i] is the list of nominal values of attribute i, or None if numeric.
    """
    names, nominal, domains = [], [], []
    with open(path, "r", encoding="latin-1") as fh:
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"No @data section found in {path}")
            stripped = line.strip()
            low = stripped.lower()
            if low.startswith("@attribute"):
                
                m = re.match(r"@attribute\s+('(?:\\.|[^'])*'|\"[^\"]*\"|\S+)\s+(.*)$",
                             stripped, flags=re.IGNORECASE)
                if not m:
                    raise ValueError(f"Bad @attribute line: {stripped!r}")
                name = m.group(1).strip("'\"")
                domain = m.group(2).strip()
                names.append(name)
                is_nom = domain.startswith("{")
                nominal.append(is_nom)
                if is_nom:
                    vals = [v.strip().strip("'\"")
                            for v in domain.strip("{}").split(",")]
                    domains.append(vals)
                else:
                    domains.append(None)
            elif low.startswith("@data"):
                return names, nominal, domains, fh.tell()


_NOMINAL_TRUE = {"yes", "y", "true", "t", "1", "+"}
_NOMINAL_FALSE = {"no", "n", "false", "f", "0", "-", "?"}


def _is_value_like(v):
   
    try:
        float(v)
        return True
    except ValueError:
        return v.strip().lower() in _NOMINAL_TRUE | _NOMINAL_FALSE


def _cell(tok):
    
    try:
        return float(tok)
    except ValueError:
        low = tok.strip().lower()
        if low in _NOMINAL_TRUE:
            return 1.0
        if low in _NOMINAL_FALSE:
            return 0.0
        return 0.0          


def _resolve_label_indices(spec, names, nominal):
   
    n_att = len(names)
    if spec.label_pos == "xml":
        if spec.xml is None:
            raise ValueError(f"{spec.key}: label_pos=xml but no xml given")
        xml_path = os.path.join(DATASETS_ROOT, spec.xml)
        tree = ET.parse(xml_path)
        label_names = []
        for el in tree.getroot().iter():
            if el.tag.endswith("label") and "name" in el.attrib:
                label_names.append(el.attrib["name"])
        name_to_idx = {nm: i for i, nm in enumerate(names)}
        idx = []
        for ln in label_names:
            if ln not in name_to_idx:
                raise ValueError(f"{spec.key}: xml label {ln!r} not in ARFF attributes")
            idx.append(name_to_idx[ln])
        return np.array(sorted(idx), dtype=np.int64)
    elif spec.label_pos == "tail":
        return np.arange(n_att - spec.n_labels, n_att, dtype=np.int64)
    elif spec.label_pos == "head":
        return np.arange(0, spec.n_labels, dtype=np.int64)
    raise ValueError(f"Unknown label_pos {spec.label_pos}")


def _iter_data_rows(path, data_offset, n_att):
    
    with open(path, "r", encoding="latin-1") as fh:
        fh.seek(data_offset)
        for line in fh:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            row = np.zeros(n_att, dtype=np.float32)
            if s.startswith("{"):
                body = s[1:s.rindex("}")] if "}" in s else s[1:]
                if body.strip():
                    for tok in body.split(","):
                        tok = tok.strip()
                        if not tok:
                            continue
                        sp = tok.split()
                        idx = int(sp[0])
                        val = sp[1] if len(sp) > 1 else "1"
                        if val in ("?", ""):
                            continue
                        row[idx] = _cell(val)
            else:
                parts = s.split(",")
                if len(parts) != n_att:
                    parts = [p for p in parts]
                    if len(parts) != n_att:
                        raise ValueError(
                            f"Row has {len(parts)} fields, expected {n_att} in {path}")
                for j, p in enumerate(parts):
                    p = p.strip()
                    if p in ("?", ""):
                        continue
                    row[j] = _cell(p)
            yield row


def load(key: str):
    
    if key not in REGISTRY:
        raise KeyError(f"Unknown dataset {key!r}; known: {list(REGISTRY)}")
    spec = REGISTRY[key]
    path = os.path.join(DATASETS_ROOT, spec.arff)
    names, nominal, domains, data_off = _parse_arff_header(path)
    n_att = len(names)
    label_idx = _resolve_label_indices(spec, names, nominal)
    feat_mask = np.ones(n_att, dtype=bool)
    feat_mask[label_idx] = False
    
    for i in range(n_att):
        if feat_mask[i] and nominal[i] and domains[i] and \
                not all(_is_value_like(v) for v in domains[i]):
            feat_mask[i] = False
    feat_idx = np.where(feat_mask)[0]

    rows = list(_iter_data_rows(path, data_off, n_att))
    M = np.asarray(rows, dtype=np.float32)
    X = M[:, feat_idx]
    Y = (M[:, label_idx] > 0).astype(np.uint8)

    if X.shape[1] != spec.n_features:
        raise AssertionError(
            f"{key}: got {X.shape[1]} features, expected {spec.n_features}")
    if Y.shape[1] != spec.n_labels:
        raise AssertionError(
            f"{key}: got {Y.shape[1]} labels, expected {spec.n_labels}")
    return X, Y


def describe(key: str) -> dict:
    """Summary statistics of a dataset (loads it)."""
    X, Y = load(key)
    n = Y.shape[0]
    card = Y.sum(axis=1).mean()
    return {
        "key": key,
        "display": REGISTRY[key].display,
        "n": n,
        "dim": X.shape[1],
        "L": Y.shape[1],
        "LCard": float(card),
        "LDen": float(card / Y.shape[1]),
    }



def minmax_scale(X):
   
    X = np.asarray(X, dtype=np.float64)
    lo, hi = X.min(), X.max()
    return (X - lo) / (hi - lo) if hi > lo else X


def folds(key, n_folds=5, seed=1000, cap=4000):
    
    X, Y = load(key)
    X = minmax_scale(X)
    Y = Y.astype(np.float64)
    rng = np.random.default_rng(seed + 123)
    fold = np.empty(X.shape[0], dtype=np.int64)
    fold[rng.permutation(X.shape[0])] = np.arange(X.shape[0]) % n_folds
    out = []
    for f in range(n_folds):
        te = np.where(fold == f)[0]
        tr = np.where(fold != f)[0]
        if len(tr) > cap:
            tr = np.sort(np.random.default_rng(seed + f + 9).choice(tr, cap, replace=False))
        out.append((X[tr], Y[tr], X[te], Y[te]))
    return out


def standardize(Xtr):
   
    mu, sd = Xtr.mean(0), Xtr.std(0)
    keep = sd > 1e-8
    Z = np.zeros_like(Xtr)
    Z[:, keep] = (Xtr[:, keep] - mu[keep]) / sd[keep]
    return Z
