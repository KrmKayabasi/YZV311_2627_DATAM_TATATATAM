"""Evaluation metrics: AUC, AP, P@K, R@K, lift, segment AUC, prevalence adjustment, EM prior.

Prevalence-dependent metrics (AP, P@K, lift) on the 20%-positive train set overstate test
values. Pass `pi` to reweight negatives so the effective prevalence equals pi:
    w_neg = (n_pos / n_neg) * (1 - pi) / pi,   w_pos = 1.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _weights(y: np.ndarray, pi: float | None) -> np.ndarray:
    w = np.ones(len(y))
    if pi is not None:
        npos, nneg = y.sum(), len(y) - y.sum()
        w[y == 0] = npos / nneg * (1 - pi) / pi
    return w


def ap(y, s, pi=None) -> float:
    return float(average_precision_score(y, s, sample_weight=_weights(y, pi)))


def at_k(y, s, frac: float, pi=None) -> dict:
    """Precision, recall and lift in the top `frac` (by weighted population share)."""
    w = _weights(y, pi)
    o = np.argsort(-s, kind="stable")
    yw, ww = y[o], w[o]
    cw = np.cumsum(ww)
    top = cw <= frac * cw[-1]
    prec = (yw[top] * ww[top]).sum() / ww[top].sum()
    base = (y * w).sum() / w.sum()
    rec = (yw[top] * ww[top]).sum() / (y * w).sum()
    return {"precision": float(prec), "recall": float(rec), "lift": float(prec / base)}


def segment_auc(y, s, seg: np.ndarray) -> dict:
    return {str(v): float(roc_auc_score(y[seg == v], s[seg == v])) for v in np.unique(seg)
            if len(np.unique(y[seg == v])) == 2}


def em_prior(p_test: np.ndarray, train_prior: float = 0.2, tol: float = 1e-8, max_iter: int = 1000) -> float:
    """Saerens, Latinne & Decaestecker (2002). p_test = posteriors calibrated at train_prior."""
    p = np.clip(p_test, 1e-9, 1 - 1e-9)
    pi = train_prior
    for _ in range(max_iter):
        a = pi / train_prior * p
        b = (1 - pi) / (1 - train_prior) * (1 - p)
        new = float(np.mean(a / (a + b)))
        if abs(new - pi) < tol:
            break
        pi = new
    return new


def report(y, s, pi=None, seg=None) -> dict:
    out = {"auc": float(roc_auc_score(y, s)), "ap": ap(y, s), "ap_adj": ap(y, s, pi) if pi else None}
    for f in (0.05, 0.10):
        out[f"at{int(f*100)}"] = at_k(y, s, f)
        if pi:
            out[f"at{int(f*100)}_adj"] = at_k(y, s, f, pi)
    if seg is not None:
        out["segment_auc"] = segment_auc(y, s, seg)
    return out
