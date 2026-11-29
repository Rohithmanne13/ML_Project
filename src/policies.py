"""Stocking policies: how many units q to stock, given a forecast y_hat.

P0  q = y_hat                 "stock what you expect to sell"; ALWAYS reported (PDF s.2)
P1  q = m * y_hat             one safety margin m, chosen on the VALIDATION window by
                              minimising the validation stocking cost NSC(m)
P1s q = m_L1 * y_hat          one safety margin per L1 category (also chosen on validation)

Choosing m is a one-parameter cost-function minimisation.  On the validation rows
    NSC(m) = sum_i [ c_u * (y_i - m*y_hat_i)+  +  c_o * (m*y_hat_i - y_i)+ ] / sum_i y_i
is piecewise linear and convex in m.  Its derivative is
    dNSC/dm  proportional to  sum_i y_hat_i * [ c_o * 1(m*y_hat_i > y_i) - c_u * 1(m*y_hat_i < y_i) ],
which goes from negative to positive as m grows; the minimum is where it changes sign, i.e. where
the y_hat-weighted share of rows with y_i / y_hat_i < m reaches c_u / (c_u + c_o).
`fit_multiplier` finds that point exactly (sorting the ratios y_i / y_hat_i); the unit test
tests/test_metrics.py confirms it equals a brute-force grid search over m.
"""
from __future__ import annotations

import numpy as np


def _sign_change_point(values: np.ndarray, weights: np.ndarray, share: float) -> float:
    """Smallest value v such that the weighted share of values <= v reaches `share`."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    return float(v[np.searchsorted(cw, share * cw[-1])])


def fit_multiplier(y: np.ndarray, y_hat: np.ndarray, c_under: float, c_over: float) -> float:
    """Safety margin m that minimises NSC(m) on the given (validation) rows."""
    y, y_hat = np.asarray(y, float), np.asarray(y_hat, float)
    ok = y_hat > 1e-9                       # rows with y_hat = 0 do not depend on m
    return _sign_change_point(y[ok] / y_hat[ok], y_hat[ok], c_under / (c_under + c_over))


def fit_segment_multipliers(y, y_hat, segments, c_under, c_over, min_rows: int = 500) -> dict:
    y, y_hat, segments = np.asarray(y, float), np.asarray(y_hat, float), np.asarray(segments)
    out = {"__global__": fit_multiplier(y, y_hat, c_under, c_over)}
    for s in np.unique(segments):
        m = segments == s
        if m.sum() >= min_rows:
            out[str(s)] = fit_multiplier(y[m], y_hat[m], c_under, c_over)
    return out


def apply_segment_multipliers(y_hat, segments, mult: dict) -> np.ndarray:
    segments = np.asarray(segments).astype(str)
    m = np.array([mult.get(s, mult["__global__"]) for s in segments])
    return np.clip(np.asarray(y_hat, float) * m, 0, None)


def q_from_multiplier(y_hat, m: float) -> np.ndarray:
    return np.clip(np.asarray(y_hat, float) * m, 0, None)
