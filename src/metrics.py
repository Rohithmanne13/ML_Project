"""Evaluation metrics (PDF section 6).

Primary metric  : WAPE = sum|y - y_hat| / sum|y|          (pooled over all evaluated rows)
Decision metric : NSC  = sum[c_u * (y - q)+ + c_o * (q - y)+] / sum y

NSC is not defined in the problem-statement PDF (it ends at the heading).  We use
a stocking cost normalised exactly like WAPE, so that
c_u = c_o = 1 and q = y_hat gives NSC == WAPE (sanity check in tests/test_metrics.py).
  * (y - q)+ : units of demand we could not serve (lost sales)     -> cost c_u each
  * (q - y)+ : units stocked but not sold (waste / holding)       -> cost c_o each
Supporting KPIs: MAE, RMSE, bias, fill rate (share of demand served) and
overstock rate (unsold units per unit of demand).
"""
from __future__ import annotations

import numpy as np

from . import config as C


def _arr(x):
    return np.asarray(x, dtype=np.float64)


def wape(y, y_hat) -> float:
    y, y_hat = _arr(y), _arr(y_hat)
    return float(np.abs(y - y_hat).sum() / np.abs(y).sum())


def nsc(y, q, c_under: float = C.C_UNDER, c_over: float = C.C_OVER) -> float:
    y, q = _arr(y), _arr(q)
    under = np.clip(y - q, 0, None)
    over = np.clip(q - y, 0, None)
    return float((c_under * under + c_over * over).sum() / y.sum())


def bias(y, y_hat) -> float:
    """Relative bias: > 0 means over-forecasting."""
    y, y_hat = _arr(y), _arr(y_hat)
    return float((y_hat - y).sum() / y.sum())


def fill_rate(y, q) -> float:
    y, q = _arr(y), _arr(q)
    return float(np.minimum(y, q).sum() / y.sum())


def overstock_rate(y, q) -> float:
    y, q = _arr(y), _arr(q)
    return float(np.clip(q - y, 0, None).sum() / y.sum())


def forecast_metrics(y, y_hat) -> dict:
    y, y_hat = _arr(y), _arr(y_hat)
    e = y_hat - y
    return {
        "WAPE": wape(y, y_hat),
        "MAE": float(np.abs(e).mean()),
        "RMSE": float(np.sqrt((e ** 2).mean())),
        "Bias": bias(y, y_hat),
        "n_rows": int(len(y)),
    }


def stocking_metrics(y, q, c_under: float = C.C_UNDER, c_over: float = C.C_OVER) -> dict:
    return {
        "NSC": nsc(y, q, c_under, c_over),
        "fill_rate": fill_rate(y, q),
        "overstock_rate": overstock_rate(y, q),
        "lost_sales_rate": 1 - fill_rate(y, q),
    }
