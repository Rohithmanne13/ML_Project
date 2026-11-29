"""Unit tests for the metrics and stocking policies (toy examples worked by hand)."""
import numpy as np

from src.metrics import fill_rate, nsc, overstock_rate, wape
from src.policies import fit_multiplier
from src.protocol import compute_protocol


def test_wape_hand_example():
    y = np.array([10, 0, 5, 5])
    yh = np.array([8, 1, 5, 9])
    # |e| = 2 + 1 + 0 + 4 = 7 ; sum y = 20
    assert abs(wape(y, yh) - 7 / 20) < 1e-12


def test_nsc_equals_wape_for_symmetric_costs():
    rng = np.random.default_rng(0)
    y = rng.gamma(2, 10, 1000)
    yh = y * rng.uniform(0.5, 1.5, 1000)
    assert abs(nsc(y, yh, 1, 1) - wape(y, yh)) < 1e-12


def test_nsc_hand_example():
    y = np.array([10.0, 10.0])
    q = np.array([7.0, 12.0])           # 3 short, 2 over
    # (2*3 + 1*2) / 20 = 0.4
    assert abs(nsc(y, q, 2, 1) - 0.4) < 1e-12
    assert abs(fill_rate(y, q) - 17 / 20) < 1e-12
    assert abs(overstock_rate(y, q) - 2 / 20) < 1e-12


def test_multiplier_is_optimal():
    rng = np.random.default_rng(1)
    y = rng.gamma(2, 10, 5000)
    yh = y * rng.lognormal(0, 0.4, 5000)
    for cu, co in [(1, 1), (2, 1), (3, 1), (1, 2)]:
        m = fit_multiplier(y, yh, cu, co)
        best = nsc(y, m * yh, cu, co)
        for alt in np.linspace(0.3, 3, 271):
            assert best <= nsc(y, alt * yh, cu, co) + 1e-9


def test_n_test_rule():
    import pandas as pd
    df = pd.DataFrame({"timestamp": pd.date_range("2020-08-01", "2024-06-02")})
    p = compute_protocol(df)
    assert p.D == 1402 and p.n_test == 140
    assert p.test_start == "2024-01-15" and p.val_start == "2023-08-28"
