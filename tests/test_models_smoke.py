"""Smoke test: every model wrapper fits, selects iterations on validation, predicts,
reports complexity and size -- on a tiny slice of the real data, for both targets."""
import numpy as np

from src.dataset import all_features, load_split
from src.metrics import wape
from src.models import LINEAR_MODELS, MODEL_CLASSES

TINY = {
    "Linear regression (no PCA)": {},
    "Ridge regression": {"alpha": 10.0},
    "LASSO regression": {"alpha": 1e-3},
    "PCA + Linear regression": {"n_components": 5},
    "Decision Tree": {"max_depth": 6, "min_samples_split": 100},
    "Random Forest": {"n_estimators": 10, "max_samples": 0.5, "max_features": 0.33, "min_samples_split": 40,
                      "oob_score": True},
    "AdaBoost": {"max_depth": 4, "n_estimators": 12, "learning_rate": 0.5, "loss": "linear", "_eval_every": 4},
    "Gradient Boosting": {"n_estimators": 12, "learning_rate": 0.1, "max_depth": 3, "max_features": 0.5,
                          "loss": "squared_error", "_eval_every": 4},
    "XGBoost": {"n_estimators": 30, "learning_rate": 0.1, "max_depth": 4, "reg_lambda": 1.0,
                "objective": "reg:squarederror", "early_stopping_rounds": 5},
}


def test_every_model_runs():
    feats = all_features()
    X, m = load_split("val", feats)
    rng = np.random.default_rng(0)
    i = rng.choice(len(m), 8000, replace=False)
    tr, va = i[:5000], i[5000:]
    y, s = m["y"].to_numpy(float), m["scale"].to_numpy(float)
    for name, params in TINY.items():
        for target in ("raw", "z"):
            p = dict(params)
            if name in LINEAR_MODELS:
                p["feats"] = feats
            mdl = MODEL_CLASSES[name](name=name, params=p, target=target)
            mdl.fit(X[tr], y[tr], s[tr], X[va], y[va], s[va])
            pred = mdl.predict(X[va], s[va])
            assert pred.shape == (len(va),) and np.isfinite(pred).all() and (pred >= 0).all(), name
            assert wape(y[va], pred) < 2, (name, target)
            mdl.complexity(); mdl.size_bytes()
            if mdl.best_iteration:                    # refit with the selected length (src/final.py)
                m2 = MODEL_CLASSES[name](name=name, params=p, target=target)
                m2.best_iteration = mdl.best_iteration
                m2.fit(X[tr], y[tr], s[tr])
                m2.predict(X[va], s[va]); m2.complexity()
    rf = MODEL_CLASSES["Random Forest"](name="rf", params=TINY["Random Forest"], target="raw")
    rf.fit(X[tr], y[tr], s[tr])
    assert rf.complexity()["oob_WAPE"] > 0
    for nm in ("Naive (lag 14)", "Seasonal mean (same weekday)"):
        b = MODEL_CLASSES[nm](name=nm)
        cols = [feats.index(f) for f in b.feature_order]
        assert np.isfinite(b.predict(X[va][:, cols], s[va])).all()
