"""All models behind one interface + the target transform.

Only methods taught in the course are used (lecture numbers in brackets):
  linear regression / least squares (L2-L5), Ridge = L2-regularised least squares (L7),
  LASSO = L1-regularised least squares (L8), PCA (L17-18) + linear regression,
  Decision Tree regression (L13-15), Random Forest with out-of-bag estimate (L14),
  boosting: AdaBoost, Gradient Boosting, XGBoost (L15-16).

Target transform (chosen on validation by src/target_experiment.py):
  raw  : the model predicts units sold y directly;
  z    : the model predicts z = y / scale, where scale = recent level of the series known at
         decision time (28-day mean up to t-14, with fallbacks; see features.py), with sample
         weight = scale (as AdaBoost weights samples) so that large series still count more.
  y_hat = max(prediction, 0) (raw)   or   max(z_hat, 0) * scale (z).

Every model exposes  fit(X, y, scale, Xv=None, yv=None, sv=None)  and  predict(X, scale).
Missing values: Decision Tree / Random Forest / XGBoost handle NaN natively; AdaBoost and
Gradient Boosting do not, so they get the constant -1 (nothing is estimated from data);
linear / PCA models use a median imputer + missing indicators fitted on training rows only.
"""
from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .metrics import wape


# =========================================================================== target transform
class Target:
    def __init__(self, kind: str = "raw"):
        self.kind = kind

    def fwd(self, y, scale):
        if self.kind == "z":
            return y / scale, scale
        if self.kind == "log":
            return np.log1p(y), np.ones_like(y)
        return y, np.ones_like(y)                      # raw

    def inv(self, pred, scale):
        pred = np.asarray(pred, dtype=np.float64)
        if self.kind == "z":
            return np.clip(pred, 0, None) * scale
        if self.kind == "log":
            return np.clip(np.expm1(pred), 0, None)
        return np.clip(pred, 0, None)


# =========================================================================== base class
@dataclass
class BaseModel:
    name: str
    params: dict = field(default_factory=dict)
    target: str = "raw"
    fit_seconds: float = 0.0
    best_iteration: int | None = None
    val_curve: list | None = None

    def __post_init__(self):
        self.T = Target(self.target)

    # ---- public API
    def fit(self, X, y, scale, Xv=None, yv=None, sv=None):
        t, w = self.T.fwd(y, scale)
        if Xv is not None:
            tv, wv = self.T.fwd(yv, sv)
        else:
            tv = wv = None
        t0 = time.perf_counter()
        self._fit(X, t, w, Xv, tv, wv, yv, sv)
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, X, scale):
        return self.T.inv(self._predict(X), scale)

    def size_bytes(self) -> int:
        return len(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL))

    def complexity(self) -> dict:
        return {}

    # ---- to implement
    def _fit(self, X, t, w, Xv, tv, wv, yv, sv):
        raise NotImplementedError

    def _predict(self, X):
        raise NotImplementedError


def _tree_stats(trees) -> dict:
    nodes = sum(t.tree_.node_count for t in trees)
    leaves = sum(t.get_n_leaves() for t in trees)
    depth = max(t.tree_.max_depth for t in trees)
    return {"n_trees": len(trees), "n_nodes": int(nodes), "n_leaves": int(leaves), "max_depth": int(depth)}


# =========================================================================== baselines
class NaiveLag14(BaseModel):
    """y_hat(t) = sales on day t-14 (same weekday two weeks earlier), with fallbacks."""
    feature_order = ["lag_14", "last_obs", "l3wh_rmean_28"]

    def fit(self, X, y, scale, *a, **k):
        return self

    def predict(self, X, scale):
        out = np.full(X.shape[0], np.nan)
        for j in range(X.shape[1]):
            out = np.where(np.isnan(out), X[:, j], out)
        return np.nan_to_num(out, nan=0.0).clip(0)


class SeasonalMean(NaiveLag14):
    """y_hat(t) = mean of sales on the same weekday 2,3,4,5,6 weeks earlier, with fallbacks."""
    feature_order = ["swd_mean_5", "rmean_28", "last_obs", "l3wh_rmean_28"]


# =========================================================================== linear / PCA
class LinearPrep:
    """Data matrix for the linear models: log1p for heavy-tailed non-negative columns, median
    imputation + missing indicators, one-hot vectors for warehouse / L1, standardisation
    (centring + unit variance).  Fitted on training rows only."""

    def __init__(self, feats: list[str]):
        self.feats = feats

    def fit(self, X):
        from sklearn.preprocessing import StandardScaler
        f = self.feats
        self.onehot = {c: f.index(c) for c in ("wh_code", "l1_code") if c in f}
        drop = {"wh_code", "l1_code", "l2_code", "l3_code", "l4_code", "prefix_code", "product_code"}
        self.num_idx = [i for i, c in enumerate(f) if c not in drop]
        Xn = X[:, self.num_idx].astype(np.float64)
        mn = np.nanmin(Xn, axis=0)
        q99 = np.nanpercentile(Xn, 99, axis=0)
        self.log_cols = np.where((mn >= 0) & (q99 > 50))[0]
        Xn[:, self.log_cols] = np.log1p(Xn[:, self.log_cols])
        self.median = np.nan_to_num(np.nanmedian(Xn, axis=0))
        self.ind_cols = np.where(np.isnan(Xn).any(axis=0))[0]
        self.cats = {c: np.unique(X[:, j]) for c, j in self.onehot.items()}
        self.scaler = StandardScaler().fit(self._num(Xn))
        return self

    def _num(self, Xn):
        miss = np.isnan(Xn[:, self.ind_cols]).astype(np.float64)
        Xn = np.where(np.isnan(Xn), self.median, Xn)
        Xn = np.clip(Xn, -1e6, 1e6)
        return np.hstack([Xn, miss])

    def names(self) -> list[str]:
        num = [self.feats[i] for i in self.num_idx]
        return (num + [f"missing({num[i]})" for i in self.ind_cols]
                + [f"{c}={int(v)}" for c in self.onehot for v in self.cats[c]])

    def transform(self, X):
        Xn = X[:, self.num_idx].astype(np.float64)
        Xn[:, self.log_cols] = np.log1p(np.clip(Xn[:, self.log_cols], 0, None))
        Z = self.scaler.transform(self._num(Xn))
        oh = [(X[:, j][:, None] == self.cats[c][None, :]).astype(np.float64) for c, j in self.onehot.items()]
        return np.hstack([Z] + oh)


class LinearModel(BaseModel):
    """Ordinary least squares (closed-form least-squares solution) on all prepared features."""
    estimator = "ols"

    def _make(self):
        from sklearn.linear_model import Lasso, LinearRegression, Ridge
        a = self.params.get("alpha", 1.0)
        return {"ols": LinearRegression(), "ridge": Ridge(alpha=a),
                "lasso": Lasso(alpha=a, max_iter=2000, tol=1e-3, random_state=C.SEED)}[self.estimator]

    def _fit(self, X, t, w, *a):
        self.prep = LinearPrep(self.params["feats"]).fit(X)
        Z = self.prep.transform(X)
        self.est = self._make().fit(Z, t, sample_weight=w)

    def _predict(self, X):
        return self.est.predict(self.prep.transform(X))

    def complexity(self):
        nz = int((np.abs(self.est.coef_) > 1e-12).sum())
        return {"n_params": int(self.est.coef_.size + 1), "n_nonzero_coef": nz}


class RidgeModel(LinearModel):
    """Ridge regression: least squares + alpha * ||w||_2^2 (L2-regularised least squares)."""
    estimator = "ridge"


class LassoModel(LinearModel):
    """LASSO: least squares + alpha * ||w||_1 -> sparse weights = built-in feature selection."""
    estimator = "lasso"


class PCARegression(BaseModel):
    """Principal Component Regression: centre/standardise -> PCA(k) -> least squares.

    PCA = eigenvectors of the covariance matrix of the centred data (computed through the SVD
    of the data matrix); it is unsupervised (never sees the target).  k is chosen on validation."""

    def _fit(self, X, t, w, *a):
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LinearRegression
        self.prep = LinearPrep(self.params["feats"]).fit(X)
        Z = self.prep.transform(X)
        self.pca = PCA(n_components=self.params["n_components"], random_state=C.SEED, svd_solver="full")
        P = self.pca.fit_transform(Z)
        self.est = LinearRegression().fit(P, t, sample_weight=w)

    def _predict(self, X):
        return self.est.predict(self.pca.transform(self.prep.transform(X)))

    def complexity(self):
        k = self.pca.n_components_
        return {"n_components": int(k), "explained_variance": float(self.pca.explained_variance_ratio_.sum()),
                "n_params": int(self.pca.components_.size + k + 1)}


# =========================================================================== trees
class DecisionTree(BaseModel):
    """CART regression tree: each split minimises the squared error (variance) of the children."""

    def _fit(self, X, t, w, *a):
        from sklearn.tree import DecisionTreeRegressor
        self.est = DecisionTreeRegressor(random_state=C.SEED, **self.params).fit(X, t, sample_weight=w)

    def _predict(self, X):
        return self.est.predict(X)

    def complexity(self):
        return _tree_stats([self.est])


class RandomForest(BaseModel):
    """Random Forest: bagging (bootstrap samples of max_samples rows) + random feature selection
    (max_features) at every split; predictions are averaged.  With oob_score=True the
    out-of-bag rows of each tree give the out-of-bag error estimate."""
    oob_wape: float | None = None

    def _fit(self, X, t, w, *a):
        from sklearn.ensemble import RandomForestRegressor
        p = dict(self.params)
        self.est = RandomForestRegressor(random_state=C.SEED, n_jobs=C.N_JOBS, bootstrap=True, **p)
        self.est.fit(X, t, sample_weight=w)
        if p.get("oob_score"):
            oob = self.est.oob_prediction_
            ok = np.isfinite(oob)
            scale = w if self.target == "z" else np.ones_like(t)
            y = self.T.inv(t, scale)[ok]
            self.oob_wape = wape(y, self.T.inv(oob, scale)[ok])
            self.est.oob_prediction_ = None            # free memory before pickling

    def _predict(self, X):
        return self.est.predict(X)

    def complexity(self):
        d = _tree_stats(self.est.estimators_)
        if self.oob_wape is not None:
            d["oob_WAPE"] = self.oob_wape
        return d


def _sentinel(X):
    """Missing value -> constant -1 (AdaBoost / Gradient Boosting in sklearn need complete data).
    An array that is already complete is returned as is (no copy)."""
    return np.where(np.isnan(X), np.float32(-1.0), X) if np.isnan(X).any() else X


class _Staged(BaseModel):
    """Boosting in sklearn: the number of boosting stages is chosen on the validation window
    (early stopping using validation error)."""
    val_pred_best = None

    def _stages(self, Xv_ready):
        raise NotImplementedError

    def _select(self, Xv_ready, yv, sv):
        best, curve = np.inf, []
        for i, p in self._stages(Xv_ready):
            s = wape(yv, self.T.inv(p, sv))
            curve.append((i, s))
            if s < best:
                best, self.best_iteration, self.val_pred_best = s, i, p
        self.val_curve = curve


class AdaBoost(_Staged):
    """AdaBoost (regression version, AdaBoost.R2): start with equal sample weights; after each
    weak learner (a shallow tree) increase the weights of the rows it got most wrong; each learner
    gets an importance from its error (log of (1 - error) / error); predict with the
    importance-weighted median of the learners."""

    def _fit(self, X, t, w, Xv, tv, wv, yv, sv):
        from sklearn.ensemble import AdaBoostRegressor
        from sklearn.tree import DecisionTreeRegressor
        p = {k: v for k, v in self.params.items() if not k.startswith("_")}
        depth = p.pop("max_depth")
        n = p.pop("n_estimators")
        if self.best_iteration:
            n = self.best_iteration
        self.est = AdaBoostRegressor(DecisionTreeRegressor(max_depth=depth, random_state=C.SEED),
                                     n_estimators=n, random_state=C.SEED, **p)
        self.est.fit(_sentinel(X), t, sample_weight=w)
        if Xv is not None and self.best_iteration is None:
            self._select(_sentinel(Xv), yv, sv)

    def _median(self, X, k, chunk=100_000):
        """Importance-weighted median of the first k learners, computed in row blocks (each row is
        independent, so the result is identical; the k x n prediction matrix stays small)."""
        return np.concatenate([self.est._get_median_predict(X[i:i + chunk], limit=k)
                               for i in range(0, X.shape[0], chunk)])

    def _stages(self, Xv):
        n = len(self.est.estimators_)
        every = self.params.get("_eval_every", 10)
        for k in sorted(set(list(range(every, n + 1, every)) + [n])):
            yield k, self._median(Xv, k)

    def _predict(self, X):
        k = min(self.best_iteration or len(self.est.estimators_), len(self.est.estimators_))
        return self._median(_sentinel(X), k)

    def complexity(self):
        k = min(self.best_iteration or len(self.est.estimators_), len(self.est.estimators_))
        return _tree_stats(self.est.estimators_[:k])


class GradientBoosting(_Staged):
    """Gradient Boosting: start from the mean, then each tree is trained on the pseudo-residuals
    (negative gradient of the loss; for squared loss = the residuals y - F(x)) and added with a
    learning rate: F_m(x) = F_{m-1}(x) + learning_rate * tree_m(x)."""

    def _fit(self, X, t, w, Xv, tv, wv, yv, sv):
        from sklearn.ensemble import GradientBoostingRegressor
        p = {k: v for k, v in self.params.items() if not k.startswith("_")}
        if self.best_iteration:
            p["n_estimators"] = self.best_iteration
        self.est = GradientBoostingRegressor(random_state=C.SEED, **p)
        self.est.fit(_sentinel(X), t, sample_weight=w)
        if Xv is not None and self.best_iteration is None:
            self._select(_sentinel(Xv), yv, sv)

    def _stages(self, Xv):
        n = self.est.n_estimators_
        every = self.params.get("_eval_every", 10)
        for i, p in enumerate(self.est.staged_predict(Xv), start=1):
            if i % every == 0 or i == n:
                yield i, p

    def _predict(self, X):
        Xs = _sentinel(X)
        k = self.best_iteration
        if k and k < self.est.n_estimators_:
            for i, p in enumerate(self.est.staged_predict(Xs), start=1):
                if i == k:
                    return p
        return self.est.predict(Xs)

    def complexity(self):
        k = min(self.best_iteration or self.est.n_estimators_, self.est.n_estimators_)
        return _tree_stats([e[0] for e in self.est.estimators_[:k]])


XGB_DEVICE = "cpu"      # "cuda" only after use_gpu_for_xgboost(): tuning and ablation fits, never timings


def use_gpu_for_xgboost() -> str:
    """Run XGBoost's tuning / ablation fits on the GPU when one is available (same algorithm, it only
    computes faster).  Every timing reported in Analysis C is measured on the CPU (the default here)."""
    global XGB_DEVICE
    forced = os.environ.get("ROHLIK_XGB_DEVICE")
    if forced:
        XGB_DEVICE = forced
        return XGB_DEVICE
    try:
        import xgboost as xgb
        if xgb.build_info().get("USE_CUDA"):
            xgb.XGBRegressor(tree_method="hist", device="cuda", n_estimators=1).fit(
                np.zeros((4, 1), np.float32), np.arange(4.0))
            XGB_DEVICE = "cuda"
    except Exception:
        XGB_DEVICE = "cpu"
    return XGB_DEVICE


class XGBoost(BaseModel):
    """XGBoost (Extreme Gradient Boosting): gradient boosting of trees with an L2 (reg_lambda) /
    L1 (reg_alpha) penalty on the leaf weights, a learning rate, and early stopping on the
    validation error."""

    def _fit(self, X, t, w, Xv, tv, wv, yv, sv):
        import xgboost as xgb
        p = dict(self.params)
        if self.best_iteration:
            p["n_estimators"] = self.best_iteration
            p.pop("early_stopping_rounds", None)
        p.setdefault("n_jobs", C.N_JOBS)
        if XGB_DEVICE == "cuda":
            p["device"], p["n_jobs"] = "cuda", 2
        self.device = p.get("device", "cpu")
        self.est = xgb.XGBRegressor(tree_method="hist", random_state=C.SEED, eval_metric="mae", **p)
        if Xv is not None and not self.best_iteration:
            self.est.fit(X, t, sample_weight=w, eval_set=[(Xv, tv)], sample_weight_eval_set=[wv], verbose=False)
            self.best_iteration = int(self.est.best_iteration) + 1
            self.val_curve = list(enumerate(self.est.evals_result()["validation_0"]["mae"], start=1))[::25]
        else:
            self.est.fit(X, t, sample_weight=w, verbose=False)

    def _predict(self, X):
        k = self.best_iteration
        return self.est.predict(X, iteration_range=(0, k) if k else (0, 0))

    def complexity(self):
        df = self.est.get_booster().trees_to_dataframe()
        k = self.best_iteration or df["Tree"].nunique()
        df = df[df["Tree"] < k]
        return {"n_trees": int(k), "n_nodes": int(len(df)), "n_leaves": int((df["Feature"] == "Leaf").sum()),
                "max_depth": int(self.est.get_params()["max_depth"])}


MODEL_CLASSES = {
    "Naive (lag 14)": NaiveLag14,
    "Seasonal mean (same weekday)": SeasonalMean,
    "Linear regression (no PCA)": LinearModel,
    "Ridge regression": RidgeModel,
    "LASSO regression": LassoModel,
    "PCA + Linear regression": PCARegression,
    "Decision Tree": DecisionTree,
    "Random Forest": RandomForest,
    "AdaBoost": AdaBoost,
    "Gradient Boosting": GradientBoosting,
    "XGBoost": XGBoost,
}
LINEAR_MODELS = ("Linear regression (no PCA)", "Ridge regression", "LASSO regression", "PCA + Linear regression")
BASELINES = ("Naive (lag 14)", "Seasonal mean (same weekday)")
