"""Design decision on VALIDATION data: which target transform / loss function to use.

XGBoost (same features) is trained on the 400k-row training sample with five target / loss
combinations -- squared loss (the course's main loss) and the alternative absolute (L1)
loss -- and early-stopped on validation WAPE computed on the original unit scale for every
option, so they are comparable.  The test window is not touched.

  raw : predict units sold y
  log : predict log(1 + y), back-transform with exp(.) - 1
  z   : predict y / scale (scale = the series' recent level known at t-14), sample weight = scale

Run:  python -m src.target_experiment
"""
from __future__ import annotations

import json
import time

import numpy as np
import xgboost as xgb

from . import config as C
from .dataset import all_features, load_split, split_size, subsample_index
from .metrics import wape
from .models import Target

OPTIONS = [("raw", "reg:squarederror"), ("raw", "reg:absoluteerror"), ("log", "reg:squarederror"),
           ("z", "reg:squarederror"), ("z", "reg:absoluteerror")]
LOSS_NAME = {"reg:squarederror": "squared (L2)", "reg:absoluteerror": "absolute (L1)"}


def main():
    feats = all_features()
    Xtr, mtr = load_split("train", feats, rows=subsample_index(split_size("train"), C.TRAIN_SAMPLE))
    Xva, mva = load_split("val", feats)
    ev = mva["eval"].to_numpy()
    Xva, mva = Xva[ev], mva[ev].reset_index(drop=True)
    ytr, str_ = mtr["y"].to_numpy(np.float64), mtr["scale"].to_numpy(np.float64)
    yva, sva = mva["y"].to_numpy(np.float64), mva["scale"].to_numpy(np.float64)
    rows = []
    for kind, obj in OPTIONS:
        T = Target(kind)
        t, w = T.fwd(ytr, str_)
        tv, wv = T.fwd(yva, sva)

        def val_wape(y_true, y_pred, sample_weight=None, T=T):   # WAPE in units, for early stopping
            return wape(yva, T.inv(y_pred, sva))

        import src.models as M
        dev = M.use_gpu_for_xgboost()
        m = xgb.XGBRegressor(objective=obj, learning_rate=0.1, max_depth=8, reg_lambda=1.0, n_estimators=2000,
                             tree_method="hist", n_jobs=2 if dev == "cuda" else C.N_JOBS, random_state=C.SEED,
                             device=dev,
                             eval_metric=val_wape, early_stopping_rounds=100)
        t0 = time.time()
        m.fit(Xtr, t, sample_weight=w, eval_set=[(Xva, tv)], sample_weight_eval_set=[wv], verbose=False)
        k = int(m.best_iteration) + 1
        pred = T.inv(m.predict(Xva, iteration_range=(0, k)), sva)
        r = {"target": kind, "loss": LOSS_NAME[obj], "val_WAPE": wape(yva, pred),
             "val_bias": float((pred - yva).sum() / yva.sum()), "best_iteration": k,
             "seconds": round(time.time() - t0, 1)}
        print(r, flush=True)
        rows.append(r)
        del m
    best = min(rows, key=lambda r: r["val_WAPE"])
    out = {"options": rows, "chosen": best,
           "note": "XGBoost on the 400k-row training sample, learning rate 0.1, max_depth 8, early stopping on "
                    "validation WAPE (all evaluated validation rows); test untouched"}
    (C.RESULTS / "target_experiment.json").write_text(json.dumps(out, indent=2))
    print("chosen:", best)


if __name__ == "__main__":
    main()
