"""Memory-friendly loading of model matrices for each split.

Splits (time-based only, PDF s.4):
  train  : date <  val_start                         (model fitting during tuning)
  val    : val_start <= date < test_start            (tuning / early stopping / policy fitting)
  dev    : date <  test_start                        (final refit = train + val)
  test   : test_start <= date <= last date           (used once, by src/final.py)
  future : the 14 days after the data ends           (operational stocking plan, no labels)

`eval` marks the evaluated rows: valid target AND the series has >= 1 valid
observation before the window (test: before test_start; val: before val_start).
"""
from __future__ import annotations

import os

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")   # return freed buffers to the OS

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from . import config as C
from .features import FEATURE_FILE, feature_list, load_groups
from .protocol import load_protocol

META_COLS = ["sid", C.SERIES_ID, C.DATE, "y", "warehouse", "L1", "L2", "name",
             "availability_t", "is_future", "scale"]


def all_features() -> list[str]:
    return feature_list(load_groups())


def _filters(split: str):
    p = load_protocol()
    vs, ts = pd.Timestamp(p.val_start), pd.Timestamp(p.test_start)
    last = pd.Timestamp(p.last_date)
    return {
        "train": [(C.DATE, "<", vs)],
        "val": [(C.DATE, ">=", vs), (C.DATE, "<", ts)],
        "dev": [(C.DATE, "<", ts)],
        "test": [(C.DATE, ">=", ts), (C.DATE, "<=", last)],
        "future": [(C.DATE, ">", last)],
    }[split]


def _date_mask(dates: np.ndarray, split: str) -> np.ndarray:
    m = np.ones(len(dates), bool)
    for _, op, v in _filters(split):
        v = np.datetime64(pd.Timestamp(v).to_datetime64(), dates.dtype.str[-3:-1] or "ns")
        m &= {"<": dates < v, "<=": dates <= v, ">": dates > v, ">=": dates >= v}[op]
    return m


def split_size(split: str, path=FEATURE_FILE) -> int:
    """Number of rows in a split (used to draw a subsample before loading it)."""
    pf = pq.ParquetFile(path, pre_buffer=False)
    return int(_date_mask(pf.read(columns=[C.DATE], use_threads=False)[C.DATE].to_numpy(), split).sum())


def load_split(split: str, feats: list[str] | None = None, path=FEATURE_FILE,
               meta: list[str] | None = None, order: str = "C",
               batch_rows: int = 262_144, rows: np.ndarray | None = None,
               attempts: int = 8) -> tuple[np.ndarray, pd.DataFrame]:
    """_load_split with retries: reading the large parquet file through the Windows-drive bridge of WSL
    occasionally fails with ENOMEM ("Cannot allocate memory") while another process reads it too."""
    import time
    for i in range(attempts):
        try:
            return _load_split(split, feats, path, meta, order, batch_rows, rows)
        except OSError as e:
            if "Cannot allocate memory" not in str(e) or i == attempts - 1:
                raise
            print(f"load_split({split}): transient read error ({e}); retry {i + 1} in {30 * (i + 1)}s", flush=True)
            pa.default_memory_pool().release_unused()
            time.sleep(30 * (i + 1))


def _load_split(split: str, feats: list[str] | None = None, path=FEATURE_FILE,
                meta: list[str] | None = None, order: str = "C",
                batch_rows: int = 262_144, rows: np.ndarray | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """Return (X float32 [n_rows, n_feats], meta DataFrame).

    The parquet file is STREAMED in batches straight into a pre-allocated matrix, so peak memory
    is the matrix plus one small batch (reading the whole table at once needed ~3x the matrix).
    Row-major ("C") by default: XGBoost would otherwise copy the whole matrix.
    `rows` (sorted positions within the split, e.g. from subsample_index) loads only those rows:
    the result is identical to loading the whole split and indexing it, at a fraction of the memory."""
    feats = feats if feats is not None else all_features()
    meta = meta or META_COLS
    pf = pq.ParquetFile(path, pre_buffer=False)
    names = pf.schema_arrow.names
    meta = [c for c in meta if c in names]
    dates = pf.read(columns=[C.DATE], use_threads=False)[C.DATE].to_numpy()
    mask = _date_mask(dates, split)
    del dates
    if rows is not None:
        rows = np.asarray(rows)
        assert rows.ndim == 1 and np.all(np.diff(rows) > 0), "rows must be sorted and unique"
        pos_all = np.flatnonzero(mask)
        mask = np.zeros_like(mask)
        mask[pos_all[rows]] = True
    n = int(mask.sum())
    X = np.empty((n, len(feats)), dtype=np.float32, order=order)
    metas, pos, start = [], 0, 0
    cols = list(dict.fromkeys(meta + feats))
    for batch in pf.iter_batches(batch_size=batch_rows, columns=cols, use_threads=False):
        k = batch.num_rows
        bm = mask[start:start + k]
        start += k
        if not bm.any():
            continue
        sub = batch.filter(pa.array(bm))
        m = sub.num_rows
        for j, f in enumerate(feats):
            col = sub.column(f)
            X[pos:pos + m, j] = (pc.fill_null(col, np.nan) if col.null_count else col).to_numpy(zero_copy_only=False)
        metas.append(sub.select(meta))
        pos += m
        del batch, sub
    assert pos == n, (pos, n)
    md = pa.Table.from_batches(metas).to_pandas(strings_to_categorical=True)
    del metas
    pa.default_memory_pool().release_unused()
    md[C.DATE] = pd.to_datetime(md[C.DATE])
    md["eval"] = _eval_mask(md, split)
    return X, md


def _eval_mask(md: pd.DataFrame, split: str) -> np.ndarray:
    if split not in ("val", "test"):
        return np.ones(len(md), bool)
    p = load_protocol()
    cutoff = pd.Timestamp(p.val_start if split == "val" else p.test_start)
    # series with >= 1 valid observation before the window start
    tbl = pq.read_table(FEATURE_FILE, pre_buffer=False, columns=["sid"], filters=[(C.DATE, "<", cutoff)])
    seen = np.unique(tbl["sid"].to_numpy())
    return md["sid"].isin(seen).to_numpy() & md["y"].notna().to_numpy()


def subsample_index(n: int, size: int | None, seed: int = C.SEED) -> np.ndarray:
    if size is None or size >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size, replace=False))
