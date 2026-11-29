"""Add ablation rows computed on another machine (same code and library versions, results identical
bit for bit) to results/ablation.csv; rows already present (same configuration and model) are kept.

Run:  python -m analyses.merge_ablation <other ablation.csv>
"""
import sys

import pandas as pd

from src import config as C
from src.tune import _locked

OUT = C.RESULTS / "ablation.csv"


def main(path: str) -> None:
    other = pd.read_csv(path)
    with _locked():
        cur = pd.read_csv(OUT) if OUT.exists() else other.iloc[:0]
        have = set(zip(cur["config"], cur["model"]))
        add = other[[(c, m) not in have for c, m in zip(other["config"], other["model"])]]
        out = pd.concat([cur, add], ignore_index=True)
        out.to_csv(OUT, index=False)
    print(f"added {len(add)} rows from {path}; {len(out)} rows, {out['config'].nunique()} configurations, "
          f"{out['model'].nunique()} models")


if __name__ == "__main__":
    main(sys.argv[1])
