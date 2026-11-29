"""Central configuration for the Rohlik stock-planning project.

Every script imports its paths and constants from here, so the protocol
(14-day rule, test window, cost parameters) is defined in exactly one place.
"""
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

for _p in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- dataset
DATASET_PAGE = "https://huggingface.co/datasets/autogluon/fev_datasets"
DATASET_CONFIG = "rohlik_sales_1D"  # daily config (the PDF forbids 1W / 1M)
DATASET_URL = (
    "https://huggingface.co/datasets/autogluon/fev_datasets/resolve/main/"
    "rohlik_sales/1D/train-00000-of-00001.parquet"
)
RAW_FILE = DATA_RAW / "rohlik_sales_1D.parquet"

TARGET = "sales"
SERIES_ID = "id"
DATE = "timestamp"

# Column roles (see the column audit table, src/audit.py)
OUTCOME_LIKE = ["sales", "total_orders", "availability"]          # only lags >= 14 days
KNOWN_IN_ADVANCE = [
    "sell_price_main",
    "type_0_discount", "type_1_discount", "type_2_discount", "type_3_discount",
    "type_4_discount", "type_5_discount", "type_6_discount",
    "holiday", "shops_closed", "winter_school_holidays", "school_holidays",
]
DISCOUNT_COLS = [f"type_{i}_discount" for i in range(7)]
CALENDAR_FLAG_COLS = ["holiday", "shops_closed", "winter_school_holidays", "school_holidays"]
STATIC = [
    "product_unique_id", "name", "L1_category_name_en", "L2_category_name_en",
    "L3_category_name_en", "L4_category_name_en", "warehouse",
]

# --------------------------------------------------------------------------- protocol
HORIZON = 14          # decision for day t is made at the end of day t - 14
TEST_FRACTION = 0.10  # n_test = round(0.10 * D)
SEED = 42

# --------------------------------------------------------------------------- stocking cost
# The problem-statement PDF names the "Normalised Stocking Cost (NSC)" but never defines it.
# We use a stocking cost normalised exactly like WAPE:
#   NSC = sum(c_under * max(y - q, 0) + c_over * max(q - y, 0)) / sum(y)
# c_under = cost of one unit of lost sale, c_over = cost of one unsold unit.
# PRIMARY cost ratio (assumption, pending instructor confirmation): a lost sale costs twice
# as much as one unit of overstock.  Every table is ALSO reported for the other ratios below,
# and the UI lets the user pick any ratio.  With c_under = c_over = 1 and q = y_hat, NSC = WAPE.
C_UNDER = 2.0
C_OVER = 1.0
COST_RATIOS = [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0), (1.0, 2.0)]

# --------------------------------------------------------------------------- compute
import os  # noqa: E402
# threads for multi-threaded models; set ROHLIK_N_JOBS=22 when another (single-threaded) job shares the CPU,
# otherwise OpenMP threads wait for the one sharing a core and everything slows down several-fold.
N_JOBS = int(os.environ.get("ROHLIK_N_JOBS", "-1"))
# Project dataset = a stratified random subset of WHOLE series of rohlik_sales_1D with about 400,000 rows
# (series x day), chosen once in src/data.py (compute limits of a 7.6 GB laptop).  Every series keeps its full
# daily history, so the hold-out protocol and the 14-day rule apply unchanged.  Models use all its rows.
SUBSET_ROWS = 400_000
TRAIN_SAMPLE = None                   # no further sampling: every training row of the subset
SLOW_MODEL_SUBSAMPLE = TRAIN_SAMPLE   # (name kept for the code that uses it)
