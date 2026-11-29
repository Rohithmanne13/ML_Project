"""Column audit table (PDF section 5) + catalogue of every model feature.

"Include a column audit table in your report: each input column, its type
(known-in-advance, outcome-like, or static), and a one-line justification."
"Treat ambiguous columns as outcome-like, or justify the choice."

Run:  python -m src.audit     -> results/column_audit.csv, results/feature_catalog.csv
"""
from __future__ import annotations

import json

import pandas as pd

from . import config as C
from .features import GROUPS_FILE

AUDIT = [
    # column, type, how it is used for day t, justification
    ("sales", "outcome-like (TARGET)", "only through lags >= 14 days",
     "Units sold on day t - the quantity being forecast; known only after day t."),
    ("total_orders", "outcome-like (ambiguous -> treated as outcome)", "only lagged >= 14 days",
     "Realised number of orders on day t, not known 14 days ahead; fev labels it 'known' but it varies across "
     "products within the same warehouse-day (median spread 3.5%), so it is not a planned quantity."),
    ("availability", "outcome-like", "only lagged >= 14 days (day-t value used only for post-hoc error analysis)",
     "Share of day t the product was in stock - observed only once the day is over."),
    ("sell_price_main", "known-in-advance", "day t value allowed",
     "The retailer sets its own selling price ahead of time (a planned price)."),
    ("type_0_discount ... type_6_discount", "known-in-advance", "day t value allowed",
     "Planned promotional discounts decided by the retailer before the day; 32 negative values clipped to 0."),
    ("holiday", "known-in-advance", "day t (and t+1, t+2) allowed",
     "Public-holiday calendar of the warehouse's country/region is published years ahead."),
    ("shops_closed", "known-in-advance", "day t (and t+1, t+2) allowed",
     "Legally mandated shop-closure days are known in advance from the calendar."),
    ("school_holidays", "known-in-advance", "day t allowed", "School-holiday calendars are published in advance."),
    ("winter_school_holidays", "known-in-advance", "day t allowed",
     "Winter school-holiday calendars are published in advance."),
    ("timestamp", "known-in-advance (calendar)", "day t calendar fields allowed",
     "Day of week, month, day of year, etc. are deterministic functions of the date."),
    ("product_unique_id", "static", "allowed (integer code, vocabulary fitted on development data)",
     "Product identity does not change over time."),
    ("name", "static", "allowed (product-type prefix as integer code)",
     "Product name is fixed; its prefix (e.g. 'Plum') groups product variants."),
    ("L1_category_name_en ... L4_category_name_en", "static", "allowed (integer codes)",
     "Category hierarchy of a product is fixed."),
    ("warehouse", "static", "allowed (integer code)", "Location of the series is fixed."),
    ("id", "static (identifier)", "used only to group rows into series, not as a feature",
     "Series identifier = one product at one warehouse."),
]

SOURCE = {
    "lags": "sales", "rolling": "sales", "hierarchy": "sales (aggregated over category / product / warehouse)",
    "outcome_lagged": "availability / total_orders", "calendar": "timestamp",
    "events": "holiday, shops_closed, school_holidays, winter_school_holidays",
    "price_promo": "sell_price_main, type_*_discount", "static": "static columns",
}
MIN_LAG = {"lags": ">= 14", "rolling": ">= 14 (window ends at t-14)", "hierarchy": ">= 14 (window ends at t-14)",
           "outcome_lagged": ">= 14", "calendar": "day t (known)", "events": "day t, t+1, t+2 (known calendar)",
           "price_promo": "day t (known); price history ratios use t-14", "static": "static"}


def main():
    a = pd.DataFrame(AUDIT, columns=["column", "type", "use_for_day_t", "justification"])
    a.to_csv(C.RESULTS / "column_audit.csv", index=False)
    groups = json.loads(GROUPS_FILE.read_text())
    rows = []
    for g, feats in groups.items():
        for f in feats:
            src = SOURCE[g]
            if g == "outcome_lagged":
                src = "availability" if f.startswith("avail") else "total_orders (+ sales for units_per_order)"
            rows.append({"feature": f, "group": g, "source_columns": src, "information_used": MIN_LAG[g],
                         "relative_to_scale": f.startswith("rel_")})
    cat = pd.DataFrame(rows)
    cat.to_csv(C.RESULTS / "feature_catalog.csv", index=False)
    print(a.to_string(index=False))
    print(cat.groupby("group").size())


if __name__ == "__main__":
    main()
