#!/usr/bin/env bash
# Reproduce the whole project end to end (needs about 8 GB of RAM; see report section 14).
# Usage:  bash run_all.sh            (uses $PY, default: python)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}

echo "== 1. data: download + long format + cleaning";            $PY -m src.data
echo "== 2. hold-out protocol (D, n_test, splits, exclusions)";   $PY -m src.protocol
echo "== 3. 14-day-safe features";                                $PY -m src.features
echo "== 4. column audit + feature catalogue";                    $PY -m src.audit
echo "== 5. tests: metrics + 14-day-rule leakage proof";          $PY -m pytest tests -q
                                                                  $PY -m tests.test_leakage
echo "== 6. EDA figures";                                         $PY -m src.eda
echo "== 7. target transform / loss decision (validation)";       $PY -m src.target_experiment
echo "== 8. tuning on validation (all models)";                   $PY -m src.tune
echo "== 9. ONE test run (refit on development data)";            $PY -m src.final
echo "== 10. analyses A, C, E";                                   $PY -m analyses.ablation
                                                                  $PY -m analyses.efficiency
                                                                  $PY -m analyses.error_analysis
echo "== 11. figures for benchmark + analyses";                   $PY -m analyses.figures
echo "== 12. UI data bundle";                                     $PY -m src.build_app_data
echo "== 13. UI check + screenshots (headless Chromium)";         $PY app/screenshot_ui.py
echo "== 14. executed notebooks";                                 $PY notebooks/make_notebooks.py
echo "== 15. report (report.md + report.pdf) and slides";                   $PY report/build_report.py
                                                                  $PY slides/build_slides.py
echo "done.  Launch the UI with:  streamlit run app/app.py"
