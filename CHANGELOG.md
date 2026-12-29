# Changelog

## 2026-12-30 — Research validation and GitHub Pages dashboard

- Replaced row-level random splitting with duplicate-feature-group isolation and approximate stratification (60/20/20).
- Renamed the derived time feature to `ElapsedHour`; clarified that `Time` is elapsed time, not time of day.
- Expanded model comparison from five to seven experiments, adding XGBoost `scale_pos_weight` and XGBoost + SMOTE.
- Re-ran the full dataset experiment and regenerated model, threshold, cost, Top-K, and curve outputs.
- Added test-set confusion matrix visualization and improved threshold FP/FN plots.
- Added a responsive interactive Plotly HTML dashboard at `docs/index.html` for GitHub Pages.
- Expanded schema checks and automated tests; 10 tests pass.
- Updated README with research boundaries and GitHub Pages publishing instructions.
