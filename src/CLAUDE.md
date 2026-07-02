# CLAUDE.md — src/

Architecture and module guide for the ML pipeline source code.

## Architecture

The pipeline is a linear sequence. Each module is called in order by `main.py`, with no circular dependencies:

```
data_loader → eda → preprocessing → models/ → evaluator → optimizer → interpret
```

Modules communicate through plain dicts and DataFrames (no DI framework, no classes coupling modules). `config.py` is imported by most modules as the single source of constants.

## Module Responsibilities

### config.py
Central registry. If you need to change a hyperparam grid, feature list, path, or random seed — do it here. All constants are uppercase. Key exports:
- `NUMERIC_FEATURES`, `BINARY_FEATURES`, `CATEGORICAL_FEATURES`, `ENGINEERED_FEATURES`
- `CLASS_ORDER` — fixed 7-class order, used for LabelEncoder and display consistency
- `ORDERED_CATEGORIES` — dict mapping column to ordinal list for CAEC/CALC
- `RF_PARAM_DISTRIBUTIONS`, `XGB_PARAM_DISTRIBUTIONS`, `LR_PARAM_GRID`
- `TRAIN_RATIO`/`VAL_RATIO`/`TEST_RATIO` = 0.70/0.15/0.15
- `RANDOM_STATE = 42`

### data_loader.py
`load_data(filepath) → pd.DataFrame`: reads CSV, fixes 3 corruptions, sets `id` as index. The raw CSV is never edited — all fixes happen in code.

### eda.py
`run_full_eda(df) → dict`: runs 8 sub-steps generating 7 charts and a quality report. Key insight: NCP has IQR=0, so `detect_outliers_iqr()` falls back to 3σ rule.

All plotting functions use `matplotlib.use("Agg")` and `plt.close()` to avoid memory leaks. Chart paths are returned as strings.

### preprocessing.py
`run_preprocessing_pipeline(df) → dict`: the core data transformation. Returns a dict with keys:
```python
{
    "X_train", "X_val", "X_test",        # DataFrames (scaled)
    "y_train", "y_val", "y_test",        # Series (integer encoded)
    "encoders": {"ordinal": ..., "onehot": ..., "target": ...},
    "scaler": StandardScaler,
    "feature_names": list[str],           # 23 names
    "class_names": CLASS_ORDER,
    "scale_cols": list[str],
}
```

**Feature engineering** (in `engineer_features()`):
- `BMI = Weight / Height²`
- `BMIAct = BMI × FAF`
- `Diet_Score = (FCVC/3)×0.5 + ((4-NCP)/3)×0.3 + ((1-FAVC)×0.2)`
- `Sedentary_Score = TUE + (1 - FAF)`

**Encoding**: CAEC/CALC → OrdinalEncoder (ordered), Gender/MTRANS → OneHotEncoder(drop="first"), Target → LabelEncoder with `CLASS_ORDER`.

**Scaling**: `StandardScaler` fitted on training set only, applied to all 3 splits.

**Split**: 70/15/15 stratified on target class.

### evaluator.py
Standalone functions for metrics and plotting. All return paths are extensionless — `save_pub()` produces `.svg` + `.png`.
- `compute_metrics(y_true, y_pred, y_prob, class_names)` → dict with Accuracy, Precision (Macro/Weighted), Recall (Macro/Weighted), F1 (Macro/Weighted), AUC-OVR
- `plot_confusion_matrix(cm, class_names, model_name)` — annotated heatmap with counts + row%
- `plot_roc_curves(y_true, y_prob, class_names, model_name)` — OVR 7 curves + macro average
- `plot_pr_curves(y_true, y_prob, class_names, model_name)` — OVR precision-recall
- `plot_metrics_comparison(metrics_dict)` — grouped bar chart
- `plot_before_after_comparison(before, after)` — tuning improvement comparison
- `save_metrics_csv(metrics_list)` → `outputs/results/metrics_comparison.csv`

### optimizer.py
Three distinct tuning strategies, unified by `run_full_optimization(X_train, y_train) → dict`:
- **RF**: `RandomizedSearchCV` (n_iter=30, 5-fold stratified), scoring="f1_macro"
- **XGB**: Optuna Bayesian with `study.optimize()` (n_trials=30); if Optuna unavailable, falls back to `RandomizedSearchCV`
- **LR**: `GridSearchCV` (36 combinations, 5-fold), scoring="f1_macro"

Returns `{"rf": {best_params, best_score}, "xgb": {...}, "lr": {...}}`.

### interpret.py
- `plot_feature_importance(model, feature_names)` — horizontal bar chart, works for RF/XGB
- `run_shap_analysis(model, X_sample, feature_names)` — uses `shap.TreeExplainer`, samples 500 rows from test set for speed
- `generate_business_insights(model, feature_names, class_names)` → formatted Chinese text report

### utils.py
- `set_random_seed(42)` — seeds Python, numpy, sklearn
- `Timer` — context manager for benchmarking
- `print_section(title)` — formatted section separator for stdout
- `suppress_warnings()` — silences sklearn FutureWarning/UserWarning
- `apply_a4_style()` — A4 Word 适配的 Nature 样式一键设置（10pt, 7.2inch, 300DPI）
- `a4_figsize(height)` — 快捷返回 `(A4_WIDTH, height)`，所有 figsize 使用此函数
- `save_pub(fig, base_path, dpi=A4_DPI)` — exports `.svg` + `.png`, closes figure
- Constants: `A4_WIDTH=7.2`, `A4_DPI=300`, `A4_FONT_SIZE=10`, `A4_LINE_WIDTH=1.2`

## Conventions

- All random states explicit (`random_state=RANDOM_STATE` or `random_state=42`)
- Figures exported via `save_pub()` only — never `fig.savefig()` directly. Paths passed without extension.
- All `figsize` use `a4_figsize(height)` — width locked to 7.2 inch (A4 Word 适配)
- Chinese comments/docstrings in most files; variable names in English
- Config keys are `UPPER_SNAKE_CASE`
- Output paths always use `os.path.join()` with `BASE_DIR`
- EDA chart 05/06 use short class names (`Insuf.W`, `Normal`, `Overw.I`...) to avoid x-label overlap
