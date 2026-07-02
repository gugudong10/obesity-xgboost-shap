# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Obesity level prediction ML pipeline — 7-class classification using health/lifestyle data (20,758 records). Built for a university Data Mining course assignment.

**Navigation**: See [`CODE_MAP.md`](CODE_MAP.md) for the full project map and subdirectory CLAUDE.md files.

## Running the Pipeline

```bash
cd "F:\Dingding\jupyterSpark\数据挖掘\大作业"
"F:\Dingding\datamining\Scripts\python.exe" main.py
```

End-to-end: data loading → EDA → preprocessing → baseline training (3 models) → hyperparameter tuning → SHAP interpretation → business insights.

Outputs: `outputs/figures/`, `outputs/models/`, `outputs/results/`.

## Python Environment

- **Interpreter**: `F:\Dingding\datamining\Scripts\python.exe` (venv, Python 3.11.6)
- **Key deps**: scikit-learn 1.8.0, xgboost 3.2.0, pandas 3.0.2, shap 0.51.0, optuna 4.9.0, matplotlib 3.10.8, seaborn 0.13.2
- **Install**: `"F:/Dingding/datamining/Scripts/pip.exe" install <pkg>`

## Critical Compatibility Notes

- **sklearn 1.8.0** removed `multi_class` parameter from `LogisticRegression` constructor. The solver auto-determines the strategy. Do NOT pass `multi_class="multinomial"`.
- **seaborn 0.13.x** does not support `"seaborn-v0_8-whitegrid"` style name — use `"whitegrid"`.
- **Matplotlib backend**: `matplotlib.use("Agg")` is set in all modules to avoid GUI popups on headless runs.

## Figure Styling

All plots use the Nature-figure publication style via `apply_a4_style()` in `src/utils.py`:
- Arial sans-serif font, editable SVG text (`svg.fonttype='none'`)
- Right/top spines hidden, no legend frame
- **A4 Word 文档适配**: 10pt 字号、7.2 inch 宽度（≈15cm）、300 DPI、1.2 轴线宽
- All `figsize` use `a4_figsize(height)` — width locked to `A4_WIDTH = 7.2`
- Export via `save_pub(fig, path)` — produces both `.svg` (editable vector) and `.png` (preview, 300 DPI)
- Color palette: `PALETTE` / `DEFAULT_COLORS` in `src/config.py` (blue `#0F4D92`, green `#8BCF8B`, red `#B64342`, teal, violet)

## Quick Regeneration Scripts

```bash
# Regenerate all EDA figures only (~5s)
"F:/Dingding/datamining/Scripts/python.exe" gen_eda.py

# Regenerate all evaluation figures only (~30s, incl. tuned confusion matrices)
"F:/Dingding/datamining/Scripts/python.exe" gen_eval.py

# Regenerate metrics_comparison chart only (~10s)
"F:/Dingding/datamining/Scripts/python.exe" gen_metrics.py
```
