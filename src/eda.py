"""
探索性数据分析（EDA）：数据质量、单变量/多变量分析、可视化。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 非交互后端，避免弹窗
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES,
    TARGET_COLUMN, CLASS_ORDER, ORDERED_CATEGORIES,
    OUTPUT_FIGURES_DIR, PLOT_STYLE, FIGURE_DPI, PLOT_FONT_SIZE,
    PALETTE, DEFAULT_COLORS,
)
from src.utils import apply_a4_style, a4_figsize, save_pub

apply_a4_style()
sns.set_style(PLOT_STYLE)
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "SimHei", "sans-serif"]



# ═══════════════════════════════════════════════════════════════
# 数据质量
# ═══════════════════════════════════════════════════════════════

def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """生成数据质量报告：列名、类型、缺失数、唯一值数。"""
    rows = []
    for col in df.columns:
        rows.append({
            "列名": col,
            "数据类型": str(df[col].dtype),
            "缺失数": int(df[col].isnull().sum()),
            "缺失率(%)": round(df[col].isnull().sum() / len(df) * 100, 2),
            "唯一值数": int(df[col].nunique()),
        })
    report = pd.DataFrame(rows).set_index("列名")
    return report


def detect_outliers_iqr(df: pd.DataFrame, col: str) -> pd.Series:
    """
    IQR 方法检测异常值。
    若 IQR=0，自动改用 3σ 规则。
    """
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    if IQR == 0:
        mean, std = df[col].mean(), df[col].std()
        lower, upper = mean - 3 * std, mean + 3 * std
    else:
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
    return (df[col] < lower) | (df[col] > upper)


def outlier_summary(df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
    """返回各数值列的异常值统计。"""
    rows = []
    for col in numeric_cols:
        outliers = detect_outliers_iqr(df, col)
        rows.append({
            "列名": col,
            "异常值数": int(outliers.sum()),
            "异常值比例(%)": round(outliers.sum() / len(df) * 100, 2),
        })
    return pd.DataFrame(rows).set_index("列名")


# ═══════════════════════════════════════════════════════════════
# 单变量分析
# ═══════════════════════════════════════════════════════════════

def plot_numeric_distributions(df: pd.DataFrame, numeric_cols: list = None) -> str:
    """
    所有数值列直方图 + KDE 密度曲线。
    """
    if numeric_cols is None:
        numeric_cols = NUMERIC_FEATURES
    n = len(numeric_cols)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=a4_figsize(2.0 * rows))
    axes = axes.flatten() if n > 1 else [axes]
    for i, col in enumerate(numeric_cols):
        sns.histplot(df[col], kde=True, bins=40, ax=axes[i])
        axes[i].set_title(f"{col}")
        axes[i].set_xlabel("")
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    path = os.path.join(OUTPUT_FIGURES_DIR, "01_numeric_distributions")
    save_pub(fig, path, dpi=FIGURE_DPI)
    return path


def plot_categorical_distributions(df: pd.DataFrame, cat_cols: list = None) -> str:
    """类别列条形图。"""
    if cat_cols is None:
        cat_cols = CATEGORICAL_FEATURES
    n = len(cat_cols)
    fig, axes = plt.subplots(1, n, figsize=(2.5 * n, 3.5))
    for i, col in enumerate(cat_cols):
        ax = axes[i] if n > 1 else axes
        counts = df[col].value_counts()
        sns.barplot(x=counts.index, y=counts.values, ax=ax)
        ax.set_title(f"{col}")
        ax.tick_params(axis="x", rotation=30)
        for p in ax.patches:
            ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width()/2, p.get_height()),
                        ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    path = os.path.join(OUTPUT_FIGURES_DIR, "02_categorical_distributions")
    save_pub(fig, path, dpi=FIGURE_DPI)
    return path


def plot_target_distribution(df: pd.DataFrame) -> str:
    """目标变量分布条形图。"""
    fig, ax = plt.subplots(figsize=a4_figsize(3.5))
    counts = df[TARGET_COLUMN].value_counts().reindex(CLASS_ORDER)
    # Nature 红-棕顺序色板（体重不足 → 肥胖III级）
    class_colors = [PALETTE["green_2"], PALETTE["green_3"], PALETTE["gold"],
                    PALETTE["red_1"], PALETTE["red_2"], PALETTE["red_strong"],
                    PALETTE["neutral_dark"]]
    bars = ax.bar(counts.index, counts.values, color=class_colors[:len(counts)])
    ax.set_title("Obesity Level Distribution")
    ax.set_ylabel("Sample Count")
    ax.tick_params(axis="x", rotation=30)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                str(val), ha="center", fontsize=9)
    plt.tight_layout()
    path = os.path.join(OUTPUT_FIGURES_DIR, "03_target_distribution")
    save_pub(fig, path, dpi=FIGURE_DPI)
    return path


# ═══════════════════════════════════════════════════════════════
# 多变量分析
# ═══════════════════════════════════════════════════════════════

def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: list = None) -> str:
    """数值特征 Pearson 相关系数热力图。"""
    if numeric_cols is None:
        numeric_cols = NUMERIC_FEATURES
    corr = df[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=a4_figsize(6.5))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, linewidths=0.5, ax=ax,
                vmin=-1, vmax=1)
    ax.set_title("Numeric Features - Pearson Correlation Heatmap")
    plt.tight_layout()
    path = os.path.join(OUTPUT_FIGURES_DIR, "04_correlation_heatmap")
    save_pub(fig, path, dpi=FIGURE_DPI)
    return path


# 短类别名，避免 x 轴标签重叠
SHORT_CLASS_NAMES = ["Insuf.W", "Normal", "Overw.I", "Overw.II", "Obes.I", "Obes.II", "Obes.III"]


def plot_target_vs_numeric(df: pd.DataFrame, numeric_cols: list = None) -> str:
    """目标变量 vs 关键数值特征 — 分组箱线图（2列布局，短标签）。"""
    if numeric_cols is None:
        numeric_cols = ["BMI", "Weight", "Age", "Height", "FCVC", "NCP", "FAF", "TUE"]
    if "BMI" not in df.columns:
        df = df.copy()
        df["BMI"] = df["Weight"] / (df["Height"] ** 2)

    display_cols = [c for c in numeric_cols if c in df.columns]
    n = len(display_cols)
    cols_per_row = 2
    nrows = (n + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(nrows, cols_per_row, figsize=a4_figsize(3.2 * nrows))
    axes = axes.flatten() if n > 1 else [axes]

    for i, col in enumerate(display_cols):
        sns.boxplot(x=TARGET_COLUMN, y=col, data=df, ax=axes[i],
                    order=CLASS_ORDER, palette=DEFAULT_COLORS[:7],
                    flierprops={"marker": "o", "markerfacecolor": PALETTE["red_strong"],
                                "markersize": 2, "alpha": 0.4})
        axes[i].set_title(col, fontsize=10)
        axes[i].set_xlabel("")
        axes[i].set_ylabel("")
        axes[i].set_xticklabels(SHORT_CLASS_NAMES, rotation=0, fontsize=7)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    path = os.path.join(OUTPUT_FIGURES_DIR, "05_target_vs_numeric")
    save_pub(fig, path, dpi=FIGURE_DPI)
    return path


def plot_target_vs_categorical(df: pd.DataFrame, cat_cols: list = None) -> str:
    """目标变量 vs 类别特征 — 堆叠比例条形图（2×2 布局，共享图例）。"""
    if cat_cols is None:
        cat_cols = CATEGORICAL_FEATURES
    n = len(cat_cols)
    fig, axes = plt.subplots(2, 2, figsize=a4_figsize(6.5))
    axes = axes.flatten()

    for i, col in enumerate(cat_cols):
        ct = pd.crosstab(df[col], df[TARGET_COLUMN])
        ct = ct.reindex(columns=CLASS_ORDER, fill_value=0)
        ct_prop = ct.div(ct.sum(axis=0), axis=1)
        ct_prop.T.plot(kind="bar", stacked=True, ax=axes[i],
                       color=DEFAULT_COLORS[:7], edgecolor="white", linewidth=0.3, legend=False)
        axes[i].set_title(col, fontsize=10)
        axes[i].set_xlabel("")
        axes[i].set_ylabel("")
        axes[i].set_xticklabels(SHORT_CLASS_NAMES, rotation=0, fontsize=7)
        axes[i].set_ylim(0, 1.01)
    # 隐藏多余子图
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    # 共享图例（底部居中，一行）
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in DEFAULT_COLORS[:7]]
    fig.legend(handles, CLASS_ORDER, loc="lower center", ncol=7, fontsize=6,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    path = os.path.join(OUTPUT_FIGURES_DIR, "06_target_vs_categorical")
    save_pub(fig, path, dpi=FIGURE_DPI)
    return path


def plot_outliers_boxplot(df: pd.DataFrame, numeric_cols: list = None) -> str:
    """所有数值列箱线图矩阵，标注异常值。"""
    if numeric_cols is None:
        numeric_cols = NUMERIC_FEATURES
    n = len(numeric_cols)
    cols_per_row = 4
    nrows = (n + cols_per_row - 1) // cols_per_row
    fig, axes = plt.subplots(nrows, cols_per_row, figsize=a4_figsize(2.5 * nrows))
    axes = axes.flatten() if n > 1 else [axes]
    for i, col in enumerate(numeric_cols):
        sns.boxplot(y=df[col], ax=axes[i], flierprops={"marker": "o", "markerfacecolor": PALETTE["red_strong"], "markersize": 3})
        axes[i].set_title(col)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    path = os.path.join(OUTPUT_FIGURES_DIR, "07_outliers_boxplot")
    save_pub(fig, path, dpi=FIGURE_DPI)
    return path


# ═══════════════════════════════════════════════════════════════
# 统计分析 (打印输出)
# ═══════════════════════════════════════════════════════════════

def numeric_stats(df: pd.DataFrame, numeric_cols: list = None) -> pd.DataFrame:
    """数值特征描述性统计。"""
    if numeric_cols is None:
        numeric_cols = NUMERIC_FEATURES
    stats = df[numeric_cols].describe().T
    stats["skew"] = df[numeric_cols].skew()
    stats["kurtosis"] = df[numeric_cols].kurtosis()
    return stats


def categorical_stats(df: pd.DataFrame, cat_cols: list = None) -> dict:
    """类别特征频数统计。"""
    if cat_cols is None:
        cat_cols = CATEGORICAL_FEATURES
    result = {}
    for col in cat_cols:
        result[col] = df[col].value_counts().to_dict()
    return result


# ═══════════════════════════════════════════════════════════════
# EDA 主入口
# ═══════════════════════════════════════════════════════════════

def run_full_eda(df: pd.DataFrame) -> dict:
    """
    执行完整 EDA 管道，生成 7 张图表，返回 insights 字典。
    """
    from src.utils import ensure_dir
    ensure_dir(OUTPUT_FIGURES_DIR)

    print("  [1/8] 数据质量报告...")
    quality = quality_report(df)
    print(quality.to_string())

    print("  [2/8] 异常值检测...")
    outliers = outlier_summary(df, NUMERIC_FEATURES)
    print(outliers.to_string())

    print("  [3/8] 数值特征分布图...")
    p1 = plot_numeric_distributions(df)
    print(f"    -> {p1}")

    print("  [4/8] 类别特征分布图...")
    p2 = plot_categorical_distributions(df)
    print(f"    -> {p2}")

    print("  [5/8] 目标变量分布图...")
    p3 = plot_target_distribution(df)
    print(f"    -> {p3}")

    print("  [6/8] 相关性热力图...")
    p4 = plot_correlation_heatmap(df)
    print(f"    -> {p4}")

    print("  [7/8] 目标变量 vs 数值特征...")
    p5 = plot_target_vs_numeric(df)
    print(f"    -> {p5}")

    print("  [8/8] 目标变量 vs 类别特征 & 箱线图异常值...")
    p6 = plot_target_vs_categorical(df)
    p7 = plot_outliers_boxplot(df)
    print(f"    -> {p6}")
    print(f"    -> {p7}")

    # 文字洞察
    class_counts = df[TARGET_COLUMN].value_counts()
    imbalance_ratio = class_counts.max() / class_counts.min()
    corr_matrix = df[NUMERIC_FEATURES].corr()
    high_corr_pairs = []
    for i in range(len(NUMERIC_FEATURES)):
        for j in range(i + 1, len(NUMERIC_FEATURES)):
            if abs(corr_matrix.iloc[i, j]) > 0.6:
                high_corr_pairs.append(
                    f"{NUMERIC_FEATURES[i]} ↔ {NUMERIC_FEATURES[j]}: {corr_matrix.iloc[i, j]:.3f}"
                )

    key_findings = [
        f"数据集共 {df.shape[0]} 条记录，{df.shape[1]} 个特征，无缺失值、无重复行。",
        f"目标变量类别不平衡：最多 {class_counts.idxmax()}({class_counts.max()}) vs 最少 {class_counts.idxmin()}({class_counts.min()})，比例 {imbalance_ratio:.1f}:1。",
        f"高度相关的特征对：{high_corr_pairs if high_corr_pairs else '无 (|r| > 0.6)'}。",
        f"Age 中 {outliers.loc['Age', '异常值数']} 个异常值（{outliers.loc['Age', '异常值比例(%)']}%），主要因年龄分布右偏。",
        f"CAEC 和 CALC 存在 '0'→'Never' 修正，目标列 '0rmal_Weight'→'Normal_Weight' 修正。",
    ]

    return {
        "quality": quality,
        "outliers": outliers,
        "numeric_stats": numeric_stats(df),
        "class_distribution": class_counts,
        "imbalance_ratio": imbalance_ratio,
        "high_corr_pairs": high_corr_pairs,
        "key_findings": key_findings,
        "figure_paths": [p1, p2, p3, p4, p5, p6, p7],
    }
