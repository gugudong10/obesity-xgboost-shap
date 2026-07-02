"""
模型评估与对比可视化：混淆矩阵、ROC/PR 曲线、指标对比、训练时间。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.config import (
    OUTPUT_FIGURES_DIR, OUTPUT_RESULTS_DIR, PLOT_STYLE, CLASS_ORDER,
    PALETTE, DEFAULT_COLORS, FIGURE_DPI,
)
from src.utils import ensure_dir, apply_a4_style, a4_figsize, save_pub

apply_a4_style()

ensure_dir(OUTPUT_FIGURES_DIR)
ensure_dir(OUTPUT_RESULTS_DIR)


def compute_metrics(y_true, y_pred, y_prob, class_names=None) -> dict:
    """计算完整评估指标。"""
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (Macro)": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall (Macro)": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1 (Macro)": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Precision (Weighted)": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall (Weighted)": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1 (Weighted)": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    try:
        metrics["AUC-OVR (Macro)"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except ValueError:
        metrics["AUC-OVR (Macro)"] = None
    return metrics


# ═══════════════════════════════════════════════════════════════
# 混淆矩阵
# ═══════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, class_names, model_name, save_path=None):
    """混淆矩阵热力图 + 行百分比标注。"""
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.1%})"

    fig, ax = plt.subplots(figsize=a4_figsize(6))
    sns.heatmap(cm, annot=annot, fmt="", cmap="PuBuGn", ax=ax,
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, cbar_kws={"label": "Count"})
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(OUTPUT_FIGURES_DIR, f"cm_{model_name}")
    save_pub(fig, save_path, dpi=FIGURE_DPI)
    return save_path


# ═══════════════════════════════════════════════════════════════
# ROC 曲线
# ═══════════════════════════════════════════════════════════════

def plot_roc_curves(y_true, y_prob, class_names, model_name, save_path=None):
    """One-vs-Rest ROC 曲线 + macro/micro 平均。"""
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))

    fig, ax = plt.subplots(figsize=a4_figsize(6))

    # 每个类别 OVR
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=1.2, alpha=0.7,
                label=f"{class_names[i]} (AUC={roc_auc:.3f})")

    # Macro average
    all_fpr = np.unique(np.concatenate([
        roc_curve(y_true_bin[:, i], y_prob[:, i])[0] for i in range(n_classes)
    ]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= n_classes
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, "k--", lw=2,
            label=f"Macro Avg (AUC={macro_auc:.3f})")

    ax.plot([0, 1], [0, 1], "gray", linestyle=":", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves (One-vs-Rest) - {model_name}")
    ax.legend(loc="lower right", fontsize=7, ncol=2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.01])

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(OUTPUT_FIGURES_DIR, f"roc_{model_name}")
    save_pub(fig, save_path, dpi=FIGURE_DPI)
    return save_path


# ═══════════════════════════════════════════════════════════════
# PR 曲线
# ═══════════════════════════════════════════════════════════════

def plot_pr_curves(y_true, y_prob, class_names, model_name, save_path=None):
    """One-vs-Rest Precision-Recall 曲线。"""
    n_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=range(n_classes))

    fig, ax = plt.subplots(figsize=a4_figsize(6))
    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
        ap = average_precision_score(y_true_bin[:, i], y_prob[:, i])
        ax.plot(recall, precision, lw=1.2, alpha=0.7,
                label=f"{class_names[i]} (AP={ap:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves - {model_name}")
    ax.legend(loc="lower left", fontsize=7, ncol=2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.01])

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(OUTPUT_FIGURES_DIR, f"pr_{model_name}")
    save_pub(fig, save_path, dpi=FIGURE_DPI)
    return save_path


# ═══════════════════════════════════════════════════════════════
# 多模型对比图
# ═══════════════════════════════════════════════════════════════

def plot_metrics_comparison(metrics_dict: dict, save_path=None):
    """
    多模型指标分组条形图。
    metrics_dict: {"ModelName": {"指标1": val, ...}, ...}
    """
    df = pd.DataFrame(metrics_dict).T
    # 仅保留标量指标
    scalar_cols = [c for c in df.columns if df[c].dtype in ["float64", "float32", "int64"]]
    df = df[scalar_cols]

    # 8 种肉眼可区分的颜色，色环上间隔约 45°
    METRIC_COLORS = [
        "#0F4D92", "#1B9E77", "#D95F02", "#7570B3",
        "#E7298A", "#66A61E", "#E6AB02", "#A6761D",
    ]
    fig, ax = plt.subplots(figsize=a4_figsize(4.5))
    df.plot(kind="bar", ax=ax, color=METRIC_COLORS[:len(df.columns)], edgecolor="black", linewidth=0.5)
    ax.set_title("Model Performance Comparison", pad=16)
    ax.set_ylabel("Score")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=7, ncol=1, columnspacing=0.5, handletextpad=0.3, labelspacing=0.2)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha="center")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, rotation=45, padding=2)

    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(OUTPUT_FIGURES_DIR, "metrics_comparison")
    save_pub(fig, save_path, dpi=FIGURE_DPI)
    return save_path


def plot_training_time(model_names, times, save_path=None):
    """训练时间对比条形图。"""
    fig, ax = plt.subplots(figsize=a4_figsize(4))
    bars = ax.bar(model_names, times, color=DEFAULT_COLORS[:len(model_names)], edgecolor="black", linewidth=0.5)
    ax.set_title("Training Time Comparison", pad=15)
    ax.set_ylabel("Time (seconds)")
    # 扩展 y 轴上限，给数值标签留空间
    max_t = max(times)
    ax.set_ylim(0, max_t * 1.2)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_t * 0.02,
                f"{t:.2f}s", ha="center", fontsize=10)
    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(OUTPUT_FIGURES_DIR, "training_time")
    save_pub(fig, save_path, dpi=FIGURE_DPI)
    return save_path


def plot_before_after_comparison(before_metrics: dict, after_metrics: dict, metric_key="F1 (Macro)", save_path=None):
    """调优前后指定指标对比。"""
    models = list(before_metrics.keys())
    before_vals = [before_metrics[m][metric_key] for m in models]
    after_vals = [after_metrics[m][metric_key] for m in models]

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=a4_figsize(4))
    bars1 = ax.bar(x - width/2, before_vals, width, label="Before Tuning",
                   color=PALETTE["blue_main"], edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width/2, after_vals, width, label="After Tuning",
                   color=PALETTE["red_strong"], edgecolor="black", linewidth=0.5)
    ax.set_ylabel(metric_key)
    ax.set_title(f"{metric_key} - Before vs After Hyperparameter Tuning")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", fontsize=9)
    ax.set_ylim(0, max(max(before_vals), max(after_vals)) * 1.15)
    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(OUTPUT_FIGURES_DIR, "before_after_tuning")
    save_pub(fig, save_path, dpi=FIGURE_DPI)
    return save_path


def save_metrics_csv(metrics_list: list, filepath=None):
    """保存多模型指标为 CSV。"""
    rows = []
    for m in metrics_list:
        row = {k: v for k, v in m.items()
               if k not in ("y_pred", "y_prob", "confusion_matrix", "classification_report")}
        rows.append(row)
    df = pd.DataFrame(rows)
    if filepath is None:
        filepath = os.path.join(OUTPUT_RESULTS_DIR, "metrics_comparison.csv")
    df.to_csv(filepath, index=False)
    return filepath
