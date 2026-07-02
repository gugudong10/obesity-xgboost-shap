"""
模型可解释性：特征重要性、SHAP 值分析、业务建议。
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import OUTPUT_FIGURES_DIR, CLASS_ORDER, PALETTE, DEFAULT_COLORS, FIGURE_DPI
from src.utils import ensure_dir, apply_a4_style, a4_figsize, save_pub

apply_a4_style()
sns.set_style("whitegrid")

ensure_dir(OUTPUT_FIGURES_DIR)


# ═══════════════════════════════════════════════════════════════
# 特征重要性
# ═══════════════════════════════════════════════════════════════

def plot_feature_importance(model, feature_names, top_n=15, save_path=None):
    """
    水平条形图显示 Top-N 特征重要性。
    model 需有 get_feature_importance() 方法。
    """
    importance = model.get_feature_importance()
    if len(importance) == 0:
        print(f"    [{model.name}] 无特征重要性信息")
        return None

    # 配对并排序
    pairs = sorted(zip(feature_names, importance), key=lambda x: x[1])
    if top_n:
        pairs = pairs[-top_n:]

    names, vals = zip(*pairs)
    fig, ax = plt.subplots(figsize=a4_figsize(max(4.5, len(pairs) * 0.35)))
    grad_colors = [PALETTE["blue_main"], PALETTE["neutral_light"],
                    PALETTE["gold"], PALETTE["red_strong"]]
    ncolors = len(vals)
    # 使用蓝色→金色→红色的自然渐变
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    grad_cmap = LinearSegmentedColormap.from_list("nature_grad", grad_colors, N=ncolors)
    colors = [grad_cmap(i / max(ncolors - 1, 1)) for i in range(ncolors)]
    bars = ax.barh(list(names), list(vals), color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {len(pairs)} Feature Importance - {model.name}")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + max(vals) * 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(OUTPUT_FIGURES_DIR, f"feature_importance_{model.name}")
    save_pub(fig, save_path, dpi=FIGURE_DPI)
    return save_path


# ═══════════════════════════════════════════════════════════════
# SHAP 分析
# ═══════════════════════════════════════════════════════════════

def plot_shap_summary(model, X_sample, feature_names, save_path=None):
    """
    SHAP summary beeswarm plot。
    仅支持树模型（RF/XGB）。
    """
    try:
        import shap
    except ImportError:
        print("    shap 库未安装，跳过 SHAP 分析")
        return None

    try:
        explainer = shap.TreeExplainer(model.model)
        shap_values = explainer.shap_values(X_sample)
        # 多分类返回 list of arrays
        if isinstance(shap_values, list):
            shap_mat = shap_values  # 保留所有类别
            # 绘制 summary 用第一个类别或平均值
            # shap.summary_plot 能自动处理 multi-class
        else:
            shap_mat = shap_values

        shap.summary_plot(
            shap_mat, X_sample, feature_names=feature_names,
            show=False, max_display=15,
        )
        fig = plt.gcf()  # shap 内部创建的 figure
        if save_path is None:
            save_path = os.path.join(OUTPUT_FIGURES_DIR, f"shap_summary_{model.name}")
        save_pub(fig, save_path, dpi=FIGURE_DPI)
        plt.close("all")
        return save_path
    except Exception as e:
        print(f"    SHAP summary 生成失败: {e}")
        return None


def plot_shap_dependence(model, X_sample, feature_name, feature_names,
                         interaction_feature=None, class_idx=0, save_path=None):
    """SHAP 依赖图：单个特征值变化对 SHAP 值的影响。"""
    try:
        import shap
    except ImportError:
        return None

    try:
        explainer = shap.TreeExplainer(model.model)
        shap_values = explainer.shap_values(X_sample)

        # SHAP 0.51+ 返回 (n_samples, n_features, n_classes) 3D ndarray
        # 旧版返回 list of (n_samples, n_features)
        if isinstance(shap_values, list):
            shap_vals = shap_values[class_idx]  # (n_samples, n_features)
        else:
            shap_vals = shap_values[:, :, class_idx]  # (n_samples, n_features)

        feat_idx = list(feature_names).index(feature_name)

        # 直接取 SHAP 值和特征值绘图，绕开 shap.dependence_plot 的多分类兼容问题
        shap_col = shap_vals[:, feat_idx]
        feat_col = X_sample.values[:, feat_idx]
        if len(feat_col) != len(shap_col):
            raise ValueError(f"x and y must be the same size: feat={len(feat_col)}, shap={len(shap_col)}")

        fig, ax = plt.subplots(figsize=a4_figsize(4))
        ax.scatter(feat_col, shap_col, alpha=0.4, s=10, c=feat_col, cmap="coolwarm")
        ax.set_xlabel(feature_name)
        ax.set_ylabel(f"SHAP value (class {class_idx})")
        ax.set_title(f"SHAP Dependence - {feature_name} (class {class_idx})")
        ax.axhline(y=0, color=PALETTE["neutral_mid"], linestyle="--", alpha=0.5)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path is None:
            fname = f"shap_dep_{model.name}_{feature_name}_class{class_idx}"
            save_path = os.path.join(OUTPUT_FIGURES_DIR, fname)
        save_pub(fig, save_path, dpi=FIGURE_DPI)
        plt.close("all")
        return save_path
    except Exception as e:
        print(f"    SHAP dependence 生成失败 ({feature_name}): {e}")
        return None


def run_shap_analysis(model, X_sample, feature_names, top_features=5) -> dict:
    """
    运行完整 SHAP 分析：summary + 多个 dependence plots。
    """
    paths = {}
    print(f"    SHAP summary plot ...")
    p = plot_shap_summary(model, X_sample, feature_names)
    if p:
        paths["summary"] = p
        print(f"      -> {p}")

    # 获取 Top-N 特征
    importance = model.get_feature_importance()
    if len(importance) > 0:
        top_indices = np.argsort(importance)[-top_features:][::-1]
        for idx in top_indices:
            fname = feature_names[idx]
            print(f"    SHAP dependence: {fname} ...")
            p2 = plot_shap_dependence(model, X_sample, fname, feature_names)
            if p2:
                paths[f"dependence_{fname}"] = p2
                print(f"      -> {p2}")

    return paths


# ═══════════════════════════════════════════════════════════════
# 业务洞察
# ═══════════════════════════════════════════════════════════════

def generate_business_insights(model, feature_names, class_names) -> str:
    """
    基于特征重要性生成业务建议文本。
    """
    importance = model.get_feature_importance()
    if len(importance) == 0:
        return "无法生成：模型不支持特征重要性。"

    pairs = sorted(zip(feature_names, importance), key=lambda x: x[1], reverse=True)
    top5 = pairs[:5]

    def translate_feature(name):
        """特征名翻译为中文可读标签。"""
        mapping = {
            "BMI": "身体质量指数 (BMI)",
            "Weight": "体重",
            "Height": "身高",
            "Age": "年龄",
            "FCVC": "蔬菜摄入频率",
            "NCP": "每日主餐次数",
            "CH2O": "每日饮水量",
            "FAF": "身体活动频率",
            "TUE": "科技设备使用时间",
            "BMIAct": "BMI×活动交互项",
            "Diet_Score": "饮食质量评分",
            "Sedentary_Score": "久坐综合评分",
            "family_history_with_overweight": "家族肥胖史",
            "FAVC": "常吃高热量食物",
            "SMOKE": "吸烟",
            "SCC": "卡路里监控",
            "Gender_Female": "性别(女)",
            "CAEC": "加餐频率",
            "CALC": "饮酒频率",
        }
        if name.startswith("Gender_"):
            return f"性别({name.split('_',1)[1]})"
        if name.startswith("MTRANS_"):
            return f"交通方式({name.split('_',1)[1]})"
        return mapping.get(name, name)

    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"  📊 业务洞察报告 — 基于 {model.name} 特征重要性")
    lines.append(f"{'='*60}")

    lines.append("\n🔑 Top-5 肥胖风险因素:")
    for i, (fname, fval) in enumerate(top5, 1):
        label = translate_feature(fname)
        lines.append(f"  {i}. {label}  (重要性: {fval:.4f})")

    lines.append("\n💡 公共健康政策建议:")
    lines.append("  1. 加强体育活动和健康饮食的公共宣传，特别针对 BMI、活动频率等高影响因素。")
    lines.append("  2. 在学校和工作场所推广定期健康筛查（BMI、体重监测）。")
    lines.append("  3. 鼓励减少屏幕时间，增加户外活动，降低久坐风险。")

    lines.append("\n🧑‍⚕️ 个人生活方式建议:")
    lines.append("  1. 保持 BMI 在 18.5-24.9 正常范围内。")
    lines.append("  2. 每周至少 150 分钟中等强度身体活动。")
    lines.append("  3. 增加蔬菜水果摄入，控制高热量食物频率。")
    lines.append("  4. 监控每日饮水量，保持充足水分摄入。")
    lines.append("  5. 限制每日科技设备使用时间在 2 小时以内。")

    lines.append(f"\n📈 模型表现: {model.name}")
    lines.append("  注：以上建议基于特征统计相关性，非因果推断。具体健康决策请咨询专业医师。")
    lines.append(f"{'='*60}")

    report = "\n".join(lines)
    print(report)
    return report
