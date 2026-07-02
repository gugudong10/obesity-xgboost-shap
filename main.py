"""
肥胖等级预测 ML Pipeline — 主程序入口。
执行: python main.py
"""
import sys
import os

# 确保项目根目录在 sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    RAW_DATA_PATH, OUTPUT_FIGURES_DIR, OUTPUT_MODELS_DIR, OUTPUT_RESULTS_DIR,
    RANDOM_STATE, CLASS_ORDER, NUMERIC_FEATURES,
)
from src.utils import (
    set_random_seed, ensure_dir, print_section, suppress_warnings,
)
from src.data_loader import load_data, initial_inspect
from src.eda import run_full_eda
from src.preprocessing import run_preprocessing_pipeline
from src.models.factory import train_all_models, create_model
from src.evaluator import (
    compute_metrics, plot_confusion_matrix, plot_roc_curves,
    plot_pr_curves, plot_metrics_comparison, plot_training_time,
    plot_before_after_comparison, save_metrics_csv,
)
from src.optimizer import run_full_optimization
from src.interpret import (
    plot_feature_importance, run_shap_analysis, generate_business_insights,
)


def step_0_environment():
    """环境准备：固定种子、创建目录、抑制警告。"""
    print_section("Phase 0: 环境准备")
    set_random_seed(RANDOM_STATE)
    suppress_warnings()
    ensure_dir(OUTPUT_FIGURES_DIR)
    ensure_dir(OUTPUT_MODELS_DIR)
    ensure_dir(OUTPUT_RESULTS_DIR)
    print(f"  随机种子: {RANDOM_STATE}")
    print(f"  输出目录: figures/, models/, results/")


def step_1_load_data():
    """数据加载与初始概览。"""
    print_section("Phase 1: 数据加载")
    df = load_data(RAW_DATA_PATH)
    info = initial_inspect(df)
    print(f"  数据维度: {info['shape']}")
    print(f"  缺失值总计: {sum(info['missing'].values())}")
    print(f"  重复行数: {info['duplicated_rows']}")
    print(f"\n  目标变量分布:")
    for cls, cnt in info["target_distribution"].items():
        pct = cnt / info["shape"][0] * 100
        print(f"    {cls}: {cnt} ({pct:.1f}%)")
    return df


def step_2_eda(df):
    """EDA 分析。"""
    print_section("Phase 2: 探索性数据分析 (EDA)")
    insights = run_full_eda(df)
    print("\n  📌 初步发现:")
    for i, finding in enumerate(insights["key_findings"], 1):
        print(f"    {i}. {finding}")
    return insights


def step_3_preprocessing(df):
    """数据预处理。"""
    print_section("Phase 3: 数据预处理")
    result = run_preprocessing_pipeline(df)
    return result


def step_4_train_baseline(prep):
    """默认参数模型训练与评估。"""
    print_section("Phase 4: 基线模型训练与评估")

    X_train, X_val = prep["X_train"], prep["X_val"]
    X_test, y_test = prep["X_test"], prep["y_test"]
    y_train, y_val = prep["y_train"], prep["y_val"]
    class_names = prep["class_names"]
    feature_names = prep["feature_names"]

    # 训练
    print("\n  [训练默认参数模型]")
    models = train_all_models(X_train, y_train, X_val, y_val)

    # 评估
    print("\n  [测试集评估]")
    all_metrics = {}
    cm_paths = {}
    roc_paths = {}
    pr_paths = {}

    for name, model in models.items():
        print(f"\n  --- {name} ---")
        result = model.evaluate(X_test, y_test, class_names)
        # 保存标量指标
        scalars = {k: v for k, v in result.items()
                   if isinstance(v, (int, float))}
        all_metrics[name] = scalars

        print(f"    Accuracy:        {scalars.get('accuracy', 'N/A'):.4f}")
        print(f"    F1 (Macro):      {scalars.get('f1_macro', 'N/A'):.4f}")
        print(f"    F1 (Weighted):   {scalars.get('f1_weighted', 'N/A'):.4f}")
        print(f"    AUC-OVR (Macro): {scalars.get('auc_ovr_macro', 'N/A'):.4f}")
        print(f"    训练时间:         {model.training_time:.2f}s")

        # 混淆矩阵
        cm_file = plot_confusion_matrix(
            result["confusion_matrix"], class_names, name,
        )
        cm_paths[name] = cm_file
        print(f"    混淆矩阵: {os.path.basename(cm_file)}")

        # ROC 曲线
        if result["y_prob"] is not None:
            roc_file = plot_roc_curves(y_test, result["y_prob"], class_names, name)
            roc_paths[name] = roc_file
            print(f"    ROC 曲线: {os.path.basename(roc_file)}")

            pr_file = plot_pr_curves(y_test, result["y_prob"], class_names, name)
            pr_paths[name] = pr_file
            print(f"    PR 曲线:  {os.path.basename(pr_file)}")

    # 指标对比图
    comp_file = plot_metrics_comparison(all_metrics)
    print(f"\n  指标对比图: {os.path.basename(comp_file)}")

    # 训练时间对比
    times = [models[n].training_time for n in models]
    time_file = plot_training_time(list(models.keys()), times)
    print(f"  训练时间图: {os.path.basename(time_file)}")

    # 保存 CSV
    metrics_list = []
    for name, mm in all_metrics.items():
        metrics_list.append({"Model": name, **mm})
    csv_path = save_metrics_csv(metrics_list)
    print(f"  指标 CSV:   {os.path.basename(csv_path)}")

    return {
        "models": models,
        "all_metrics": all_metrics,
        "cm_paths": cm_paths,
        "roc_paths": roc_paths,
        "pr_paths": pr_paths,
    }


def step_5_optimize(prep):
    """超参调优及优化后模型评估。"""
    print_section("Phase 5: 超参数调优")

    X_train, y_train = prep["X_train"], prep["y_train"]
    X_test, y_test = prep["X_test"], prep["y_test"]
    class_names = prep["class_names"]

    # 调优
    tuning_results = run_full_optimization(X_train, y_train)

    # 用最优参数重新训练
    print("\n  [使用最优参数重新训练]")
    tuned_models = {}
    tuned_model_configs = {
        "RandomForest": ("rf", tuning_results["rf"]["best_params"]),
        "XGBoost": ("xgb", tuning_results["xgb"]["best_params"]),
        "LogisticRegression": ("lr", tuning_results["lr"]["best_params"]),
    }

    for name, (mtype, params) in tuned_model_configs.items():
        clean_params = {k: v for k, v in params.items()
                        if k not in ("random_state", "n_jobs", "verbosity", "class_weight", "multi_class")}
        print(f"\n  --- {name} (tuned) ---")
        print(f"    参数: {clean_params}")
        model = create_model(mtype, **clean_params)
        model.fit(X_train, y_train)
        result = model.evaluate(X_test, y_test, class_names)
        scalars = {k: v for k, v in result.items()
                   if isinstance(v, (int, float))}
        print(f"    F1 (Macro):  {scalars.get('f1_macro', 'N/A'):.4f}")
        print(f"    Accuracy:    {scalars.get('accuracy', 'N/A'):.4f}")
        tuned_models[name] = model

    # 评估优化后模型
    print("\n  [优化后评估]")
    tuned_all_metrics = {}
    for name, model in tuned_models.items():
        result = model.evaluate(X_test, y_test, class_names)
        scalars = {k: v for k, v in result.items()
                   if isinstance(v, (int, float))}
        tuned_all_metrics[name] = scalars

        # 混淆矩阵
        cm_file = plot_confusion_matrix(
            result["confusion_matrix"], class_names, f"{name}_tuned",
        )
        print(f"    {name} 混淆矩阵: {os.path.basename(cm_file)}")

    # 调优前后对比图 — 重新训练基线模型获取指标
    from src.models.factory import train_all_models as train_baseline
    baseline_models = train_baseline(
        prep["X_train"], prep["y_train"],
        prep["X_val"], prep["y_val"]
    )
    baseline_metrics = {}
    for name, bm in baseline_models.items():
        res = bm.evaluate(X_test, y_test, class_names)
        scalars = {k: v for k, v in res.items() if isinstance(v, (int, float))}
        baseline_metrics[name] = scalars

    bf_file = plot_before_after_comparison(baseline_metrics, tuned_all_metrics, metric_key="f1_macro")
    print(f"\n  调优前后对比: {os.path.basename(bf_file)}")

    # 保存最优模型
    import joblib
    best_name = max(tuned_all_metrics, key=lambda n: tuned_all_metrics[n].get("f1_macro", 0))
    best_model = tuned_models[best_name]
    best_path = os.path.join(OUTPUT_MODELS_DIR, f"best_model_{best_name}.joblib")
    joblib.dump(best_model, best_path)
    print(f"\n  🏆 最优模型 ({best_name}): {best_path}")
    print(f"     F1 (Macro): {tuned_all_metrics[best_name].get('f1_macro', 0):.4f}")

    return {
        "tuning_results": tuning_results,
        "tuned_models": tuned_models,
        "tuned_all_metrics": tuned_all_metrics,
        "baseline_metrics": baseline_metrics,
        "best_model_name": best_name,
    }


def step_6_interpret(prep, tuned_result):
    """模型可解释性分析。"""
    print_section("Phase 6: 模型可解释性分析")

    X_test = prep["X_test"]
    feature_names = prep["feature_names"]
    class_names = prep["class_names"]

    best_name = tuned_result["best_model_name"]
    best_model = tuned_result["tuned_models"][best_name]

    # 特征重要性
    print(f"\n  [特征重要性 - {best_name}]")
    fi_path = plot_feature_importance(best_model, feature_names)
    if fi_path:
        print(f"    特征重要性图: {os.path.basename(fi_path)}")

    # SHAP 分析
    print(f"\n  [SHAP 分析 - {best_name}]")
    # 对 X_test 采样以加速 SHAP
    sample_size = min(500, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=RANDOM_STATE)
    shap_paths = run_shap_analysis(best_model, X_sample, feature_names, top_features=5)

    # 也查看 XGBoost 的特征重要性（如果 best 是 RF 的话）
    from src.models.factory import create_model
    for mtype in ["rf", "xgb"]:
        m = create_model(mtype)
        if m.name != best_name:
            m.fit(prep["X_train"], prep["y_train"])
            fi_path2 = plot_feature_importance(m, feature_names)
            if fi_path2:
                print(f"    特征重要性图 ({m.name}): {os.path.basename(fi_path2)}")

    # 业务建议
    print(f"\n  [业务建议]")
    report = generate_business_insights(best_model, feature_names, class_names)

    return report


def step_7_summary(baseline_result, tuned_result):
    """汇总所有结果。"""
    print_section("Phase 7: 最终汇总")

    print("\n  📊 基线模型 vs 调优后模型 F1 (Macro) 对比:")
    print(f"  {'模型':<22} {'基线 F1':<12} {'调优后 F1':<12} {'提升':<10}")
    print(f"  {'-'*56}")
    for mname in baseline_result["all_metrics"]:
        bl_f1 = baseline_result["all_metrics"][mname].get("f1_macro", 0)
        tu_f1 = tuned_result["tuned_all_metrics"].get(mname, {}).get("f1_macro", 0)
        imp = tu_f1 - bl_f1
        print(f"  {mname:<22} {bl_f1:<12.4f} {tu_f1:<12.4f} {imp:+.4f}")

    print(f"\n  🏆 最优模型: {tuned_result['best_model_name']}")
    print(f"  📁 所有图表保存在: {OUTPUT_FIGURES_DIR}")
    print(f"  📁 模型保存在:     {OUTPUT_MODELS_DIR}")
    print(f"  📁 结果保存在:     {OUTPUT_RESULTS_DIR}")

    print("\n✨ 管道执行完毕！")


def main():
    """主函数：按顺序执行完整 ML 管道。"""
    print("=" * 70)
    print("  肥胖等级预测 ML Pipeline")
    print("  Python 3.11 + scikit-learn + XGBoost")
    print("=" * 70)

    # Step 0: 环境
    step_0_environment()

    # Step 1: 数据加载
    df = step_1_load_data()

    # Step 2: EDA
    eda_insights = step_2_eda(df)

    # Step 3: 预处理
    prep = step_3_preprocessing(df)

    # Step 4: 基线模型
    baseline_result = step_4_train_baseline(prep)

    # Step 5: 超参调优
    tuned_result = step_5_optimize(prep)

    # Step 6: 可解释性
    report = step_6_interpret(prep, tuned_result)

    # Step 7: 汇总
    step_7_summary(baseline_result, tuned_result)

    return 0


if __name__ == "__main__":
    sys.exit(main())
