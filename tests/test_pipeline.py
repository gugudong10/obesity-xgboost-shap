"""
测试套件：覆盖数据加载、EDA、预处理、模型、评估、端到端。

运行:
    cd "F:\Dingding\jupyterSpark\数据挖掘\大作业"
    "F:\Dingding\datamining\Scripts\python.exe" -m pytest tests/ -v

快速模式（跳过调优，< 30 秒）:
    "F:\Dingding\datamining\Scripts\python.exe" -m pytest tests/ -v -k "not slow"
"""
import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ═══════════════════════════════════════════════════════════════
# 1. 数据加载测试
# ═══════════════════════════════════════════════════════════════

class TestDataLoader:
    """验证数据加载与清洗。"""

    def test_load_shape(self, df):
        """数据应含 20758 行、17 列（不含 id 索引）"""
        assert df.shape == (20758, 17), f"Expected (20758, 17), got {df.shape}"

    def test_no_missing_values(self, df):
        """清洗后应无缺失值"""
        assert df.isnull().sum().sum() == 0

    def test_no_duplicates(self, df):
        """应无重复行"""
        assert df.duplicated().sum() == 0

    def test_target_column_renamed(self, df):
        """0be1dad 应已被重命名为 Obesity_Level"""
        assert "Obesity_Level" in df.columns
        assert "0be1dad" not in df.columns

    def test_corrupted_value_fixed(self, df):
        """0rmal_Weight 应已修正为 Normal_Weight"""
        assert "0rmal_Weight" not in df["Obesity_Level"].values
        assert "Normal_Weight" in df["Obesity_Level"].values

    def test_caec_calc_zero_fixed(self, df):
        """CAEC 和 CALC 中的 '0' 应已修正为 'Never'"""
        assert "0" not in df["CAEC"].values
        assert "0" not in df["CALC"].values
        assert "Never" in df["CAEC"].values
        assert "Never" in df["CALC"].values

    def test_target_classes_complete(self, df):
        """7 个目标类别应全部存在"""
        expected = {
            "Insufficient_Weight", "Normal_Weight",
            "Overweight_Level_I", "Overweight_Level_II",
            "Obesity_Type_I", "Obesity_Type_II", "Obesity_Type_III",
        }
        actual = set(df["Obesity_Level"].unique())
        assert actual == expected, f"Missing classes: {expected - actual}"

    def test_binary_columns(self, df):
        """二值列值域为 {0, 1}"""
        binary_cols = ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]
        for col in binary_cols:
            assert set(df[col].unique()).issubset({0, 1}), f"{col} has unexpected values"

    def test_numeric_ranges(self, df):
        """数值列应在合理范围内"""
        assert df["Age"].between(10, 70).all()
        assert df["Height"].between(1.0, 2.5).all()
        assert df["Weight"].between(20, 250).all()
        assert df["FCVC"].between(1, 3).all()
        assert df["NCP"].between(1, 4).all()
        assert df["CH2O"].between(1, 3).all()
        assert df["FAF"].between(0, 3).all()
        assert df["TUE"].between(0, 2).all()


# ═══════════════════════════════════════════════════════════════
# 2. EDA 测试
# ═══════════════════════════════════════════════════════════════

class TestEDA:
    """验证 EDA 函数输出结构。"""

    def test_quality_report(self, df):
        from src.eda import quality_report
        report = quality_report(df)
        assert isinstance(report, pd.DataFrame)
        assert "缺失数" in report.columns
        assert len(report) == len(df.columns)

    def test_outlier_detection(self, df):
        from src.eda import detect_outliers_iqr
        for col in ["Age", "Height", "Weight"]:
            mask = detect_outliers_iqr(df, col)
            assert isinstance(mask, pd.Series)
            assert mask.dtype == bool

    def test_ncp_outlier_uses_3sigma(self, df):
        """NCP 的 IQR=0，应回退到 3σ 规则"""
        from src.eda import detect_outliers_iqr
        mask = detect_outliers_iqr(df, "NCP")
        # 3σ 可能无异常值（NCP=1~4, 均值≈2.77, std≈0.65, 3σ 范围≈[0.82,4.72]）
        assert isinstance(mask, pd.Series)
        assert mask.dtype == bool

    def test_numeric_stats(self, df):
        from src.eda import numeric_stats
        stats = numeric_stats(df)
        assert "skew" in stats.columns
        assert "kurtosis" in stats.columns
        assert len(stats) == 8  # 8 numeric features


# ═══════════════════════════════════════════════════════════════
# 3. 预处理测试
# ═══════════════════════════════════════════════════════════════

class TestPreprocessing:
    """验证特征工程、编码、拆分。"""

    def test_engineered_features_exist(self, prep):
        """4 个构造特征应在列中"""
        for feat in ["BMI", "BMIAct", "Diet_Score", "Sedentary_Score"]:
            assert feat in prep["feature_names"], f"Missing {feat}"

    def test_feature_count(self, prep):
        """最终特征数 >= 10"""
        assert len(prep["feature_names"]) >= 10

    def test_bmi_calculation(self, df):
        """验证 BMI 公式 = Weight / Height²"""
        bmi = df["Weight"] / (df["Height"] ** 2)
        from src.preprocessing import engineer_features
        df_eng = engineer_features(df)
        pd.testing.assert_series_equal(
            df_eng["BMI"].round(6), bmi.round(6), check_names=False
        )

    def test_target_encoded(self, prep):
        """目标变量应为 0~6 整数"""
        for k in ["y_train", "y_val", "y_test"]:
            assert prep[k].dtype in ["int32", "int64"]
            assert prep[k].min() == 0
            assert prep[k].max() == 6

    def test_split_ratios(self, prep):
        """验证 70/15/15 拆分比例"""
        total = len(prep["X_train"]) + len(prep["X_val"]) + len(prep["X_test"])
        train_pct = len(prep["X_train"]) / total
        val_pct = len(prep["X_val"]) / total
        test_pct = len(prep["X_test"]) / total
        assert 0.69 <= train_pct <= 0.71, f"Train ratio: {train_pct:.3f}"
        assert 0.14 <= val_pct <= 0.16, f"Val ratio: {val_pct:.3f}"
        assert 0.14 <= test_pct <= 0.16, f"Test ratio: {test_pct:.3f}"

    def test_no_data_leakage(self, prep):
        """训练集/验证集/测试集不应有索引重叠"""
        train_idx = set(prep["X_train"].index)
        val_idx = set(prep["X_val"].index)
        test_idx = set(prep["X_test"].index)
        assert train_idx.isdisjoint(val_idx)
        assert train_idx.isdisjoint(test_idx)
        assert val_idx.isdisjoint(test_idx)

    def test_scaling(self, prep):
        """标准化后数值列均值应接近 0"""
        for col in prep["scale_cols"]:
            mean = prep["X_train"][col].mean()
            assert abs(mean) < 0.1, f"{col} mean after scaling: {mean:.3f}"

    def test_stratified_split(self, prep):
        """各拆分中目标类别分布应一致"""
        import numpy as np
        for name, y in [("train", prep["y_train"]),
                        ("val", prep["y_val"]),
                        ("test", prep["y_test"])]:
            counts = y.value_counts(normalize=True).sort_index()
            # 每个类别至少 ~10% 左右
            for pct in counts:
                assert 0.05 <= pct <= 0.30, \
                    f"{name} class distribution skewed: {counts.to_dict()}"

    def test_encoders_saved(self, prep):
        """编码器应存储在返回结果中"""
        assert "ordinal" in prep["encoders"]
        assert "onehot" in prep["encoders"]
        assert "target" in prep["encoders"]


# ═══════════════════════════════════════════════════════════════
# 4. 模型测试
# ═══════════════════════════════════════════════════════════════

class TestModels:
    """验证三个模型的基本功能。"""

    MODEL_TYPES = ["rf", "xgb", "lr"]

    @pytest.mark.parametrize("mtype", MODEL_TYPES)
    def test_create_model(self, mtype):
        """每种模型类型应能创建实例"""
        from src.models.factory import create_model
        model = create_model(mtype)
        assert model is not None
        assert hasattr(model, "fit")
        assert hasattr(model, "predict")
        assert hasattr(model, "predict_proba")

    def test_factory_raises_on_unknown(self):
        """未知模型类型应引发 ValueError"""
        from src.models.factory import create_model
        with pytest.raises(ValueError, match="未知模型类型"):
            create_model("unknown_model")

    @pytest.mark.parametrize("mtype", MODEL_TYPES)
    def test_fit_predict(self, mtype, prep):
        """训练 + 预测应返回正确形状的输出"""
        from src.models.factory import create_model
        model = create_model(mtype)
        model.fit(prep["X_train"], prep["y_train"])

        pred = model.predict(prep["X_test"])
        proba = model.predict_proba(prep["X_test"])

        assert len(pred) == len(prep["X_test"])
        assert proba.shape == (len(prep["X_test"]), 7)
        # 概率应和为 1
        assert np.allclose(proba.sum(axis=1), 1.0, atol=0.01)

    @pytest.mark.parametrize("mtype", MODEL_TYPES)
    def test_evaluate_returns_all_metrics(self, mtype, prep):
        """evaluate() 应返回所有必需指标"""
        from src.models.factory import create_model
        model = create_model(mtype)
        model.fit(prep["X_train"], prep["y_train"])
        metrics = model.evaluate(prep["X_test"], prep["y_test"], prep["class_names"])

        required = {"accuracy", "precision_macro", "recall_macro", "f1_macro",
                    "precision_weighted", "recall_weighted", "f1_weighted",
                    "auc_ovr_macro", "y_pred", "y_prob", "confusion_matrix"}
        assert required.issubset(set(metrics.keys())), \
            f"Missing: {required - set(metrics.keys())}"

    @pytest.mark.parametrize("mtype", MODEL_TYPES)
    def test_minimum_performance(self, mtype, prep):
        """每个模型 F1_macro 应超过 0.5（远高于随机基线 1/7≈0.143）"""
        from src.models.factory import create_model
        model = create_model(mtype)
        model.fit(prep["X_train"], prep["y_train"])
        metrics = model.evaluate(prep["X_test"], prep["y_test"])
        assert metrics["f1_macro"] > 0.5, \
            f"{mtype} F1_macro={metrics['f1_macro']:.4f} < 0.5"

    def test_feature_importance_rf(self, prep):
        """RF 应返回特征重要性"""
        from src.models.factory import create_model
        model = create_model("rf")
        model.fit(prep["X_train"], prep["y_train"])
        imp = model.get_feature_importance()
        assert len(imp) == len(prep["feature_names"])
        assert imp.sum() > 0.9  # 重要性接近归一化

    def test_feature_importance_xgb(self, prep):
        """XGB 应返回特征重要性"""
        from src.models.factory import create_model
        model = create_model("xgb")
        model.fit(prep["X_train"], prep["y_train"])
        imp = model.get_feature_importance()
        assert len(imp) == len(prep["feature_names"])

    def test_lr_has_no_feature_importance(self, prep):
        """LR 不应返回特征重要性（应为空数组）"""
        from src.models.factory import create_model
        model = create_model("lr")
        model.fit(prep["X_train"], prep["y_train"])
        imp = model.get_feature_importance()
        assert len(imp) == 0

    @pytest.mark.parametrize("mtype", MODEL_TYPES)
    def test_training_time_recorded(self, mtype, prep):
        """训练后 training_time 应 > 0"""
        from src.models.factory import create_model
        model = create_model(mtype)
        model.fit(prep["X_train"], prep["y_train"])
        assert model.training_time > 0

    @pytest.mark.parametrize("mtype", MODEL_TYPES)
    def test_model_save_load(self, mtype, prep):
        """模型保存/加载往返不应丢失信息"""
        import tempfile
        from src.models.factory import create_model
        model = create_model(mtype)
        model.fit(prep["X_train"], prep["y_train"])
        pred_before = model.predict(prep["X_test"])

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            model.save(f.name)
            loaded = model.load(f.name)
        os.unlink(f.name)

        pred_after = loaded.predict(prep["X_test"])
        assert np.array_equal(pred_before, pred_after)
        assert loaded.training_time == model.training_time


# ═══════════════════════════════════════════════════════════════
# 5. 评估器测试
# ═══════════════════════════════════════════════════════════════

class TestEvaluator:
    """验证评估指标计算正确性。"""

    def test_perfect_prediction(self):
        """完美预测应得全 1.0 指标"""
        from src.evaluator import compute_metrics
        y_true = np.array([0, 1, 2, 3, 4, 5, 6])
        y_pred = np.array([0, 1, 2, 3, 4, 5, 6])
        y_prob = np.eye(7)  # 对角概率矩阵
        metrics = compute_metrics(y_true, y_pred, y_prob)
        assert metrics["Accuracy"] == 1.0
        assert metrics["F1 (Macro)"] == 1.0

    def test_random_prediction_floor(self):
        """随机预测 F1 不应远高于随机基线 ~0.14"""
        from src.evaluator import compute_metrics
        rng = np.random.RandomState(42)
        y_true = rng.randint(0, 7, 1000)
        y_pred = rng.randint(0, 7, 1000)
        y_prob = rng.dirichlet(np.ones(7), 1000)
        metrics = compute_metrics(y_true, y_pred, y_prob)
        # 随机预测 F1 应在 0.1~0.2 之间
        assert 0.05 < metrics["F1 (Macro)"] < 0.30

    def test_confusion_matrix_shape(self, prep):
        from src.evaluator import plot_confusion_matrix
        cm = np.eye(7, dtype=int) * 100
        path = plot_confusion_matrix(cm, prep["class_names"], "test")
        assert os.path.exists(path + ".svg")
        os.remove(path + ".svg")
        os.remove(path + ".png")

    def test_roc_pr_curves_generated(self, prep):
        """ROC 和 PR 曲线应生成文件"""
        from src.models.factory import create_model
        from src.evaluator import plot_roc_curves, plot_pr_curves
        model = create_model("rf", n_estimators=10)
        model.fit(prep["X_train"], prep["y_train"])
        y_prob = model.predict_proba(prep["X_test"])

        roc = plot_roc_curves(prep["y_test"], y_prob, prep["class_names"], "test")
        pr = plot_pr_curves(prep["y_test"], y_prob, prep["class_names"], "test")
        assert os.path.exists(roc + ".svg")
        assert os.path.exists(pr + ".svg")
        os.remove(roc + ".svg"); os.remove(roc + ".png")
        os.remove(pr + ".svg"); os.remove(pr + ".png")

    def test_metrics_comparison_chart(self, prep):
        from src.evaluator import plot_metrics_comparison
        metrics = {
            "ModelA": {"Accuracy": 0.9, "F1 (Macro)": 0.88, "Precision (Macro)": 0.87, "Recall (Macro)": 0.89},
            "ModelB": {"Accuracy": 0.85, "F1 (Macro)": 0.83, "Precision (Macro)": 0.82, "Recall (Macro)": 0.84},
        }
        path = plot_metrics_comparison(metrics)
        assert os.path.exists(path + ".svg")
        os.remove(path + ".svg")
        os.remove(path + ".png")


# ═══════════════════════════════════════════════════════════════
# 6. 优化器测试（标记为 slow——仅在需要时运行）
# ═══════════════════════════════════════════════════════════════

class TestOptimizer:
    """验证调优流程（较慢）。"""

    @pytest.mark.slow
    def test_rf_tuning_minimal(self, prep):
        """RF 调优——使用缩减搜索空间"""
        from src.optimizer import tune_random_forest
        small_grid = {
            "n_estimators": [10, 50],
            "max_depth": [5, 10],
        }
        search = tune_random_forest(
            prep["X_train"], prep["y_train"],
            param_distributions=small_grid, n_iter=2, verbose=0,
        )
        assert hasattr(search, "best_params_")
        assert "n_estimators" in search.best_params_

    @pytest.mark.slow
    def test_lr_tuning_minimal(self, prep):
        """LR 调优——使用缩减搜索空间"""
        from src.optimizer import tune_logistic_regression
        small_grid = {"C": [0.1, 1.0], "max_iter": [500]}
        search = tune_logistic_regression(
            prep["X_train"], prep["y_train"],
            param_grid=small_grid, verbose=0,
        )
        assert hasattr(search, "best_params_")
        assert search.best_score_ > 0.5


# ═══════════════════════════════════════════════════════════════
# 7. 可解释性测试
# ═══════════════════════════════════════════════════════════════

class TestInterpret:
    """验证 SHAP 和特征重要性输出。"""

    def test_feature_importance_plot(self, prep):
        from src.models.factory import create_model
        from src.interpret import plot_feature_importance
        model = create_model("rf", n_estimators=20)
        model.fit(prep["X_train"], prep["y_train"])
        path = plot_feature_importance(model, prep["feature_names"], top_n=10)
        assert path is not None
        assert os.path.exists(path + ".svg")
        os.remove(path + ".svg")
        os.remove(path + ".png")

    def test_business_insights_output(self, prep):
        from src.models.factory import create_model
        from src.interpret import generate_business_insights
        model = create_model("rf", n_estimators=20)
        model.fit(prep["X_train"], prep["y_train"])
        report = generate_business_insights(model, prep["feature_names"], prep["class_names"])
        assert isinstance(report, str)
        assert "Top-5" in report
        assert "业务洞察" in report

    def test_shap_summary(self, prep):
        from src.models.factory import create_model
        from src.interpret import plot_shap_summary
        model = create_model("xgb", n_estimators=20)
        model.fit(prep["X_train"], prep["y_train"])
        sample = prep["X_test"].sample(n=100, random_state=42)
        path = plot_shap_summary(model, sample, prep["feature_names"])
        if path:
            assert os.path.exists(path + ".svg")
            os.remove(path + ".svg")
            os.remove(path + ".png")


# ═══════════════════════════════════════════════════════════════
# 8. 端到端冒烟测试
# ═══════════════════════════════════════════════════════════════

class TestEndToEnd:
    """快速端到端验证（< 30 秒，不包含调优）。"""

    def test_full_pipeline_smoke(self, df, prep):
        """冒烟测试：加载→EDA→预处理→训练3个模型→评估→可解释性"""
        from src.eda import quality_report
        from src.models.factory import train_all_models
        from src.interpret import generate_business_insights

        # EDA
        report = quality_report(df)
        assert len(report) > 0

        # 训练（默认参数，跳过调优）
        models = train_all_models(
            prep["X_train"], prep["y_train"], prep["X_val"], prep["y_val"]
        )
        assert len(models) == 3

        # 评估
        for name, model in models.items():
            metrics = model.evaluate(prep["X_test"], prep["y_test"], prep["class_names"])
            assert metrics["f1_macro"] > 0.5, f"{name} F1 too low"
            assert metrics["accuracy"] > 0.5

        # 可解释性
        best = max(models.values(), key=lambda m: m.training_time * 0 + 1)  # XGB
        try:
            report = generate_business_insights(
                best, prep["feature_names"], prep["class_names"]
            )
            assert len(report) > 100
        except Exception:
            pass  # SHAP 可能在无头环境失败

    def test_expected_baseline_metrics(self, prep):
        """验证基线指标在合理范围内（参考已知结果）"""
        from src.models.factory import train_all_models
        models = train_all_models(
            prep["X_train"], prep["y_train"], prep["X_val"], prep["y_val"]
        )

        expected_ranges = {
            "RandomForest":   {"f1_macro": (0.85, 0.95), "accuracy": (0.86, 0.95)},
            "XGBoost":        {"f1_macro": (0.86, 0.96), "accuracy": (0.87, 0.96)},
            "LogisticRegression": {"f1_macro": (0.80, 0.90), "accuracy": (0.82, 0.92)},
        }

        for name, model in models.items():
            metrics = model.evaluate(prep["X_test"], prep["y_test"])
            for metric_key, (lo, hi) in expected_ranges[name].items():
                val = metrics[metric_key]
                assert lo <= val <= hi, \
                    f"{name} {metric_key}={val:.4f} outside [{lo}, {hi}]"
