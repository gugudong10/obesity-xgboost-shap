"""
全局配置：路径、特征列表、模型超参搜索空间、随机种子。
"""
import os

# ── 路径配置 ────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(BASE_DIR, "obesity_level.csv")
OUTPUT_FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")
OUTPUT_MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
OUTPUT_RESULTS_DIR = os.path.join(BASE_DIR, "outputs", "results")

# ── 随机种子 ────────────────────────────────────────────
RANDOM_STATE = 42

# ── 特征分组 ────────────────────────────────────────────
NUMERIC_FEATURES = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
BINARY_FEATURES = ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]
CATEGORICAL_FEATURES = ["Gender", "CAEC", "CALC", "MTRANS"]
TARGET_COLUMN = "Obesity_Level"
ID_COLUMN = "id"

# 构造特征（将在预处理中生成）
ENGINEERED_FEATURES = ["BMI", "BMIAct", "Diet_Score", "Sedentary_Score"]

# ── 有序类别列及顺序 ───────────────────────────────────
ORDERED_CATEGORIES = {
    "CAEC": ["Never", "Sometimes", "Frequently", "Always"],
    "CALC": ["Never", "Sometimes", "Frequently", "Always"],
}

# 目标类别顺序（用于编码一致性和展示）
CLASS_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]

# ── 数据拆分比例 ────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ── 交叉验证 ────────────────────────────────────────────
N_FOLDS = 5

# ── 异常值处理 ──────────────────────────────────────────
WINSORIZE_LIMITS = (0.01, 0.01)  # 1%/99% 分位数盖帽

# ── 随机森林超参搜索空间 (RandomizedSearchCV) ──────────
RF_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_depth": [5, 10, 15, 20, 25, 30, 35, 40, None],
    "min_samples_split": [2, 5, 10, 15, 20],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", "log2", None],
}

# ── XGBoost 超参搜索空间 (Optuna / RandomizedSearchCV) ─
XGB_PARAM_DISTRIBUTIONS = {
    "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2, 0.3],
    "max_depth": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    "n_estimators": [50, 100, 150, 200, 300, 400, 500],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7, 10],
    "gamma": [0, 0.1, 0.5, 1, 3, 5],
}

# ── 逻辑回归超参搜索空间 (GridSearchCV) ────────────────
LR_PARAM_GRID = {
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "solver": ["lbfgs", "saga"],
    "max_iter": [1000, 2000, 3000],
}

# ── 可视化 ──────────────────────────────────────────────
PLOT_STYLE = "whitegrid"
FIGURE_DPI = 300
PLOT_FONT_SIZE = 10  # 适合 A4 Word 文档

# ── Nature-Figure 调色板 ─────────────────────────────────
PALETTE = {
    "blue_main":      "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1":   "#F6CFCB",
    "red_2":   "#E9A6A1",
    "red_strong": "#B64342",
    "neutral_light": "#CFCECE",
    "neutral_mid":   "#767676",
    "neutral_dark":  "#4D4D4D",
    "neutral_black": "#272727",
    "gold":   "#FFD700",
    "teal":   "#42949E",
    "violet": "#9A4D8E",
}

DEFAULT_COLORS = [
    PALETTE["blue_main"],
    PALETTE["green_3"],
    PALETTE["red_strong"],
    PALETTE["teal"],
    PALETTE["violet"],
    PALETTE["neutral_light"],
]

# ── 导出格式 ─────────────────────────────────────────────
EXPORT_FORMATS = ["svg", "png"]  # SVG 可编辑矢量 + PNG 预览
