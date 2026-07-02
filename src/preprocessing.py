"""
数据预处理：特征工程、异常值处理、编码、标准化、数据集拆分。
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split

from src.config import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN, ID_COLUMN, CLASS_ORDER,
    ORDERED_CATEGORIES, ENGINEERED_FEATURES,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_STATE,
)


# ═══════════════════════════════════════════════════════════════
# 特征工程
# ═══════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    构造 4 个新特征：
      - BMI          = Weight / Height²
      - BMIAct       = BMI × FAF  (BMI-活动交互项)
      - Diet_Score   = (FCVC/3)*0.5 + ((4-NCP)/3)*0.3 + (¬FAVC→1)*0.2
      - Sedentary_Score = TUE + (1 - FAF)  (久坐综合评分)
    """
    df = df.copy()

    df["BMI"] = df["Weight"] / (df["Height"] ** 2)

    df["BMIAct"] = df["BMI"] * df["FAF"]

    df["Diet_Score"] = (
        (df["FCVC"] / 3) * 0.5 +
        ((4 - df["NCP"]) / 3) * 0.3 +
        ((1 - df["FAVC"]) * 0.2)  # FAVC=0（不常吃高热量）加分
    )

    df["Sedentary_Score"] = df["TUE"] + (1 - df["FAF"])

    return df


# ═══════════════════════════════════════════════════════════════
# 编码
# ═══════════════════════════════════════════════════════════════

def encode_features(df: pd.DataFrame) -> tuple:
    """
    类别特征编码：
      - CAEC, CALC: 有序 → OrdinalEncoder
      - Gender, MTRANS: 无序 → OneHotEncoder
      - 目标变量: LabelEncoder（按 CLASS_ORDER 保证一致性）
      - 二值特征保持原样

    Returns:
        (df_encoded, encoders_dict)
    """
    df_enc = df.copy()
    encoders = {}

    # 有序类别编码
    ord_cols = [c for c in ["CAEC", "CALC"] if c in df_enc.columns]
    if ord_cols:
        ord_categories = [ORDERED_CATEGORIES[c] for c in ord_cols]
        oe = OrdinalEncoder(categories=ord_categories)
        df_enc[ord_cols] = oe.fit_transform(df_enc[ord_cols])
        encoders["ordinal"] = oe
        encoders["ordinal_cols"] = ord_cols

    # 无序类别 OneHot 编码
    ohe_cols = [c for c in ["Gender", "MTRANS"] if c in df_enc.columns]
    if ohe_cols:
        ohe = OneHotEncoder(sparse_output=False, drop="first")
        ohe_data = ohe.fit_transform(df_enc[ohe_cols])
        ohe_names = ohe.get_feature_names_out(ohe_cols)
        ohe_df = pd.DataFrame(ohe_data, columns=ohe_names, index=df_enc.index)
        df_enc = pd.concat([df_enc.drop(columns=ohe_cols), ohe_df], axis=1)
        encoders["onehot"] = ohe
        encoders["onehot_cols"] = ohe_cols
        encoders["onehot_names"] = list(ohe_names)

    # 目标变量编码
    le = LabelEncoder()
    le.fit(CLASS_ORDER)  # 固定类别顺序
    df_enc[TARGET_COLUMN + "_Encoded"] = le.transform(df_enc[TARGET_COLUMN])
    encoders["target"] = le

    return df_enc, encoders


# ═══════════════════════════════════════════════════════════════
# 标准化
# ═══════════════════════════════════════════════════════════════

def scale_features(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame,
                   numeric_cols: list) -> tuple:
    """
    对数值列做 Z-score 标准化。仅在训练集上拟合 scaler。
    Returns: (X_train_scaled, X_val_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_val_scaled[numeric_cols] = scaler.transform(X_val[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# ═══════════════════════════════════════════════════════════════
# 数据集拆分
# ═══════════════════════════════════════════════════════════════

def split_data(df: pd.DataFrame,
               target_col: str = TARGET_COLUMN + "_Encoded",
               train_ratio: float = TRAIN_RATIO,
               val_ratio: float = VAL_RATIO,
               test_ratio: float = TEST_RATIO,
               random_state: int = RANDOM_STATE) -> tuple:
    """
    分层抽样拆分：train / val / test。
    返回: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    X = df.drop(columns=[TARGET_COLUMN, TARGET_COLUMN + "_Encoded"], errors="ignore")
    y = df[target_col]

    # 先拆 train + temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=val_ratio + test_ratio,
        stratify=y,
        random_state=random_state,
    )
    # temp 拆为 val + test
    val_frac = val_ratio / (val_ratio + test_ratio)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=1 - val_frac,
        stratify=y_temp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ═══════════════════════════════════════════════════════════════
# 完整预处理管道
# ═══════════════════════════════════════════════════════════════

def run_preprocessing_pipeline(df: pd.DataFrame) -> dict:
    """
    执行完整预处理管道：
      特征工程 → 异常值处理 → 编码 → 拆分 → 标准化

    Returns:
        dict: {
            X_train, X_val, X_test, y_train, y_val, y_test,
            encoders, scaler, feature_names, class_names
        }
    """
    print("  [1/5] 特征工程 (BMI, BMIAct, Diet_Score, Sedentary_Score)...")
    df = engineer_features(df)
    print(f"        新特征: {ENGINEERED_FEATURES}")

    print("  [2/5] 类别编码...")
    df_enc, encoders = encode_features(df)
    print(f"        OrdinalEncoder: {encoders.get('ordinal_cols', [])}")
    print(f"        OneHotEncoder: {encoders.get('onehot_cols', [])}")

    print("  [3/5] 数据集拆分 (70/15/15, stratified)...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_enc)

    print("  [4/5] 异常值处理 (Age winsorization 1%/99%, fit on train only)...")
    age_lower = X_train["Age"].quantile(0.01)
    age_upper = X_train["Age"].quantile(0.99)
    for _split in (X_train, X_val, X_test):
        _split["Age"] = _split["Age"].clip(lower=age_lower, upper=age_upper)
    print(f"        Age 裁剪边界: [{age_lower:.2f}, {age_upper:.2f}]")

    # 确定需要标准化的列（原始数值特征 + 构造特征）
    core_scale_cols = NUMERIC_FEATURES.copy() + ENGINEERED_FEATURES.copy()
    scale_cols = [c for c in core_scale_cols if c in X_train.columns]

    print(f"        数值缩放列数: {len(scale_cols)}")

    print("  [5/5] 标准化 (StandardScaler)...")
    X_train, X_val, X_test, scaler = scale_features(X_train, X_val, X_test, scale_cols)

    feature_names = list(X_train.columns)
    print(f"        最终特征数: {len(feature_names)}")
    print(f"        训练集: {X_train.shape[0]} 样本")
    print(f"        验证集: {X_val.shape[0]} 样本")
    print(f"        测试集: {X_test.shape[0]} 样本")

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "encoders": encoders,
        "scaler": scaler,
        "feature_names": feature_names,
        "class_names": CLASS_ORDER,
        "scale_cols": scale_cols,
    }
