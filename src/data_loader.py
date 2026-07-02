"""
数据加载与初始清洗：修正列名、修正错误值、设置索引。
"""
import pandas as pd


def load_data(filepath: str) -> pd.DataFrame:
    """
    加载原始 CSV，执行列名和值的修正。

    Returns:
        pd.DataFrame: 清洗后的 DataFrame，id 为索引。
    """
    df = pd.read_csv(filepath)

    # 1. 列名修正
    df.rename(columns={"0be1dad": "Obesity_Level"}, inplace=True)

    # 2. 目标变量值修正
    df["Obesity_Level"] = df["Obesity_Level"].replace("0rmal_Weight", "Normal_Weight")

    # 3. CAEC 中 '0' → 'Never'
    df["CAEC"] = df["CAEC"].replace("0", "Never")

    # 4. CALC 中 '0' → 'Never'
    df["CALC"] = df["CALC"].replace("0", "Never")

    # 5. 设 id 为索引
    df.set_index("id", inplace=True)

    return df


def initial_inspect(df: pd.DataFrame) -> dict:
    """
    返回数据初始概览信息。

    Returns:
        dict: shape, dtypes, missing_count, duplicated_count, target_distribution
    """
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "duplicated_rows": int(df.duplicated().sum()),
        "target_distribution": df["Obesity_Level"].value_counts().to_dict(),
    }
