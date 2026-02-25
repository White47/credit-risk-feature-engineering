import pandas as pd
import numpy as np


def construct_features(df):
    df = df.copy()
    
    # 1. 关键：收入是否缺失（不再是 HasIncome！）
    df['IncomeMissing'] = (df['MonthlyIncome'] == -1).astype(int)
    
    # 2. 高风险组合：逾期 + 高负债
    df['HighRisk'] = (
        (df['NumberOfTimes90DaysLate'] > 0) & 
        (df['DebtRatio'] > 0.5)
    ).astype(int)
    
    # 3. 异常信用利用率（>1 视为欺诈信号）
    df['HighUtilization'] = (df['RevolvingUtilizationOfUnsecuredLines'] > 1).astype(int)
    
    # 4. 年轻高负债（<30岁 且 负债比>0.8）
    df['YoungHighDebt'] = ((df['age'] < 30) & (df['DebtRatio'] > 0.8)).astype(int)
    
    # 5. 严重逾期（90天逾期>3次）
    df['SevereLate'] = (df['NumberOfTimes90DaysLate'] > 3).astype(int)
    
    # 6. 交互特征：收入缺失 + 高负债
    df['MissingIncome_HighDebt'] = (
        (df['MonthlyIncome'] == -1) & 
        (df['DebtRatio'] > 0.5)
    ).astype(int)
    
    return df


def target_encoding(df, categorical_cols, target_col):
    """
    对指定分类列进行 Target Encoding
    df: 包含特征和目标列的完整 DataFrame
    categorical_cols: 要编码的列名列表
    target_col: 目标列名（如 'SeriousDlqin2yrs'）
    """
    if target_col not in df.columns:
        raise ValueError(f"目标列 '{target_col}' 不存在于数据中。可用列: {list(df.columns)}")
    
    df = df.copy()  # 避免修改原数据
    
    for col in categorical_cols:
        if col not in df.columns:
            print(f"警告: 列 '{col}' 不存在，跳过编码。")
            continue
        # 计算每个类别的目标均值
        mean_encoding = df.groupby(col)[target_col].mean()
        # 映射到新列
        df[col + '_target_enc'] = df[col].map(mean_encoding)
    
    return df  # ✅ 关键！必须返回 DataFrame