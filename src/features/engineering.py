"""
Feature engineering utilities.

Transforms the preprocessed patient DataFrame into a numeric feature matrix
ready for machine learning:
1. Flag abnormal lab values (binary indicator features)
2. Normalize continuous features with StandardScaler
3. Combine structured features with NLP (TF-IDF) features
"""

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.preprocessing import StandardScaler


# Reference ranges for lab abnormality flags
_LAB_RANGES = {
    "glucose":     (70.0, 140.0),   # mg/dL fasting
    "creatinine":  (0.6, 1.2),      # mg/dL
    "hemoglobin":  (12.0, 17.5),    # g/dL (mixed sex threshold)
    "wbc":         (4.5, 11.0),     # 10^3/µL
}


def add_lab_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add binary columns flagging whether each lab value is outside normal range.

    New columns: glucose_flag, creatinine_flag, hemoglobin_flag, wbc_flag.

    Args:
        df: Patient DataFrame containing the lab value columns.

    Returns:
        DataFrame with four additional flag columns (does not modify in place).
    """
    df = df.copy()
    for col, (low, high) in _LAB_RANGES.items():
        df[f"{col}_flag"] = ((df[col] < low) | (df[col] > high)).astype(int)
    return df


def normalize_features(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, StandardScaler]:
    """Z-score normalize the specified continuous columns.

    Args:
        df: DataFrame whose columns will be scaled.
        cols: List of column names to normalize.

    Returns:
        Tuple of (scaled DataFrame copy, fitted StandardScaler).
    """
    df = df.copy()
    scaler = StandardScaler()
    df[cols] = scaler.fit_transform(df[cols])
    return df, scaler


def build_feature_matrix(
    df: pd.DataFrame,
    tfidf_matrix: np.ndarray,
    structured_cols: list[str],
) -> np.ndarray:
    """Horizontally stack structured numeric features and TF-IDF text features.

    Args:
        df: DataFrame containing structured_cols (already normalized).
        tfidf_matrix: Dense ndarray of shape (n_samples, n_tfidf_features).
        structured_cols: Column names to pull from df.

    Returns:
        Combined feature matrix of shape (n_samples, n_structured + n_tfidf).
    """
    structured = df[structured_cols].values.astype(float)

    # Accept either dense ndarray or sparse matrix
    if issparse(tfidf_matrix):
        tfidf_dense = tfidf_matrix.toarray()
    else:
        tfidf_dense = tfidf_matrix

    return np.hstack([structured, tfidf_dense])
