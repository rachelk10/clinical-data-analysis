"""
Data loading, preprocessing, and train/test split utilities.
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data.generate import generate_patient_data


def load_data(n: int = 800, seed: int = 42) -> pd.DataFrame:
    """Load (or generate) the patient dataset.

    Args:
        n: Number of patients.
        seed: Random seed.

    Returns:
        Raw patient DataFrame.
    """
    return generate_patient_data(n=n, seed=seed)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and encode the raw DataFrame.

    Steps:
        - Drop patient_id (non-informative for modeling).
        - Encode gender and diagnosis_category as integer codes.
        - Fill any remaining NaN values with column medians.

    Args:
        df: Raw patient DataFrame.

    Returns:
        Preprocessed DataFrame ready for feature extraction.
    """
    df = df.copy()

    # Encode binary categorical
    df["gender_enc"] = LabelEncoder().fit_transform(df["gender"])

    # Encode multi-class categorical
    df["diagnosis_enc"] = LabelEncoder().fit_transform(df["diagnosis_category"])

    # Fill nulls with median (defensive — synthetic data should have none)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    return df


def split_data(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "readmitted",
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split DataFrame into train/test feature/target sets.

    Args:
        df: Preprocessed DataFrame.
        feature_cols: Column names to use as features.
        target_col: Name of the binary target column.
        test_size: Fraction reserved for testing.
        seed: Random seed.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X = df[feature_cols].values
    y = df[target_col].values
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
