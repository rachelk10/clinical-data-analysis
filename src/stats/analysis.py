"""
Statistical analysis of patient data.

Covers:
- Descriptive statistics (mean / std / median) grouped by readmission status
- Independent-samples t-test for continuous lab values
- Chi-square test for categorical variables
- Pearson correlation matrix of lab values
"""

from typing import Dict, Any

import pandas as pd
from scipy import stats


# Lab value columns used throughout analysis
LAB_COLS = ["age", "bmi", "glucose", "creatinine", "hemoglobin", "wbc"]


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, std, and median of lab values grouped by readmission status.

    Args:
        df: Patient DataFrame (must contain LAB_COLS and 'readmitted').

    Returns:
        DataFrame with MultiIndex columns (statistic x group).
    """
    group = df.groupby("readmitted")[LAB_COLS]
    summary = group.agg(["mean", "std", "median"]).round(3)
    return summary


def ttest_groups(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Run an independent-samples t-test comparing readmitted vs. not-readmitted.

    Args:
        df: Patient DataFrame.
        col: Continuous column to test.

    Returns:
        Dictionary with keys: column, t_stat, p_value, significant (alpha=0.05).
    """
    group0 = df.loc[df["readmitted"] == 0, col].dropna()
    group1 = df.loc[df["readmitted"] == 1, col].dropna()
    t_stat, p_value = stats.ttest_ind(group0, group1, equal_var=False)
    return {
        "column": col,
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_value), 4),
        "significant": bool(p_value < 0.05),
    }


def chisquare_categorical(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Run a chi-square test of independence between a categorical column and readmission.

    Args:
        df: Patient DataFrame.
        col: Categorical column name (e.g., 'gender', 'diagnosis_category').

    Returns:
        Dictionary with keys: column, chi2, p_value, significant.
    """
    contingency = pd.crosstab(df[col], df["readmitted"])
    chi2, p_value, dof, _ = stats.chi2_contingency(contingency)
    return {
        "column": col,
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p_value), 4),
        "dof": dof,
        "significant": bool(p_value < 0.05),
    }


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for lab values.

    Args:
        df: Patient DataFrame.

    Returns:
        Correlation DataFrame (LAB_COLS x LAB_COLS).
    """
    return df[LAB_COLS].corr(method="pearson").round(3)


def run_all_stats(df: pd.DataFrame) -> None:
    """Run and print all statistical analyses.

    Args:
        df: Preprocessed patient DataFrame.
    """
    print("=" * 60)
    print("DESCRIPTIVE STATISTICS (grouped by readmission)")
    print("=" * 60)
    print(descriptive_stats(df).to_string())

    print("\n" + "=" * 60)
    print("T-TESTS: Lab values vs. Readmission")
    print("=" * 60)
    ttest_results = [ttest_groups(df, col) for col in LAB_COLS]
    ttest_df = pd.DataFrame(ttest_results)
    print(ttest_df.to_string(index=False))

    print("\n" + "=" * 60)
    print("CHI-SQUARE TESTS: Categorical vs. Readmission")
    print("=" * 60)
    for col in ["gender", "diagnosis_category"]:
        result = chisquare_categorical(df, col)
        sig = "YES *" if result["significant"] else "no"
        print(
            f"  {col:25s}  chi2={result['chi2']:.4f}  "
            f"p={result['p_value']:.4f}  significant={sig}"
        )

    print("\n" + "=" * 60)
    print("PEARSON CORRELATION MATRIX (lab values)")
    print("=" * 60)
    print(correlation_matrix(df).to_string())
