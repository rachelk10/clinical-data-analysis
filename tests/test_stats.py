"""Tests for the statistical analysis module."""

import pandas as pd
import pytest

from src.data.generate import generate_patient_data
from src.stats.analysis import (
    LAB_COLS,
    chisquare_categorical,
    correlation_matrix,
    descriptive_stats,
    ttest_groups,
)


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    return generate_patient_data(n=300, seed=0)


class TestDescriptiveStats:
    def test_returns_dataframe(self, sample_df):
        result = descriptive_stats(sample_df)
        assert isinstance(result, pd.DataFrame)

    def test_groups_are_readmission_labels(self, sample_df):
        result = descriptive_stats(sample_df)
        # Index levels correspond to readmitted values (0 and 1)
        assert set(result.index.tolist()).issubset({0, 1})

    def test_all_lab_cols_present(self, sample_df):
        result = descriptive_stats(sample_df)
        for col in LAB_COLS:
            assert col in result.columns.get_level_values(0)


class TestTTestGroups:
    def test_returns_dict_with_required_keys(self, sample_df):
        result = ttest_groups(sample_df, "glucose")
        assert {"column", "t_stat", "p_value", "significant"}.issubset(result.keys())

    def test_p_value_is_float_between_0_and_1(self, sample_df):
        result = ttest_groups(sample_df, "glucose")
        assert isinstance(result["p_value"], float)
        assert 0.0 <= result["p_value"] <= 1.0

    def test_significant_flag_is_bool(self, sample_df):
        result = ttest_groups(sample_df, "creatinine")
        assert isinstance(result["significant"], bool)

    def test_column_name_stored(self, sample_df):
        result = ttest_groups(sample_df, "wbc")
        assert result["column"] == "wbc"

    @pytest.mark.parametrize("col", LAB_COLS)
    def test_all_lab_cols_run_without_error(self, sample_df, col):
        result = ttest_groups(sample_df, col)
        assert "p_value" in result


class TestChiSquareCategorical:
    def test_returns_dict_with_required_keys(self, sample_df):
        result = chisquare_categorical(sample_df, "gender")
        assert {"column", "chi2", "p_value", "dof", "significant"}.issubset(result.keys())

    def test_p_value_in_valid_range(self, sample_df):
        result = chisquare_categorical(sample_df, "diagnosis_category")
        assert 0.0 <= result["p_value"] <= 1.0

    def test_chi2_is_non_negative(self, sample_df):
        result = chisquare_categorical(sample_df, "gender")
        assert result["chi2"] >= 0.0


class TestCorrelationMatrix:
    def test_returns_dataframe(self, sample_df):
        result = correlation_matrix(sample_df)
        assert isinstance(result, pd.DataFrame)

    def test_shape_is_square(self, sample_df):
        result = correlation_matrix(sample_df)
        assert result.shape[0] == result.shape[1]

    def test_diagonal_is_one(self, sample_df):
        result = correlation_matrix(sample_df)
        for col in result.columns:
            assert abs(result.loc[col, col] - 1.0) < 1e-6

    def test_values_within_minus_one_to_one(self, sample_df):
        result = correlation_matrix(sample_df)
        assert (result.values >= -1.0).all()
        assert (result.values <= 1.0).all()
