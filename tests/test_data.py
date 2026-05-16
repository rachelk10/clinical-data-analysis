"""Tests for the data generation and preprocessing modules."""

import numpy as np
import pandas as pd
import pytest

from src.data.generate import generate_patient_data
from src.data.loader import load_data, preprocess, split_data


class TestGeneratePatientData:
    """Tests for generate_patient_data."""

    def test_returns_dataframe(self):
        df = generate_patient_data(n=50)
        assert isinstance(df, pd.DataFrame)

    def test_correct_row_count(self):
        df = generate_patient_data(n=100)
        assert len(df) == 100

    def test_required_columns_present(self):
        expected = {
            "patient_id", "age", "gender", "bmi",
            "glucose", "creatinine", "hemoglobin", "wbc",
            "diagnosis_category", "admission_notes", "readmitted",
        }
        df = generate_patient_data(n=50)
        assert expected.issubset(set(df.columns))

    def test_no_null_values(self):
        df = generate_patient_data(n=100)
        assert df.isnull().sum().sum() == 0

    def test_binary_readmitted_label(self):
        df = generate_patient_data(n=200)
        assert set(df["readmitted"].unique()).issubset({0, 1})

    def test_age_within_bounds(self):
        df = generate_patient_data(n=200)
        assert df["age"].between(18, 95).all()

    def test_reproducible_with_seed(self):
        df1 = generate_patient_data(n=50, seed=7)
        df2 = generate_patient_data(n=50, seed=7)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_produce_different_data(self):
        df1 = generate_patient_data(n=50, seed=1)
        df2 = generate_patient_data(n=50, seed=2)
        assert not df1["glucose"].equals(df2["glucose"])

    def test_valid_diagnosis_categories(self):
        valid = {"pneumonia", "diabetes", "cardiac", "renal", "other"}
        df = generate_patient_data(n=100)
        assert set(df["diagnosis_category"].unique()).issubset(valid)


class TestPreprocess:
    """Tests for preprocess()."""

    def test_adds_encoded_columns(self):
        df = load_data(n=50)
        df_proc = preprocess(df)
        assert "gender_enc" in df_proc.columns
        assert "diagnosis_enc" in df_proc.columns

    def test_no_nulls_after_preprocess(self):
        df = load_data(n=100)
        df_proc = preprocess(df)
        numeric_cols = df_proc.select_dtypes(include=[np.number]).columns
        assert df_proc[numeric_cols].isnull().sum().sum() == 0

    def test_does_not_modify_original(self):
        df = load_data(n=50)
        original_cols = list(df.columns)
        preprocess(df)
        assert list(df.columns) == original_cols


class TestSplitData:
    """Tests for split_data()."""

    def test_split_shapes(self):
        df = preprocess(load_data(n=200))
        feature_cols = ["age", "bmi", "glucose", "creatinine", "gender_enc"]
        X_train, X_test, y_train, y_test = split_data(df, feature_cols)
        assert len(X_train) + len(X_test) == 200
        assert len(y_train) == len(X_train)
        assert len(y_test) == len(X_test)

    def test_stratification_preserves_class_ratio(self):
        df = preprocess(load_data(n=400))
        feature_cols = ["age", "glucose"]
        X_train, X_test, y_train, y_test = split_data(df, feature_cols, test_size=0.2)
        overall_rate = df["readmitted"].mean()
        train_rate = y_train.mean()
        test_rate = y_test.mean()
        assert abs(train_rate - overall_rate) < 0.05
        assert abs(test_rate - overall_rate) < 0.05
