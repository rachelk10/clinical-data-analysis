"""Tests for the NLP text processing module."""

import numpy as np
import pytest

from src.nlp.text_processor import clean_text, vectorize


class TestCleanText:
    def test_lowercases_input(self):
        result = clean_text("Patient Has FEVER")
        assert result == result.lower()

    def test_removes_digits(self):
        result = clean_text("glucose level 180 mg/dL")
        assert "180" not in result

    def test_removes_punctuation(self):
        result = clean_text("Chest X-ray shows bilateral infiltrates.")
        assert "." not in result
        assert "," not in result

    def test_removes_stopwords(self):
        result = clean_text("the patient is admitted for the procedure")
        assert "the" not in result.split()
        assert "patient" not in result.split()
        assert "admitted" not in result.split()

    def test_returns_string(self):
        result = clean_text("Some clinical note here.")
        assert isinstance(result, str)

    def test_empty_string_input(self):
        result = clean_text("")
        assert result == ""

    def test_keeps_meaningful_medical_terms(self):
        result = clean_text("fever dyspnea creatinine elevated")
        tokens = result.split()
        assert "fever" in tokens or "dyspnea" in tokens or "creatinine" in tokens


class TestVectorize:
    @pytest.fixture
    def sample_texts(self):
        return [
            "fever cough respiratory infection",
            "elevated glucose insulin resistance diabetes",
            "chest pain cardiac troponin ecg",
            "renal failure creatinine dialysis",
            "anemia hemoglobin transfusion fatigue",
        ]

    def test_returns_ndarray_and_vectorizer(self, sample_texts):
        matrix, vectorizer = vectorize(sample_texts)
        assert isinstance(matrix, np.ndarray)

    def test_shape_rows_equals_number_of_texts(self, sample_texts):
        matrix, _ = vectorize(sample_texts, max_features=50)
        assert matrix.shape[0] == len(sample_texts)

    def test_max_features_respected(self, sample_texts):
        matrix, _ = vectorize(sample_texts, max_features=10)
        assert matrix.shape[1] <= 10

    def test_values_are_non_negative(self, sample_texts):
        matrix, _ = vectorize(sample_texts)
        assert (matrix >= 0).all()

    def test_vectorizer_has_feature_names(self, sample_texts):
        _, vectorizer = vectorize(sample_texts)
        names = vectorizer.get_feature_names_out()
        assert len(names) > 0

    def test_single_document(self):
        matrix, vectorizer = vectorize(["fever and cough"], max_features=20)
        assert matrix.shape[0] == 1
