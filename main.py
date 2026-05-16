"""
Clinical Data Analysis — End-to-End Pipeline
============================================
Entry point that orchestrates:
  1. Data generation
  2. Statistical analysis & hypothesis testing
  3. NLP: text cleaning, TF-IDF vectorization, top-term analysis
  4. Feature engineering: lab flags + normalization + combined matrix
  5. Model training (Logistic Regression, Random Forest) + evaluation

Run:
    python main.py
"""

import numpy as np

from src.data.loader import load_data, preprocess, split_data
from src.features.engineering import add_lab_flags, build_feature_matrix, normalize_features
from src.models.classifier import (
    compare_models,
    cross_validate_model,
    evaluate,
    train_logistic,
    train_random_forest,
)
from src.nlp.text_processor import clean_text, top_terms_per_group, vectorize
from src.stats.analysis import run_all_stats


# Continuous columns used as structured features
STRUCTURED_COLS = [
    "age", "bmi", "glucose", "creatinine", "hemoglobin", "wbc",
    "gender_enc", "diagnosis_enc",
    "glucose_flag", "creatinine_flag", "hemoglobin_flag", "wbc_flag",
]


def main() -> None:
    """Run the full clinical data analysis pipeline."""

    # ------------------------------------------------------------------ #
    # 1. Load & preprocess data                                            #
    # ------------------------------------------------------------------ #
    print("\n[1/5] Loading and preprocessing data...")
    df_raw = load_data(n=800, seed=42)
    df = preprocess(df_raw)
    print(f"      Dataset: {len(df)} patients | Readmission rate: {df['readmitted'].mean():.1%}")

    # ------------------------------------------------------------------ #
    # 2. Statistical analysis                                              #
    # ------------------------------------------------------------------ #
    print("\n[2/5] Running statistical analysis...\n")
    run_all_stats(df)

    # ------------------------------------------------------------------ #
    # 3. NLP pipeline                                                      #
    # ------------------------------------------------------------------ #
    print("\n[3/5] NLP — Clinical Notes Processing...")
    cleaned_notes = [clean_text(note) for note in df["admission_notes"]]
    tfidf_matrix, vectorizer = vectorize(cleaned_notes, max_features=100)
    print(f"      TF-IDF matrix shape: {tfidf_matrix.shape}")
    print("      Top terms by readmission group:")
    top_terms_per_group(df, tfidf_matrix, vectorizer, n_terms=8)

    # ------------------------------------------------------------------ #
    # 4. Feature engineering                                               #
    # ------------------------------------------------------------------ #
    print("\n[4/5] Feature engineering...")
    df = add_lab_flags(df)
    df, _ = normalize_features(df, cols=["age", "bmi", "glucose", "creatinine", "hemoglobin", "wbc"])
    X_combined = build_feature_matrix(df, tfidf_matrix, STRUCTURED_COLS)
    y = df["readmitted"].values
    print(f"      Combined feature matrix shape: {X_combined.shape}")

    # ------------------------------------------------------------------ #
    # 5. Model training & evaluation                                       #
    # ------------------------------------------------------------------ #
    print("\n[5/5] Training and evaluating models...")

    # Train/test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit models
    lr_model = train_logistic(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)

    # Evaluate on held-out test set
    results = {
        "Logistic Regression": evaluate(lr_model, X_test, y_test),
        "Random Forest": evaluate(rf_model, X_test, y_test),
    }

    # 5-fold cross-validation
    print("\n  Cross-Validation ROC-AUC (5-fold, full dataset):")
    for model, name in [(train_logistic(X_train, y_train), "Logistic Regression"),
                         (train_random_forest(X_train, y_train), "Random Forest")]:
        cv = cross_validate_model(model, X_combined, y, n_splits=5)
        print(f"    {name:25s}  AUC = {cv['cv_roc_auc_mean']:.4f} ± {cv['cv_roc_auc_std']:.4f}")

    # Print comparison table
    print()
    compare_models(results)

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
