"""
NLP pipeline for clinical admission notes.

Steps:
1. Text cleaning (lowercase, punctuation removal, stopwords)
2. TF-IDF vectorization
3. Top terms analysis per readmission group
4. Sentence embeddings (via sentence-transformers if available, else TF-IDF fallback)
"""

import re
import string
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


# Basic clinical stopwords (English) to suppress uninformative terms
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "to", "for", "with",
    "on", "is", "are", "was", "were", "be", "been", "has", "have",
    "had", "at", "by", "from", "this", "that", "as", "it", "its",
    "patient", "history", "admitted", "presenting", "presents",
    "noted", "per", "since", "following", "currently", "reports",
}


def clean_text(text: str) -> str:
    """Lowercase, remove punctuation, digits, and stopwords.

    Args:
        text: Raw clinical note string.

    Returns:
        Cleaned string.
    """
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [w for w in text.split() if w not in _STOPWORDS and len(w) > 2]
    return " ".join(tokens)


def vectorize(texts: List[str], max_features: int = 100) -> Tuple[np.ndarray, TfidfVectorizer]:
    """Fit and transform a list of texts with TF-IDF.

    Args:
        texts: List of (cleaned) clinical notes.
        max_features: Maximum vocabulary size.

    Returns:
        Tuple of (tfidf_matrix as dense ndarray, fitted TfidfVectorizer).
    """
    vectorizer = TfidfVectorizer(max_features=max_features, sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts).toarray()
    return matrix, vectorizer


def top_terms_per_group(
    df: pd.DataFrame,
    tfidf_matrix: np.ndarray,
    vectorizer: TfidfVectorizer,
    n_terms: int = 10,
) -> None:
    """Print the top TF-IDF terms for readmitted vs. not-readmitted groups.

    Args:
        df: Patient DataFrame (must contain 'readmitted' column, aligned with tfidf_matrix rows).
        tfidf_matrix: Dense TF-IDF matrix (n_samples x n_features).
        vectorizer: Fitted TfidfVectorizer (used to recover feature names).
        n_terms: How many top terms to print per group.
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    for label, name in [(0, "Not Readmitted"), (1, "Readmitted")]:
        mask = df["readmitted"].values == label
        if not mask.any():
            continue
        mean_scores = tfidf_matrix[mask].mean(axis=0)
        top_idx = mean_scores.argsort()[-n_terms:][::-1]
        terms = feature_names[top_idx]
        print(f"  [{name}] top terms: {', '.join(terms)}")


def get_embeddings(texts: List[str]) -> np.ndarray:
    """Generate sentence embeddings using sentence-transformers (all-MiniLM-L6-v2).

    Falls back to TF-IDF matrix if sentence-transformers is not installed.

    Args:
        texts: List of cleaned clinical notes.

    Returns:
        2-D numpy array of shape (n_texts, embedding_dim).
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(texts, show_progress_bar=False, batch_size=64)
        return np.array(embeddings)
    except ImportError:
        # Graceful fallback: return TF-IDF vectors
        matrix, _ = vectorize(texts, max_features=100)
        return matrix
