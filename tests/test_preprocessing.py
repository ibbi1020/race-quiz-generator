import numpy as np
import scipy.sparse as sp
import pandas as pd
import pytest
from src.preprocessing import (
    load_and_split, expand_to_verification,
    clean_text, build_combined_text, fit_vectorizers
)

def test_load_and_split_row_counts():
    train_df, val_df, test_df = load_and_split()
    assert len(train_df) + len(val_df) + len(test_df) == 87866
    assert len(val_df) == len(test_df)
    assert len(train_df) > len(val_df) * 4

def test_load_and_split_answer_balance():
    train_df, val_df, test_df = load_and_split()
    for df in [train_df, val_df, test_df]:
        counts = df['answer'].value_counts(normalize=True)
        for label in ['A', 'B', 'C', 'D']:
            assert abs(counts[label] - 0.25) < 0.05, f"{label} imbalanced: {counts[label]}"

def test_expand_to_verification_shape():
    train_df, _, _ = load_and_split()
    sample = train_df.head(10)
    expanded = expand_to_verification(sample)
    assert len(expanded) == 40
    assert set(expanded.columns) >= {'article', 'question', 'option', 'option_label', 'label'}

def test_expand_to_verification_one_correct_per_question():
    train_df, _, _ = load_and_split()
    sample = train_df.head(100)
    expanded = expand_to_verification(sample)
    assert expanded['label'].sum() == 100  # exactly one correct per question
    assert set(expanded['label'].unique()) == {0, 1}

def test_clean_text_lowercases_and_strips_punct():
    assert clean_text("Hello, World! 123") == "hello world"
    assert clean_text("The CAT sat on the MAT.") == "the cat sat on the mat"
    assert clean_text("  multiple   spaces  ") == "multiple spaces"

def test_build_combined_text_contains_all_parts():
    result = build_combined_text("The dog ran fast.", "What did the dog do?", "ran")
    assert "the dog ran fast" in result
    assert "what did the dog do" in result
    assert "ran" in result
    # article should appear twice (upweighted)
    assert result.count("the dog ran fast") == 2

def test_fit_vectorizers_shapes():
    import scipy.sparse as sp_module
    texts = ["hello world foo bar", "bar baz qux quux", "hello bar baz"]
    ohe, tfidf = fit_vectorizers(texts)
    X_ohe = ohe.transform(texts)
    X_tfidf = tfidf.transform(texts)
    assert X_ohe.shape[0] == 3
    assert X_tfidf.shape[0] == 3
    assert X_ohe.shape[1] > 0,   "OHE vocabulary should be non-empty"
    assert X_tfidf.shape[1] > 0, "TF-IDF vocabulary should be non-empty"
    assert sp_module.issparse(X_ohe),   "OHE output should be sparse"
    assert sp_module.issparse(X_tfidf), "TF-IDF output should be sparse"

def test_fit_vectorizers_ohe_is_binary():
    texts = ["hello hello hello world", "world world foo"]
    ohe, _ = fit_vectorizers(texts)
    X = ohe.transform(texts)
    assert X.max() == 1.0
    assert X.min() == 0.0

def test_fit_vectorizers_oov_tokens_are_ignored():
    train_texts = ["hello world foo"]
    oov_texts   = ["newtoken only"]
    ohe, tfidf = fit_vectorizers(train_texts)
    X_ohe   = ohe.transform(oov_texts)
    X_tfidf = tfidf.transform(oov_texts)
    assert X_ohe.nnz == 0,   "OHE should produce all-zero row for OOV input"
    assert X_tfidf.nnz == 0, "TF-IDF should produce all-zero row for OOV input"
