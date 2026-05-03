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
    texts = ["hello world foo bar", "bar baz qux quux", "hello bar baz"]
    ohe, tfidf = fit_vectorizers(texts)
    X_ohe = ohe.transform(texts)
    X_tfidf = tfidf.transform(texts)
    assert X_ohe.shape[0] == 3
    assert X_tfidf.shape[0] == 3

def test_fit_vectorizers_ohe_is_binary():
    texts = ["hello hello hello world", "world world foo"]
    ohe, _ = fit_vectorizers(texts)
    X = ohe.transform(texts)
    assert X.max() == 1.0
    assert X.min() == 0.0

def test_fit_vectorizers_no_leakage():
    train_texts = ["hello world foo"]
    test_texts = ["hello NEWWORD"]
    ohe, tfidf = fit_vectorizers(train_texts)
    vocab_before = set(ohe.vocabulary_.keys())
    ohe.transform(test_texts)
    vocab_after = set(ohe.vocabulary_.keys())
    assert vocab_before == vocab_after
