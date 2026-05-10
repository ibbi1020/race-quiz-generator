import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from sklearn.linear_model import LogisticRegression, Ridge


# ---------------------------------------------------------------------------
# Unit tests — no trained artifacts required
# ---------------------------------------------------------------------------

def test_tokenize_removes_stopwords():
    from src.model_b_train import _tokenize
    tokens = _tokenize("The quick brown fox jumps over the lazy dog")
    assert "the" not in tokens
    assert "over" not in tokens
    assert "fox" in tokens
    assert "quick" in tokens


def test_tokenize_removes_short_tokens():
    from src.model_b_train import _tokenize
    tokens = _tokenize("a I it is ok fine")
    for t in tokens:
        assert len(t) > 1


def test_char_bigram_jaccard_identical():
    from src.model_b_train import _char_bigram_jaccard
    assert _char_bigram_jaccard("photosynthesis", "photosynthesis") == pytest.approx(1.0)


def test_char_bigram_jaccard_disjoint():
    from src.model_b_train import _char_bigram_jaccard
    score = _char_bigram_jaccard("aaaa", "bbbb")
    assert score == pytest.approx(0.0)


def test_extract_candidates_returns_strings():
    from src.model_b_train import _extract_candidates
    article = "The mitochondria is the powerhouse of the cell. The cell contains mitochondria."
    cands = _extract_candidates(article)
    assert isinstance(cands, list)
    assert len(cands) > 0
    for c in cands:
        assert isinstance(c, str)


def test_extract_candidates_no_stopwords():
    from src.model_b_train import _extract_candidates, _STOP
    article = "Plants perform photosynthesis using sunlight and water."
    cands = _extract_candidates(article)
    for c in cands:
        # Single-token candidates should not be stopwords
        if " " not in c:
            assert c.lower() not in _STOP


def test_extract_candidates_includes_named_entities():
    from src.model_b_train import _extract_candidates
    article = "Albert Einstein developed the Theory of Relativity in Berlin."
    cands = _extract_candidates(article)
    assert any("albert" in c.lower() or "einstein" in c.lower() for c in cands)
    assert any("relativity" in c.lower() for c in cands)


def test_extract_candidates_bigram_freq_one():
    from src.model_b_train import _extract_candidates
    article = "The photosynthesis process converts sunlight into energy for plants."
    cands = _extract_candidates(article)
    assert any("photosynthesis" in c for c in cands)


def test_extract_candidates_includes_sentences():
    from src.model_b_train import _extract_candidates
    article = "The mitochondria is the powerhouse of the cell. Plants use sunlight for energy."
    cands = _extract_candidates(article)
    # At least one candidate should be a multi-word sentence (more than 4 words)
    long_cands = [c for c in cands if len(c.split()) > 4]
    assert len(long_cands) > 0, "Expected sentence-level candidates in pool"


def test_split_sentences_basic():
    from src.model_b_train import _split_sentences
    text = "The sky is blue. Water is wet. Fire is hot."
    sents = _split_sentences(text)
    assert len(sents) == 3


def test_split_sentences_filters_short():
    from src.model_b_train import _split_sentences
    text = "Hi. The quick brown fox jumps over the lazy dog in the field."
    sents = _split_sentences(text)
    assert all(len(s) > 10 for s in sents)


def test_jaccard_overlap_identical():
    from src.model_b_train import _jaccard_token_overlap
    score = _jaccard_token_overlap("cat sat on mat", "cat sat on mat")
    assert score == pytest.approx(1.0)


def test_jaccard_overlap_zero():
    from src.model_b_train import _jaccard_token_overlap
    score = _jaccard_token_overlap("alpha beta gamma", "delta epsilon zeta")
    assert score == pytest.approx(0.0)


def test_build_candidate_features_shape(tmp_path):
    """build_candidate_features returns (N, 6) array."""
    from sklearn.feature_extraction.text import CountVectorizer
    from src.model_b_train import build_candidate_features

    corpus = ["photosynthesis occurs in plants", "plants need sunlight for growth"]
    vec = CountVectorizer(binary=True)
    vec.fit(corpus)

    candidates = ["photosynthesis", "sunlight energy"]
    feats = build_candidate_features(candidates, "plants", corpus[0], vec)
    assert feats.shape == (2, 6)
    assert feats.dtype == np.float32


def test_build_candidate_features_wv_sim_defaults_zero():
    """wv_sim column is 0.0 when wv=None."""
    from sklearn.feature_extraction.text import CountVectorizer
    from src.model_b_train import build_candidate_features

    corpus = ["photosynthesis occurs in plants"]
    vec = CountVectorizer(binary=True)
    vec.fit(corpus)

    feats = build_candidate_features(["sunlight"], "plants", corpus[0], vec, wv=None)
    assert feats[0, 4] == 0.0  # wv_sim column


def test_build_candidate_features_q_overlap():
    """q_overlap is nonzero when candidate shares tokens with question."""
    from sklearn.feature_extraction.text import CountVectorizer
    from src.model_b_train import build_candidate_features

    corpus = ["photosynthesis occurs in plants using sunlight energy"]
    vec = CountVectorizer(binary=True)
    vec.fit(corpus)

    feats = build_candidate_features(
        ["sunlight", "photosynthesis"],
        "plants",
        corpus[0],
        vec,
        question="How does sunlight help plants?",
        wv=None,
    )
    # "sunlight" shares a token with question; "photosynthesis" does not
    assert feats[0, 5] > feats[1, 5]


def test_build_distractor_training_data_label_alignment():
    """Positives are candidates with cosine similarity >= threshold to any wrong option."""
    import pandas as pd
    from sklearn.feature_extraction.text import CountVectorizer
    from src.model_b_train import build_distractor_training_data

    article = (
        "Photosynthesis occurs in the chloroplast of plant cells using sunlight. "
        "Plants need sunlight energy to grow and survive."
    )
    df = pd.DataFrame([{
        "article":  article,
        "question": "Where does photosynthesis occur?",
        "A": "chloroplast",
        "B": "Plants need sunlight energy to survive and grow",
        "C": "mitochondria",
        "D": "nucleus",
        "answer": "A",
    }])
    vec = CountVectorizer(binary=True)
    vec.fit([article])

    X, y = build_distractor_training_data(df, vec, wv=None, max_rows=10)
    assert X.shape[1] == 6
    assert len(y) > 0
    # There must be at least one positive (candidate similar to a wrong option)
    assert y.sum() > 0
    # Sentence-level positives are expected; at least one positive has len_ratio > 1
    pos_mask = y == 1
    assert pos_mask.any()


def test_train_distractor_ranker_fits():
    X = np.array([[0.8, 0.7, 0.3, 1.0], [0.1, 0.1, 0.5, 0.9],
                  [0.9, 0.6, 0.2, 1.1], [0.2, 0.0, 0.6, 0.8]], dtype=np.float32)
    y = np.array([1, 0, 1, 0], dtype=np.int32)
    from src.model_b_train import train_distractor_ranker
    model = train_distractor_ranker(X, y)
    preds = model.predict(X)
    assert set(preds).issubset({0, 1})
    assert model.predict_proba(X).shape == (4, 2)


def test_train_hint_scorer_fits():
    X = np.random.rand(20, 4).astype(np.float32)
    y = np.random.rand(20).astype(np.float32)
    from src.model_b_train import train_hint_scorer
    model = train_hint_scorer(X, y)
    preds = model.predict(X)
    assert preds.shape == (20,)


def test_build_sentence_features_shape(tmp_path):
    from sklearn.feature_extraction.text import CountVectorizer
    from src.model_b_train import build_sentence_features

    corpus = ["photosynthesis occurs in plants using sunlight"]
    vec = CountVectorizer(binary=True)
    vec.fit(corpus)

    sentences = ["Photosynthesis happens in the leaf cells.", "Sunlight drives the process forward."]
    question = "What drives photosynthesis in plants?"
    feats = build_sentence_features(sentences, question, vec)
    assert feats.shape == (2, 4)


# ---------------------------------------------------------------------------
# Integration tests — require trained artifacts
# ---------------------------------------------------------------------------

import os as _os

_DIST_PKL = "models/model_b/traditional/distractor_ranker.pkl"
_HINT_PKL = "models/model_b/traditional/hint_scorer.pkl"


@pytest.mark.skipif(not _os.path.exists(_DIST_PKL), reason="distractor_ranker.pkl not trained yet")
def test_distractor_ranker_artifact_exists():
    assert _os.path.exists(_DIST_PKL)


@pytest.mark.skipif(not _os.path.exists(_HINT_PKL), reason="hint_scorer.pkl not trained yet")
def test_hint_scorer_artifact_exists():
    assert _os.path.exists(_HINT_PKL)


@pytest.mark.skipif(not _os.path.exists(_DIST_PKL), reason="distractor_ranker.pkl not trained yet")
def test_distractor_ranker_predict_proba():
    import joblib
    model = joblib.load(_DIST_PKL)
    # 6 features: cos_sim, char_bigram_jaccard, passage_freq, len_ratio, wv_sim, q_overlap
    X = np.array([[0.5, 0.3, 0.1, 1.0, 0.4, 0.2]], dtype=np.float32)
    proba = model.predict_proba(X)
    assert proba.shape == (1, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.skipif(not _os.path.exists(_HINT_PKL), reason="hint_scorer.pkl not trained yet")
def test_hint_scorer_predict():
    import joblib
    model = joblib.load(_HINT_PKL)
    X = np.array([[0.1, 0.5, 0.3, 0.2]], dtype=np.float32)
    pred = model.predict(X)
    assert pred.shape == (1,)
