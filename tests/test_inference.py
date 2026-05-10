"""
Integration tests for src/inference.py — require all trained artifacts.
"""
import pytest
import numpy as np


ARTICLE = (
    "Photosynthesis is a process used by plants and other organisms to convert "
    "light energy into chemical energy stored in glucose. Chlorophyll in the leaves "
    "absorbs sunlight. The plant uses carbon dioxide from the air and water from the "
    "soil. Oxygen is released as a byproduct of photosynthesis."
)
QUESTION = "What does chlorophyll absorb to help the plant make food?"
OPTIONS = {
    "A": "Sunlight",
    "B": "Carbon dioxide",
    "C": "Water",
    "D": "Oxygen",
}
CORRECT = "A"


def test_verify_answer_returns_expected_keys():
    from src.inference import verify_answer
    result = verify_answer(ARTICLE, QUESTION, OPTIONS, gold_answer=CORRECT)
    assert "predicted" in result
    assert "probabilities" in result
    assert "correct" in result


def test_verify_answer_predicted_is_valid_label():
    from src.inference import verify_answer
    result = verify_answer(ARTICLE, QUESTION, OPTIONS)
    assert result["predicted"] in {"A", "B", "C", "D"}


def test_verify_answer_probabilities_in_range():
    # Each value is P(option is correct) from a binary classifier — not a
    # categorical distribution, so they don't sum to 1.
    from src.inference import verify_answer
    result = verify_answer(ARTICLE, QUESTION, OPTIONS)
    for lbl, p in result["probabilities"].items():
        assert 0.0 <= p <= 1.0, f"Probability for {lbl} out of range: {p}"


def test_verify_answer_with_list_options():
    from src.inference import verify_answer
    opts_list = [OPTIONS["A"], OPTIONS["B"], OPTIONS["C"], OPTIONS["D"]]
    result = verify_answer(ARTICLE, QUESTION, opts_list)
    assert result["predicted"] in {"A", "B", "C", "D"}
    assert set(result["probabilities"].keys()) == {"A", "B", "C", "D"}


def test_verify_answer_correct_field_none_when_no_gold():
    from src.inference import verify_answer
    result = verify_answer(ARTICLE, QUESTION, OPTIONS)
    assert result["correct"] is None


def test_verify_answer_correct_field_bool_with_gold():
    from src.inference import verify_answer
    result = verify_answer(ARTICLE, QUESTION, OPTIONS, gold_answer=CORRECT)
    assert isinstance(result["correct"], bool)


def test_verify_answer_tfidf_flag():
    from src.inference import verify_answer
    result_ohe   = verify_answer(ARTICLE, QUESTION, OPTIONS)
    result_tfidf = verify_answer(ARTICLE, QUESTION, OPTIONS, use_tfidf=True)
    # Both should return valid labels
    assert result_ohe["predicted"] in {"A", "B", "C", "D"}
    assert result_tfidf["predicted"] in {"A", "B", "C", "D"}


def test_generate_question_returns_string():
    from src.inference import generate_question
    q = generate_question(ARTICLE, "sunlight")
    assert isinstance(q, str)
    assert len(q) > 5


def test_generate_question_non_empty_for_short_answer():
    from src.inference import generate_question
    q = generate_question(ARTICLE, "CO2")
    assert isinstance(q, str)
    assert len(q) > 0


def test_get_distractors_returns_list():
    from src.inference import get_distractors
    distractors = get_distractors(ARTICLE, QUESTION, CORRECT)
    assert isinstance(distractors, list)


def test_get_distractors_max_n():
    from src.inference import get_distractors
    distractors = get_distractors(ARTICLE, QUESTION, CORRECT, n=3)
    assert len(distractors) <= 3


def test_get_distractors_not_correct_answer():
    from src.inference import get_distractors
    distractors = get_distractors(ARTICLE, QUESTION, CORRECT, n=3)
    for d in distractors:
        assert d.lower() != CORRECT.lower()


def test_get_hints_returns_list():
    from src.inference import get_hints
    hints = get_hints(ARTICLE, QUESTION)
    assert isinstance(hints, list)


def test_get_hints_max_n():
    from src.inference import get_hints
    hints = get_hints(ARTICLE, QUESTION, n=3)
    assert len(hints) <= 3


def test_get_hints_are_strings():
    from src.inference import get_hints
    hints = get_hints(ARTICLE, QUESTION, n=3)
    for h in hints:
        assert isinstance(h, str)
        assert len(h) > 0


def test_get_hints_tfidf_flag():
    from src.inference import get_hints
    hints_ohe   = get_hints(ARTICLE, QUESTION, use_tfidf=False, n=2)
    hints_tfidf = get_hints(ARTICLE, QUESTION, use_tfidf=True, n=2)
    assert isinstance(hints_ohe, list)
    assert isinstance(hints_tfidf, list)
