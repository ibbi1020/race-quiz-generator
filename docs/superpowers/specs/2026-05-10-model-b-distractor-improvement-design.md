# Model B Distractor Generation Improvement

**Date:** 2026-05-10  
**Scope:** `src/model_b_train.py`, `src/inference.py`, `src/evaluate.py`  
**Goal:** Improve distractor ranking quality by fixing a label mismatch, enriching the feature set, broadening candidate extraction, and increasing training data.

---

## Problem Summary

Three stacked weaknesses in the current pipeline:

1. **Label mismatch** — RACE wrong options (full sentences) are used as positive training examples, but the ranker scores 1–3 word candidates at inference. The ranker learns a signal it never applies correctly.
2. **Weak features** — 4 features, two of which (`passage_freq`, `len_ratio`) add little signal for ranking quality. Word2Vec is loaded but only used for augmentation, not as a feature. Question context is ignored entirely.
3. **Narrow candidate pool** — bigrams require freq≥2 (drops rare but meaningful phrases), and named entities (proper nouns) are not extracted despite being the most plausible distractor type in RACE.

---

## Changes

### 1. Candidate Extraction (`_extract_candidates`)

- Lower bigram frequency threshold: `freq≥2` → `freq≥1`
- Add named entity extraction: scan article for sequences of 1–3 consecutive capitalised words (e.g. "New York", "World War II"). Add these as candidates regardless of frequency.
- Article remains the sole source — article-derived candidates are contextually grounded.

### 2. Label Mismatch Fix (`build_distractor_training_data`)

Instead of using raw RACE wrong-option strings as positives:

1. Tokenize each wrong option with `_tokenize()` to get its content words.
2. Use those content words/bigrams as the positive candidates.
3. If a token from the wrong option also appears in the article's candidate pool, use it; otherwise use it directly as a short-phrase positive.

This aligns training positives (short content phrases) with what the ranker scores at inference time.

Training size: `max_rows` increased from **5,000 → 20,000**.

### 3. Feature Expansion (`build_candidate_features`)

Feature vector expands from **(N, 4) → (N, 6)**:

| # | Name | Description |
|---|------|-------------|
| 1 | `cos_sim` | OHE cosine similarity to correct answer (unchanged) |
| 2 | `char_bigram_jaccard` | Character bigram Jaccard vs correct answer (unchanged) |
| 3 | `passage_freq` | Frequency in article (unchanged) |
| 4 | `len_ratio` | Length ratio vs correct answer (unchanged) |
| 5 | `wv_sim` | Word2Vec cosine similarity to correct answer. Sweet spot for good distractors: 0.3–0.7. Defaults to 0.0 if wv not loaded. |
| 6 | `q_overlap` | Jaccard token overlap with question. Good distractors share topical vocabulary with the question. |

New signature:
```python
build_candidate_features(candidates, correct_answer, article, ohe_vec, question="", wv=None) -> (N, 6)
```

### 4. PKL Safety (`run_model_b_training`)

Before overwriting any model artifact, copy the existing file to `<name>_backup.pkl`:

```
distractor_ranker.pkl  →  distractor_ranker_backup.pkl  (if exists)
hint_scorer.pkl        →  hint_scorer_backup.pkl         (if exists)
```

One backup only — no backup chains.

---

## Propagation

The signature change to `build_candidate_features` touches two other files:

- **`src/inference.py` — `get_distractors()`**: pass `question` and loaded `wv` to `build_candidate_features`
- **`src/evaluate.py` — `evaluate_model_b_distractors()`**: pass `question` column value and `wv=None` to `build_candidate_features`

---

## What Does NOT Change

- Hint scorer logic (`build_sentence_features`, `train_hint_scorer`, `build_hint_training_data`) — no changes
- Model A pipeline — no changes
- Vectorizers — no retraining needed
- Evaluation metric logic in `evaluate.py` and `evaluate_generation.py`

---

## Expected Outcome

- Token-level F1 on distractor evaluation should improve (currently ~0.07)
- BLEU-1 on distractor generation should improve marginally (currently ~0.010)
- ROUGE-L on distractor generation should improve marginally (currently ~0.057)
- Qualitative improvement: ranked candidates will be semantically related to both the answer and the question context
