# Model B Distractor Improvement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix label mismatch, expand features from 4→6, broaden candidate extraction, add PKL safety, and propagate signature changes — no retraining.

**Architecture:** All changes are in `src/model_b_train.py` (candidate extraction, feature engineering, training data builder, PKL safety), with one-line call-site fixes in `src/inference.py` and `src/evaluate.py`. Tests in `tests/test_model_b.py` are updated to match the new (N,6) shape and cover new behaviour.

**Tech Stack:** scikit-learn, numpy, gensim (KeyedVectors), joblib, pytest

---

## File Map

| File | Change |
|------|--------|
| `src/model_b_train.py` | `_extract_candidates`, `build_candidate_features`, `build_distractor_training_data`, `run_model_b_training` |
| `src/inference.py` | `get_distractors` — pass `question` + `wv` to `build_candidate_features` |
| `src/evaluate.py` | `evaluate_model_b_distractors` — pass `question` + `wv=None` |
| `tests/test_model_b.py` | Fix shape assertion (4→6), add named-entity test, add wv_sim/q_overlap tests |

---

### Task 1: Expand `_extract_candidates` with named entities and lower bigram threshold

**Files:**
- Modify: `src/model_b_train.py`
- Test: `tests/test_model_b.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_model_b.py`:

```python
def test_extract_candidates_includes_named_entities():
    from src.model_b_train import _extract_candidates
    article = "Albert Einstein developed the Theory of Relativity in Berlin."
    cands = _extract_candidates(article)
    # multi-word named entity should appear
    assert any("albert" in c.lower() or "einstein" in c.lower() for c in cands)
    assert any("relativity" in c.lower() for c in cands)


def test_extract_candidates_bigram_freq_one():
    from src.model_b_train import _extract_candidates
    # bigram appearing exactly once should be included
    article = "The photosynthesis process converts sunlight into energy for plants."
    cands = _extract_candidates(article)
    # "photosynthesis process" appears once — should now be included
    assert any("photosynthesis" in c for c in cands)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/ibraheenfarooq/Uni/AI/Final-Project
python3 -m pytest tests/test_model_b.py::test_extract_candidates_includes_named_entities tests/test_model_b.py::test_extract_candidates_bigram_freq_one -v
```

Expected: both FAIL (named entities not extracted, bigram threshold still 2)

- [ ] **Step 3: Replace `_extract_candidates` in `src/model_b_train.py`**

Replace the existing `_extract_candidates` function (lines ~46-54) with:

```python
def _extract_candidates(article):
    """Return unigram, bigram, and named-entity candidates from article."""
    tokens = _tokenize(article)
    freq = Counter(tokens)
    unigrams = list(freq.keys())
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
    bigrams_ok = list(set(bigrams))  # freq>=1: keep all unique bigrams

    # Named entities: runs of 2-3 consecutive capitalised words in raw text
    named = []
    words = article.split()
    i = 0
    while i < len(words):
        w = re.sub(r"[^a-zA-Z]", "", words[i])
        if w and w[0].isupper() and len(w) > 2 and w.lower() not in _STOP:
            run = [w]
            j = i + 1
            while j < len(words) and j - i < 3:
                nxt = re.sub(r"[^a-zA-Z]", "", words[j])
                if nxt and nxt[0].isupper() and len(nxt) > 1 and nxt.lower() not in _STOP:
                    run.append(nxt)
                    j += 1
                else:
                    break
            if len(run) >= 2:
                named.append(" ".join(run).lower())
        i += 1

    return list(set(unigrams + bigrams_ok + named))
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python3 -m pytest tests/test_model_b.py::test_extract_candidates_includes_named_entities tests/test_model_b.py::test_extract_candidates_bigram_freq_one -v
```

Expected: both PASS

- [ ] **Step 5: Commit**

```bash
git add src/model_b_train.py tests/test_model_b.py
git commit -m "feat: broader candidate extraction — bigram freq>=1 and named entities"
```

---

### Task 2: Expand `build_candidate_features` to (N, 6)

**Files:**
- Modify: `src/model_b_train.py`
- Test: `tests/test_model_b.py`

- [ ] **Step 1: Update the existing shape test and add new feature tests**

In `tests/test_model_b.py`, replace `test_build_candidate_features_shape` and add two new tests:

```python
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

    # candidate "sunlight" shares "sunlight" with question
    feats = build_candidate_features(
        ["sunlight", "photosynthesis"],
        "plants",
        corpus[0],
        vec,
        question="How does sunlight help plants?",
        wv=None,
    )
    # "sunlight" candidate should have higher q_overlap than "photosynthesis"
    assert feats[0, 5] > feats[1, 5]
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python3 -m pytest tests/test_model_b.py::test_build_candidate_features_shape tests/test_model_b.py::test_build_candidate_features_wv_sim_defaults_zero tests/test_model_b.py::test_build_candidate_features_q_overlap -v
```

Expected: all FAIL (shape is (2,4), columns 4 and 5 don't exist)

- [ ] **Step 3: Replace `build_candidate_features` in `src/model_b_train.py`**

Replace the existing function:

```python
def build_candidate_features(candidates, correct_answer, article, ohe_vec,
                              question="", wv=None):
    """Build (N, 6) feature matrix for distractor candidates."""
    from src.preprocessing import clean_text
    ans_vec = ohe_vec.transform([clean_text(correct_answer)])
    art_tokens = _tokenize(article)
    ans_len = max(len(correct_answer), 1)
    q_tokens = set(_tokenize(question)) if question else set()

    # Pre-compute answer Word2Vec embedding
    ans_wv = None
    if wv is not None:
        ans_wv_toks = [t for t in _tokenize(correct_answer) if t in wv]
        if ans_wv_toks:
            ans_wv = np.mean([wv[t] for t in ans_wv_toks], axis=0)

    rows = []
    for cand in candidates:
        cand_vec = ohe_vec.transform([clean_text(cand)])
        cos_sim = float(_cos_sim(cand_vec, ans_vec)[0, 0])
        char_sim = _char_bigram_jaccard(cand, correct_answer)
        freq = _passage_freq(cand, art_tokens)
        len_ratio = len(cand) / ans_len

        # wv_sim: semantic distance to correct answer via Word2Vec
        wv_sim = 0.0
        if wv is not None and ans_wv is not None:
            cand_wv_toks = [t for t in _tokenize(cand) if t in wv]
            if cand_wv_toks:
                cand_wv = np.mean([wv[t] for t in cand_wv_toks], axis=0)
                norm = np.linalg.norm(ans_wv) * np.linalg.norm(cand_wv) + 1e-9
                wv_sim = float(np.dot(ans_wv, cand_wv) / norm)

        # q_overlap: Jaccard token overlap with question
        cand_tokens = set(_tokenize(cand))
        union = cand_tokens | q_tokens
        q_overlap = len(cand_tokens & q_tokens) / len(union) if union else 0.0

        rows.append([cos_sim, char_sim, freq, len_ratio, wv_sim, q_overlap])
    return np.array(rows, dtype=np.float32)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python3 -m pytest tests/test_model_b.py::test_build_candidate_features_shape tests/test_model_b.py::test_build_candidate_features_wv_sim_defaults_zero tests/test_model_b.py::test_build_candidate_features_q_overlap -v
```

Expected: all PASS

- [ ] **Step 5: Run full test suite to catch regressions**

```bash
python3 -m pytest tests/test_model_b.py -v
```

Expected: all unit tests PASS; integration tests skip (artifacts not retrained yet)

- [ ] **Step 6: Commit**

```bash
git add src/model_b_train.py tests/test_model_b.py
git commit -m "feat: expand build_candidate_features to 6 features (wv_sim, q_overlap)"
```

---

### Task 3: Fix label mismatch in `build_distractor_training_data`

**Files:**
- Modify: `src/model_b_train.py`
- Test: `tests/test_model_b.py`

- [ ] **Step 1: Write a failing test**

Add to `tests/test_model_b.py`:

```python
def test_build_distractor_training_data_label_alignment(tmp_path):
    """Positive examples should be short content words, not full sentences."""
    import pandas as pd
    from sklearn.feature_extraction.text import CountVectorizer
    from src.model_b_train import build_distractor_training_data

    article = "Photosynthesis occurs in the chloroplast of plant cells using sunlight."
    df = pd.DataFrame([{
        "article":   article,
        "question":  "Where does photosynthesis occur?",
        "A": "chloroplast",
        "B": "Because plants need sunlight energy to survive",
        "C": "mitochondria",
        "D": "nucleus",
        "answer": "A",
    }])
    vec = CountVectorizer(binary=True)
    vec.fit([article])

    X, y = build_distractor_training_data(df, vec, wv=None, max_rows=10)
    assert X.shape[1] == 6
    assert len(y) > 0
    # positives should exist
    assert y.sum() > 0
    # every positive feature row should be a short phrase (len_ratio col 3 < 5)
    pos_mask = y == 1
    assert (X[pos_mask, 3] < 5).all(), "Positive len_ratio unexpectedly large (full sentence?)"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
python3 -m pytest tests/test_model_b.py::test_build_distractor_training_data_label_alignment -v
```

Expected: FAIL — shape is (N, 4) not (N, 6), and len_ratio assertion may fail

- [ ] **Step 3: Replace `build_distractor_training_data` in `src/model_b_train.py`**

```python
def build_distractor_training_data(df, ohe_vec, wv=None, max_rows=20000, random_state=42):
    """Build (X, y) for distractor ranker.

    Label mismatch fix: tokenise RACE wrong options and use their content
    words as positives — same distribution as inference-time candidates.
    """
    rng = np.random.default_rng(random_state)
    sample = df.sample(min(max_rows, len(df)), random_state=random_state)
    X_parts, y_parts = [], []

    for _, row in sample.iterrows():
        article    = str(row["article"])
        question   = str(row["question"])
        answer_col = row["answer"]
        correct    = str(row[answer_col])
        wrong_opts = [str(row[c]) for c in ["A", "B", "C", "D"] if c != answer_col]

        candidates = _extract_candidates(article)
        candidates = [c for c in candidates if c.lower() != correct.lower()]
        if not candidates:
            continue

        # Build positive set from wrong-option content words
        cand_set = set(candidates)
        pos_cands = []
        for opt in wrong_opts:
            opt_tokens = _tokenize(opt)
            matched = [t for t in opt_tokens if t in cand_set]
            pos_cands.extend(matched if matched else opt_tokens[:3])
        pos_cands = [p for p in pos_cands if p and p.lower() != correct.lower()]
        if not pos_cands:
            continue

        n_neg = min(len(pos_cands) * 4, len(candidates))
        neg_idx = rng.choice(len(candidates), size=n_neg, replace=False)
        neg_cands = [candidates[i] for i in neg_idx]

        all_cands = pos_cands + neg_cands
        labels    = [1] * len(pos_cands) + [0] * len(neg_cands)
        feats = build_candidate_features(all_cands, correct, article, ohe_vec,
                                         question=question, wv=wv)
        X_parts.append(feats)
        y_parts.append(np.array(labels, dtype=np.int32))

    if not X_parts:
        return np.zeros((0, 6), dtype=np.float32), np.zeros(0, dtype=np.int32)
    return np.vstack(X_parts), np.concatenate(y_parts)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
python3 -m pytest tests/test_model_b.py::test_build_distractor_training_data_label_alignment -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model_b_train.py tests/test_model_b.py
git commit -m "feat: fix label mismatch in distractor training data builder"
```

---

### Task 4: Add PKL safety and restructure `run_model_b_training`

**Files:**
- Modify: `src/model_b_train.py`

- [ ] **Step 1: Add `_backup_pkl` helper and update `run_model_b_training`**

Add the helper just above `run_model_b_training`:

```python
def _backup_pkl(path):
    """Copy path → <stem>_backup.pkl if it exists. One backup only."""
    import shutil
    p = pathlib.Path(path)
    if p.exists():
        backup = p.with_name(p.stem + "_backup" + p.suffix)
        shutil.copy2(str(p), str(backup))
        print(f"  Backed up {p.name} → {backup.name}")
```

Replace `run_model_b_training` with:

```python
def run_model_b_training():
    os.makedirs(MODEL_B_DIR, exist_ok=True)

    dist_path = f"{MODEL_B_DIR}/distractor_ranker.pkl"
    hint_path = f"{MODEL_B_DIR}/hint_scorer.pkl"
    _backup_pkl(dist_path)
    _backup_pkl(hint_path)

    ohe_vec  = joblib.load(f"{VECTORIZER_DIR}/ohe_vectorizer.pkl")
    train_df = pd.read_pickle(f"{PROCESSED_DIR}/train_df.pkl")

    # Load Word2Vec first so wv_sim is populated during training
    wv_path = f"{MODEL_B_DIR}/word2vec.model"
    wv = None
    if pathlib.Path(wv_path).exists():
        print("Loading Word2Vec from disk...")
        from gensim.models import KeyedVectors
        wv = KeyedVectors.load(wv_path)
    else:
        print("Word2Vec not found — downloading glove-wiki-gigaword-100...")
        wv = load_and_save_word2vec(wv_path)

    print("Building distractor ranker training data (20 000 rows)...")
    X_dist, y_dist = build_distractor_training_data(train_df, ohe_vec, wv=wv)
    print(f"  Samples: {len(y_dist)}, positive rate: {y_dist.mean():.3f}")
    dist_ranker = train_distractor_ranker(X_dist, y_dist)
    joblib.dump(dist_ranker, dist_path)
    print("  distractor_ranker.pkl saved.")

    print("Building hint scorer training data (5 000 rows)...")
    X_hint, y_hint = build_hint_training_data(train_df, ohe_vec)
    print(f"  Samples: {len(y_hint)}")
    hint_scorer = train_hint_scorer(X_hint, y_hint)
    joblib.dump(hint_scorer, hint_path)
    print("  hint_scorer.pkl saved.")

    results = {"model_b_training": "complete"}
    out_path = str(_PROJECT_ROOT / "models" / "eval_results_model_b.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nModel B training complete. Artifacts in {MODEL_B_DIR}")
```

- [ ] **Step 2: Run full model_b test suite**

```bash
python3 -m pytest tests/test_model_b.py -v
```

Expected: all unit tests PASS; integration tests skip

- [ ] **Step 3: Commit**

```bash
git add src/model_b_train.py
git commit -m "feat: pkl backup safety and wv-first training order in run_model_b_training"
```

---

### Task 5: Propagate signature change to `inference.py`

**Files:**
- Modify: `src/inference.py`

- [ ] **Step 1: Update `get_distractors` to pass `question` and `wv`**

In `src/inference.py`, find this line in `get_distractors`:

```python
feats  = build_candidate_features(candidates, correct_answer, article, _ohe())
```

Replace with:

```python
feats = build_candidate_features(candidates, correct_answer, article, _ohe(),
                                  question=question, wv=_wv())
```

- [ ] **Step 2: Verify no import errors**

```bash
python3 -c "from src.inference import get_distractors; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/inference.py
git commit -m "fix: pass question and wv to build_candidate_features in get_distractors"
```

---

### Task 6: Propagate signature change to `evaluate.py`

**Files:**
- Modify: `src/evaluate.py`

- [ ] **Step 1: Update `evaluate_model_b_distractors` call site**

In `src/evaluate.py`, find this line in `evaluate_model_b_distractors`:

```python
feats  = build_candidate_features(candidates, correct, article, ohe_vec)
```

Replace with:

```python
feats = build_candidate_features(candidates, correct, article, ohe_vec,
                                  question=str(row["question"]), wv=None)
```

- [ ] **Step 2: Verify no import errors**

```bash
python3 -c "from src.evaluate import evaluate_model_b_distractors; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/evaluate.py
git commit -m "fix: pass question to build_candidate_features in evaluate_model_b_distractors"
```

---

### Task 7: Full test suite smoke check

- [ ] **Step 1: Run all tests**

```bash
python3 -m pytest tests/ -v
```

Expected:
- All unit tests in `test_model_b.py` PASS
- Integration tests SKIP (pkl artifacts not yet retrained)
- `test_model_a.py` and `test_inference.py` unaffected

- [ ] **Step 2: Verify imports are clean across all changed modules**

```bash
python3 -c "
from src.model_b_train import _extract_candidates, build_candidate_features, build_distractor_training_data, run_model_b_training
from src.inference import get_distractors
from src.evaluate import evaluate_model_b_distractors
print('All imports OK')
"
```

Expected: `All imports OK`

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "chore: final smoke check — Model B distractor improvement complete (retrain pending)"
```
