# RACE Reading Comprehension & Quiz Generation System — Design Spec

**Date:** 2026-05-03  
**Course:** AL2002 Artificial Intelligence, BS(CS) Spring 2026  
**Student:** Solo project  
**Deadline:** 2 weeks from 2026-05-03  
**Training target:** Local Mac (Apple Silicon), Colab T4 as fallback  

---

## 1. Overview

An end-to-end classical ML system that takes a reading passage, generates a multiple-choice quiz question with three plausible distractors, evaluates a user's answer, and provides graduated hints. Built on the RACE dataset (87,866 rows). Exposed via a four-screen Streamlit UI with a toggleable TF-IDF / One-Hot Encoding feature switch.

---

## 2. Folder Structure

```
race_rc_project/
├── data/
│   ├── raw/                   # original train.csv (dev.csv and test.csv are identical — ignored)
│   └── processed/             # sparse feature matrices (.npz), label arrays (.npy)
├── models/
│   ├── model_a/
│   │   └── traditional/       # lr.pkl, svm.pkl, nb.pkl, kmeans.pkl
│   └── model_b/
│       └── traditional/       # distractor_ranker.pkl, hint_scorer.pkl, word2vec.model
├── vectorizers/               # ohe_vectorizer.pkl, tfidf_vectorizer.pkl
├── src/
│   ├── preprocessing.py
│   ├── model_a_train.py
│   ├── model_b_train.py
│   ├── inference.py
│   └── evaluate.py
├── ui/
│   ├── app.py
│   └── components/
│       ├── article_input.py
│       ├── quiz_view.py
│       ├── hint_panel.py
│       └── analytics.py
├── notebooks/
│   ├── EDA.ipynb
│   └── experiments.ipynb
├── tests/
│   └── test_inference.py
├── requirements.txt
└── README.md
```

---

## 3. Data Pipeline (`src/preprocessing.py`)

**Input:** `data/raw/train.csv` — 87,866 rows, columns: `id, article, question, A, B, C, D, answer`

**Note:** All three provided CSVs (train/dev/test) are identical. We perform our own stratified split.

**Steps:**
1. Load CSV, drop unnamed index column
2. Stratified split on `answer`: 80% train (70,292) / 10% val (8,787) / 10% test (8,787)
3. Expand to verification format: each row → 4 samples `(article, question, option_text, label)` where `label=1` iff option matches correct answer. Yields ~350K samples, natural 75/25 class imbalance.
4. Text cleaning: lowercase, strip punctuation, remove numbers, collapse whitespace
5. Combined text: `article + " " + article + " " + question + " " + option_text` (article repeated to upweight it)
6. Fit two vectorizers on training data only:
   - `CountVectorizer(binary=True, max_features=15000, stop_words='english')` → OHE
   - `TfidfVectorizer(sublinear_tf=True, max_features=15000, stop_words='english', ngram_range=(1,2))` → TF-IDF
7. Save sparse matrices to `data/processed/` as `.npz`
8. Save fitted vectorizers to `vectorizers/` as `.pkl`
9. Val and test sets use `transform()` only — never `fit_transform()`

---

## 4. Model A — Answer Verifier + Question Generator (`src/model_a_train.py`)

### 4.1 Supervised Classifiers

All take the combined-text feature vector as input. `class_weight='balanced'` handles the 75/25 imbalance.

| Model | Config | Role |
|---|---|---|
| Logistic Regression | `C=1.0, max_iter=1000, class_weight='balanced'` | Primary verifier, probability output for ensemble |
| SVM | `LinearSVC(C=0.1, class_weight='balanced')` wrapped in `CalibratedClassifierCV` | Strongest text classifier |
| Naive Bayes | `MultinomialNB` on OHE features only | Baseline + question type classification |

### 4.2 Unsupervised & Semi-Supervised (20 marks)

**K-Means (unsupervised):**
- K=4 clusters on the OHE feature matrix (not TF-IDF — K-Means uses Euclidean distance which works better with bounded binary OHE features)
- Evaluated with silhouette score (10k subsample) and clustering purity
- Results compared against supervised F1 in a table

**Label Propagation (semi-supervised):**
- Use a small labelled seed set (5% of training data) + the remaining unlabelled training samples
- Labels propagate through the graph to nearby unlabelled samples in OHE feature space
- `sklearn.semi_supervised.LabelPropagation(kernel='knn', n_neighbors=7)`
- Evaluate with Macro F1 on the test set
- Appears in the comparison table alongside K-Means purity and supervised LR/SVM F1

### 4.3 Ensemble

Soft vote: average `predict_proba()` from LR + SVM + NB across all 4 option candidates for a question. Option with highest averaged probability = predicted answer.

### 4.4 Question Generation

1. Split passage into sentences
2. Score each sentence by keyword overlap (OHE cosine similarity) with correct answer
3. Apply Wh-word template to top candidate sentence (Who/What/Where/When/Why chosen by POS heuristic on answer token)
4. SVM re-ranks if multiple candidates are close in score

**Saved artifacts:** `lr.pkl`, `svm.pkl`, `nb.pkl`, `kmeans.pkl`

---

## 5. Model B — Distractor & Hint Generator (`src/model_b_train.py`)

### 5.1 Distractor Ranker

**Training data:** For each RACE row, the 3 wrong options are ground-truth good distractors. Candidate pool = all content words / noun phrases extracted from the passage via frequency counting.

**Features per candidate:**
- OHE/TF-IDF cosine similarity to correct answer (medium = plausible but wrong)
- Character-level match score vs. correct answer
- Passage frequency of candidate
- Answer length ratio

**Model:** Logistic Regression ranker → at inference, score all passage candidates → top 3 non-answer candidates = distractors. Diversity penalty enforces pairwise cosine distance threshold so all 3 are distinct.

**Word2Vec supplement:** Pre-trained embeddings loaded via `gensim.downloader`. Primary: `word2vec-google-news-300` (~1.6GB). Fallback if disk space is tight: `glove-wiki-gigaword-100` (~130MB, slightly lower quality). Nearest neighbours of correct answer not present in passage become additional candidates before ranking. Model loaded once and cached — never retrained.

### 5.2 Hint Scorer

**Model:** Logistic Regression on sentence-level features:
- Keyword overlap between sentence and question (Jaccard similarity)
- Position of sentence in passage (normalised 0–1)
- Sentence length (normalised)
- OHE cosine similarity of sentence to question

**Inference:** Score all passage sentences → sort descending → return 3 hints (lowest score = most general context, highest score = near-explicit clue).

**Saved artifacts:** `distractor_ranker.pkl`, `hint_scorer.pkl`, `word2vec.model`

---

## 6. Inference API (`src/inference.py`)

Four public functions, each accepting a `use_tfidf: bool` flag:

```python
verify_answer(article, question, options, use_tfidf=False) -> dict
    # Returns: {'predicted': 'B', 'probabilities': {'A': 0.1, 'B': 0.7, ...}, 'correct': True/False}

generate_question(article, answer, use_tfidf=False) -> str
    # Returns: generated question string

get_distractors(article, question, correct_answer, use_tfidf=False) -> list[str]
    # Returns: list of 3 distractor strings

get_hints(article, question, use_tfidf=False) -> list[str]
    # Returns: list of 3 hint strings, ordered general → specific
```

All vectorizers and models loaded once at module level with `joblib.load()`.

---

## 7. Evaluation (`src/evaluate.py`)

Results saved to `models/eval_results.json`.

### Model A
| Metric | Method |
|---|---|
| Accuracy | `accuracy_score` on test set |
| Macro F1 | `f1_score(average='macro')` |
| Exact Match | Fraction of questions where top-ranked option = gold answer |
| Confusion Matrix | 2×2 correct/incorrect |

### Model B
| Metric | Method |
|---|---|
| Distractor Precision/Recall/F1 | Compare top-3 generated vs. original RACE wrong options |
| Distractor Accuracy | Fraction where top-ranked candidate ≠ correct answer |
| Hint R² | Regression score between predicted relevance scores and gold cosine-similarity labels |

### K-Means
| Metric | Method |
|---|---|
| Silhouette Score | `silhouette_score` on 10k subsample |
| Clustering Purity | Fraction of majority label per cluster, averaged |

**Comparison table:** K-Means clustering purity vs. Label Propagation Macro F1 (semi-supervised, 5% labels) vs. supervised LR Macro F1 vs. supervised SVM Macro F1.

---

## 8. User Interface (`ui/app.py`)

**Sidebar (persistent):**
- Sample loader: paste custom text or load random RACE test sample
- `st.checkbox("Use TF-IDF Features")` — toggles between OHE and TF-IDF at inference time. Both vectorizers `@st.cache_resource` loaded at startup for instant switching.
- Model performance summary (accuracy, F1)

**Screen 1 — Article Input:**
- `st.text_area` for passage input
- "Load Random Sample" button
- "Generate Quiz" button → triggers Model A (question) + Model B (distractors + hints) → stores in `st.session_state`

**Screen 2 — Quiz View:**
- Generated question + 4 `st.radio` options (1 correct + 3 distractors)
- "Check Answer" → Model A verifier → `st.success` (green) or `st.error` (red) with explanation

**Screen 3 — Hint Panel:**
- Progressive reveal: "Show Hint 1" unlocks "Show Hint 2" etc. via `st.session_state`
- "Reveal Answer" button only appears after all 3 hints shown

**Screen 4 — Analytics Dashboard:**
- `st.metric` cards: Accuracy, Macro F1, Precision, Recall for Model A and B
- Confusion matrix (`st.pyplot`)
- Inference latency per request
- Session log table + "Export to CSV" `st.download_button`

---

## 9. Grading Rubric Mapping

| Component | Marks | Implementation |
|---|---|---|
| EDA & Preprocessing | 10 | `notebooks/EDA.ipynb` + `src/preprocessing.py` |
| Model A — Traditional ML | 15 | LR + SVM in `model_a_train.py` |
| Model A — Unsupervised/Semi-Supervised | 20 | K-Means + Label Propagation in `model_a_train.py` |
| Model A — Ensemble | 5 | Soft-vote LR + SVM + NB |
| Model B — Distractor Gen | 15 | LR ranker + Word2Vec in `model_b_train.py` |
| Model B — Hint Gen | 10 | LR hint scorer in `model_b_train.py` |
| User Interface | 15 | 4-screen Streamlit app in `ui/` |
| Final Report | 5 | Separate deliverable |
| Code Quality | 5 | Modular structure, documented functions |
| **TOTAL** | **100** | |

---

## 10. Key Constraints

- All three provided CSVs are identical — use only `train.csv` and split manually
- `fit_transform()` on training data only; `transform()` on val/test
- Keep sparse matrices sparse (never `.toarray()` on full RACE data — memory crash)
- Inference for one article+question must complete in under 10 seconds
- Word2Vec model (~1.6GB) loaded once and cached; not retrained
