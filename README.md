# RACE Reading Comprehension Quiz Generator

An AI-powered quiz generation and answer verification system trained on the [RACE](https://huggingface.co/datasets/ehovy/race) reading comprehension dataset. Paste any English passage and the system generates a multiple-choice quiz, verifies your answers, and provides graduated hints — all using classical ML (no neural networks required at inference time).

---

## What it does

| Capability | Model | Approach |
|---|---|---|
| Answer verification | Model A — ensemble | Logistic Regression + SVM + Naive Bayes on OHE features |
| Unsupervised clustering | Model A | MiniBatchKMeans (k=4) on OHE features |
| Semi-supervised labeling | Model A | Label Propagation (5% seed labels) |
| Distractor generation | Model B | Logistic regression ranker over passage candidates + GloVe |
| Hint ranking | Model B | Ridge regression on sentence features |
| Question generation | Rule-based | OHE cosine sentence selection + Wh-word templates |

---

## Project structure

```
.
├── data/
│   ├── raw/              # RACE CSV files (not tracked — download separately)
│   └── processed/        # Preprocessed .npz feature matrices and .pkl dataframes
├── models/
│   ├── model_a/traditional/   # lr.pkl, svm.pkl, nb.pkl, kmeans.pkl, label_prop_knn.pkl
│   └── model_b/traditional/   # distractor_ranker.pkl, hint_scorer.pkl, word2vec.model
├── vectorizers/          # ohe_vectorizer.pkl, tfidf_vectorizer.pkl
├── src/
│   ├── preprocessing.py  # Dataset loading, feature engineering, train/val/test splits
│   ├── model_a_train.py  # Supervised, unsupervised, semi-supervised training + question gen
│   ├── model_b_train.py  # Distractor ranker and hint scorer training
│   ├── inference.py      # Public API: verify_answer, generate_question, get_distractors, get_hints
│   └── evaluate.py       # Evaluation metrics and comparison table
├── ui/
│   ├── app.py            # Streamlit entry point
│   └── components/       # article_input, quiz_view, hint_panel, analytics
├── notebooks/
│   └── EDA.ipynb         # Exploratory data analysis with visualisations
├── tests/                # pytest test suite (53 tests)
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
```

Download the RACE dataset from Kaggle and place the CSV files at:
```
data/raw/train.csv
data/raw/val.csv
data/raw/test.csv
```

---

## Training pipeline

Run these steps in order. Each step saves artifacts that the next step loads.

```bash
# Step 1 — preprocess data and build feature matrices
python3 -m src.preprocessing

# Step 2 — train Model A (supervised + unsupervised + ensemble)
python3 -m src.model_a_train supervised
python3 -m src.model_a_train unsupervised

# Step 3 — train Model B (distractor ranker + hint scorer)
# Downloads GloVe word vectors (~130 MB) on first run
python3 -m src.model_b_train

# Step 4 — evaluate all models and save results to models/eval_results.json
python3 -m src.evaluate
```

---

## Launch the UI

```bash
streamlit run ui/app.py
```

Open `http://localhost:8501` in your browser. The sidebar contains a **TF-IDF / OHE toggle** — OHE (one-hot encoding) is the default and primary feature representation; TF-IDF is an optional alternative that can be compared live in the interface.

**Four tabs:**
1. **Article Input** — paste a passage or load a random RACE sample, then click "Generate Quiz"
2. **Quiz** — answer the multiple-choice question; the ensemble verifier checks your answer
3. **Hints** — reveal up to three graduated hints from the hint scorer
4. **Analytics** — session metrics, confusion matrix, inference latency, CSV export

---

## Run tests

```bash
pytest tests/ -v
```

53 tests covering preprocessing, Model A, Model B, and the inference API. Integration tests for trained artifacts are skipped automatically if artifacts are not present.

---

## Evaluation results

| Method | Metric | Score |
|---|---|---|
| K-Means (k=4) | Purity | 0.750 |
| Label Propagation (5% labels) | Macro-F1 | 0.430 |
| Logistic Regression | Macro-F1 | 0.476 |
| Ensemble LR+SVM+NB | Exact Match | 0.289 |
| Distractor Generation | ROUGE-1 | 0.133 |
| Question Generation | ROUGE-1 | 0.184 |

---

## Feature toggle: OHE vs TF-IDF

All inference functions accept a `use_tfidf: bool` parameter. Set it via the sidebar toggle in the UI or pass it directly:

```python
from src.inference import verify_answer, get_distractors

result = verify_answer(article, question, options, use_tfidf=False)   # OHE (default)
result = verify_answer(article, question, options, use_tfidf=True)    # TF-IDF
```

---

## Tech stack

Python 3.9 · scikit-learn 1.6 · pandas 2.0 · scipy · gensim 4.3 (GloVe) · Streamlit 1.28 · plotly · pytest · joblib
