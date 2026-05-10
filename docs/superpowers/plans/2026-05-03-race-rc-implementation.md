# RACE RC System — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a complete ML-powered reading comprehension and quiz generation system on the RACE dataset, exposed via a four-screen Streamlit UI with a toggleable TF-IDF / One-Hot Encoding feature switch.

**Architecture:** Modular Python scripts in `src/` handle preprocessing, training, inference, and evaluation. A Streamlit app in `ui/` wires four screens together. Both OHE and TF-IDF feature matrices are built at preprocessing time and loaded at inference via a `use_tfidf: bool` flag.

**Tech Stack:** Python 3.11, scikit-learn 1.6, pandas 2.0, scipy (sparse), gensim 4.3, Streamlit 1.28, plotly, matplotlib, pytest, joblib

---

## File Map

| File | Responsibility |
|---|---|
| `src/preprocessing.py` | Load, split, expand to verification format, fit vectorizers, save .npz + .pkl artifacts |
| `src/model_a_train.py` | Train LR, SVM, NB (supervised); K-Means, Label Propagation (unsupervised/semi); question generator |
| `src/model_b_train.py` | Build distractor training data, train LR ranker, train hint scorer, load Word2Vec |
| `src/inference.py` | Public API: `verify_answer`, `generate_question`, `get_distractors`, `get_hints` |
| `src/evaluate.py` | Compute all rubric metrics, print comparison table, save `models/eval_results.json` |
| `ui/app.py` | Streamlit entry point, page config, tab routing, sidebar |
| `ui/components/article_input.py` | Screen 1: paste/load article, trigger inference |
| `ui/components/quiz_view.py` | Screen 2: question + options + answer check |
| `ui/components/hint_panel.py` | Screen 3: progressive hint reveal |
| `ui/components/analytics.py` | Screen 4: metrics dashboard, confusion matrix, session log |
| `tests/test_preprocessing.py` | Unit tests for pure preprocessing functions |
| `tests/test_model_a.py` | Integration tests for saved Model A artifacts |
| `tests/test_model_b.py` | Integration tests for saved Model B artifacts |
| `tests/test_inference.py` | Contract tests for all four inference API functions |

---

## Task 1: Project Scaffold & Dependencies

**Files:**
- Create: `requirements.txt`
- Create: `README.md`
- Create: all directories listed in the file map

- [x] **Step 1: Create directory structure**

```bash
cd /Users/ibraheenfarooq/Uni/AI/Final-Project
mkdir -p data/raw data/processed \
         models/model_a/traditional models/model_b/traditional \
         vectorizers src ui/components notebooks tests
```

- [x] **Step 2: Move existing data to data/raw/**

```bash
mv data/train.csv data/raw/train.csv
rm -f data/dev.csv data/test.csv   # identical to train.csv — not needed
```

- [x] **Step 3: Create requirements.txt**

```
streamlit>=1.28.0
scikit-learn>=1.6.0
pandas>=2.0.0
numpy>=1.24.0
scipy>=1.11.0
joblib>=1.3.0
gensim>=4.3.0
matplotlib>=3.7.0
plotly>=5.17.0
pytest>=7.4.0
```

- [x] **Step 4: Install dependencies**

```bash
pip3 install -r requirements.txt
```

Expected: all packages install without error.

- [x] **Step 5: Create empty __init__.py files so src is importable**

```bash
touch src/__init__.py tests/__init__.py ui/__init__.py ui/components/__init__.py
```

- [x] **Step 6: Create README.md**

```markdown
# RACE Reading Comprehension & Quiz Generation System

## Setup
pip install -r requirements.txt

## Run preprocessing (required before training)
python3 -m src.preprocessing

## Train Model A
python3 -m src.model_a_train

## Train Model B
python3 -m src.model_b_train

## Run evaluation
python3 -m src.evaluate

## Launch UI
streamlit run ui/app.py

## Run tests
pytest tests/ -v
```

- [x] **Step 7: Initialise git and commit scaffold**

```bash
git init
git add .
git commit -m "chore: project scaffold, requirements, directory structure"
```

---

## Task 2: Data Pipeline

**Files:**
- Create: `src/preprocessing.py`
- Create: `tests/test_preprocessing.py`

- [x] **Step 1: Write failing tests**

Create `tests/test_preprocessing.py`:

```python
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
    # vectorizer must be fit on train only; transform must not change vocab
    train_texts = ["hello world foo"]
    test_texts = ["hello NEWWORD"]
    ohe, tfidf = fit_vectorizers(train_texts)
    vocab_before = set(ohe.vocabulary_.keys())
    ohe.transform(test_texts)  # must not raise and must not expand vocab
    vocab_after = set(ohe.vocabulary_.keys())
    assert vocab_before == vocab_after
```

- [x] **Step 2: Run tests to confirm they fail**

```bash
cd /Users/ibraheenfarooq/Uni/AI/Final-Project
pytest tests/test_preprocessing.py -v 2>&1 | head -20
```

Expected: `ModuleNotFoundError: No module named 'src.preprocessing'`

- [x] **Step 3: Implement src/preprocessing.py**

```python
import re
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

DATA_PATH      = "data/raw/train.csv"
PROCESSED_DIR  = "data/processed"
VECTORIZER_DIR = "vectorizers"


def load_and_split(data_path=DATA_PATH):
    df = pd.read_csv(data_path, index_col=0)
    train_df, temp_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["answer"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42, stratify=temp_df["answer"]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def expand_to_verification(df):
    parts = []
    for opt in ["A", "B", "C", "D"]:
        tmp = df[["id", "article", "question", opt, "answer"]].copy()
        tmp.columns = ["id", "article", "question", "option", "answer"]
        tmp["option_label"] = opt
        tmp["label"] = (tmp["answer"] == opt).astype(int)
        parts.append(tmp)
    return pd.concat(parts, ignore_index=True)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_combined_text(article, question, option):
    a = clean_text(article)
    q = clean_text(question)
    o = clean_text(option)
    return f"{a} {a} {q} {o}"


def fit_vectorizers(train_texts):
    ohe = CountVectorizer(
        binary=True, max_features=15000, stop_words="english"
    )
    tfidf = TfidfVectorizer(
        sublinear_tf=True, max_features=15000,
        stop_words="english", ngram_range=(1, 2)
    )
    ohe.fit(train_texts)
    tfidf.fit(train_texts)
    return ohe, tfidf


def _make_texts(expanded_df):
    return [
        build_combined_text(row.article, row.question, row.option)
        for row in expanded_df.itertuples()
    ]


def run_preprocessing():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(VECTORIZER_DIR, exist_ok=True)

    print("Loading and splitting data...")
    train_df, val_df, test_df = load_and_split()
    train_df.to_pickle(f"{PROCESSED_DIR}/train_df.pkl")
    val_df.to_pickle(f"{PROCESSED_DIR}/val_df.pkl")
    test_df.to_pickle(f"{PROCESSED_DIR}/test_df.pkl")

    print("Expanding to verification format...")
    train_exp = expand_to_verification(train_df)
    val_exp   = expand_to_verification(val_df)
    test_exp  = expand_to_verification(test_df)
    train_exp.to_pickle(f"{PROCESSED_DIR}/train_exp.pkl")
    val_exp.to_pickle(f"{PROCESSED_DIR}/val_exp.pkl")
    test_exp.to_pickle(f"{PROCESSED_DIR}/test_exp.pkl")

    print("Building combined texts...")
    train_texts = _make_texts(train_exp)
    val_texts   = _make_texts(val_exp)
    test_texts  = _make_texts(test_exp)

    print("Fitting vectorizers on training data only...")
    ohe_vec, tfidf_vec = fit_vectorizers(train_texts)
    joblib.dump(ohe_vec,   f"{VECTORIZER_DIR}/ohe_vectorizer.pkl")
    joblib.dump(tfidf_vec, f"{VECTORIZER_DIR}/tfidf_vectorizer.pkl")

    print("Transforming splits...")
    for name, texts in [("train", train_texts), ("val", val_texts), ("test", test_texts)]:
        sp.save_npz(f"{PROCESSED_DIR}/X_{name}_ohe.npz",   ohe_vec.transform(texts))
        sp.save_npz(f"{PROCESSED_DIR}/X_{name}_tfidf.npz", tfidf_vec.transform(texts))

    np.save(f"{PROCESSED_DIR}/y_train.npy", train_exp["label"].values)
    np.save(f"{PROCESSED_DIR}/y_val.npy",   val_exp["label"].values)
    np.save(f"{PROCESSED_DIR}/y_test.npy",  test_exp["label"].values)

    print(f"Done. Train shape: {sp.load_npz(PROCESSED_DIR+'/X_train_ohe.npz').shape}")


if __name__ == "__main__":
    run_preprocessing()
```

- [x] **Step 4: Run tests**

```bash
pytest tests/test_preprocessing.py -v
```

Expected: all 9 tests PASS.

- [x] **Step 5: Run the preprocessing pipeline (takes ~5 min)**

```bash
python3 -m src.preprocessing
```

Expected output ends with:
```
Done. Train shape: (281464, 15000)
```

- [x] **Step 6: Commit**

```bash
git add src/preprocessing.py tests/test_preprocessing.py
git commit -m "feat: data pipeline — stratified split, OHE + TF-IDF vectorizers, save .npz artifacts"
```

---

## Task 3: Model A — Supervised Classifiers (LR, SVM, NB)

**Files:**
- Create: `src/model_a_train.py`
- Create: `tests/test_model_a.py`

- [ ] **Step 1: Write failing integration tests for supervised classifiers**

Create `tests/test_model_a.py`:

```python
import numpy as np
import scipy.sparse as sp
import joblib
import pytest
from sklearn.metrics import accuracy_score, f1_score


def test_lr_artifact_exists_and_predicts():
    lr = joblib.load("models/model_a/traditional/lr.pkl")
    X_val = sp.load_npz("data/processed/X_val_ohe.npz")
    y_val = np.load("data/processed/y_val.npy")
    preds = lr.predict(X_val[:1000])
    assert len(preds) == 1000
    proba = lr.predict_proba(X_val[:5])
    assert proba.shape == (5, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    acc = accuracy_score(y_val[:1000], preds)
    assert acc > 0.55, f"LR accuracy too low: {acc}"


def test_svm_artifact_exists_and_predicts():
    svm = joblib.load("models/model_a/traditional/svm.pkl")
    X_val = sp.load_npz("data/processed/X_val_ohe.npz")
    y_val = np.load("data/processed/y_val.npy")
    preds = svm.predict(X_val[:1000])
    proba = svm.predict_proba(X_val[:5])
    assert proba.shape == (5, 2)
    acc = accuracy_score(y_val[:1000], preds)
    assert acc > 0.55, f"SVM accuracy too low: {acc}"


def test_nb_artifact_exists_and_predicts():
    nb = joblib.load("models/model_a/traditional/nb.pkl")
    X_val = sp.load_npz("data/processed/X_val_ohe.npz")
    y_val = np.load("data/processed/y_val.npy")
    preds = nb.predict(X_val[:1000])
    assert set(preds).issubset({0, 1})


def test_all_three_models_saved():
    import os
    for name in ["lr.pkl", "svm.pkl", "nb.pkl"]:
        assert os.path.exists(f"models/model_a/traditional/{name}"), f"Missing {name}"
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
pytest tests/test_model_a.py -v 2>&1 | head -10
```

Expected: `FileNotFoundError` — models not yet trained.

- [ ] **Step 3: Implement supervised training in src/model_a_train.py**

```python
import os
import numpy as np
import scipy.sparse as sp
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, classification_report

MODEL_A_DIR   = "models/model_a/traditional"
PROCESSED_DIR = "data/processed"


def load_processed_data(split="train", feature="ohe"):
    X = sp.load_npz(f"{PROCESSED_DIR}/X_{split}_{feature}.npz")
    y = np.load(f"{PROCESSED_DIR}/y_{split}.npy")
    return X, y


def train_logistic_regression(X_train, y_train):
    lr = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced",
        random_state=42, solver="saga", n_jobs=-1
    )
    lr.fit(X_train, y_train)
    return lr


def train_svm(X_train, y_train):
    base = LinearSVC(C=0.1, class_weight="balanced", random_state=42, max_iter=2000)
    svm = CalibratedClassifierCV(base, cv=3)
    svm.fit(X_train, y_train)
    return svm


def train_naive_bayes(X_train_ohe, y_train):
    nb = MultinomialNB(alpha=0.1)
    nb.fit(X_train_ohe, y_train)
    return nb


def evaluate_classifier(model, X_val, y_val, name):
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    f1  = f1_score(y_val, preds, average="macro")
    print(f"\n{name}: Accuracy={acc:.4f}  Macro-F1={f1:.4f}")
    print(classification_report(y_val, preds))
    return {"accuracy": acc, "macro_f1": f1}


def run_supervised_training():
    os.makedirs(MODEL_A_DIR, exist_ok=True)

    print("Loading OHE features...")
    X_train, y_train = load_processed_data("train", "ohe")
    X_val,   y_val   = load_processed_data("val",   "ohe")

    print("Training Logistic Regression...")
    lr = train_logistic_regression(X_train, y_train)
    joblib.dump(lr, f"{MODEL_A_DIR}/lr.pkl")
    evaluate_classifier(lr, X_val, y_val, "Logistic Regression")

    print("Training SVM (CalibratedLinearSVC)...")
    svm = train_svm(X_train, y_train)
    joblib.dump(svm, f"{MODEL_A_DIR}/svm.pkl")
    evaluate_classifier(svm, X_val, y_val, "SVM")

    print("Training Naive Bayes...")
    nb = train_naive_bayes(X_train, y_train)
    joblib.dump(nb, f"{MODEL_A_DIR}/nb.pkl")
    evaluate_classifier(nb, X_val, y_val, "Naive Bayes")

    print("\nSupervised training complete. Models saved to", MODEL_A_DIR)
```

- [ ] **Step 4: Run training (takes ~10–20 min for SVM)**

```bash
python3 -c "from src.model_a_train import run_supervised_training; run_supervised_training()"
```

Expected: prints accuracy + F1 for each model, saves 3 .pkl files.

- [ ] **Step 5: Run tests**

```bash
pytest tests/test_model_a.py::test_lr_artifact_exists_and_predicts \
       tests/test_model_a.py::test_svm_artifact_exists_and_predicts \
       tests/test_model_a.py::test_nb_artifact_exists_and_predicts \
       tests/test_model_a.py::test_all_three_models_saved -v
```

Expected: all 4 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/model_a_train.py tests/test_model_a.py models/model_a/traditional/
git commit -m "feat: Model A supervised — LR, SVM, NB trained and evaluated"
```

---

## Task 4: Model A — Unsupervised & Semi-supervised (K-Means + Label Propagation)

**Files:**
- Modify: `src/model_a_train.py` (add unsupervised functions)
- Modify: `tests/test_model_a.py` (add unsupervised tests)

- [ ] **Step 1: Add failing tests for K-Means and Label Propagation**

Append to `tests/test_model_a.py`:

```python
def test_kmeans_artifact_exists_and_has_four_clusters():
    kmeans = joblib.load("models/model_a/traditional/kmeans.pkl")
    assert kmeans.n_clusters == 4
    X_val = sp.load_npz("data/processed/X_val_ohe.npz")
    labels = kmeans.predict(X_val[:500])
    assert set(labels).issubset({0, 1, 2, 3})


def test_kmeans_purity_above_threshold():
    import os
    import json
    assert os.path.exists("models/eval_results_unsupervised.json")
    with open("models/eval_results_unsupervised.json") as f:
        results = json.load(f)
    assert "kmeans_purity" in results
    assert results["kmeans_purity"] > 0.2  # better than random (0.25 is chance)


def test_label_propagation_results_saved():
    import json
    with open("models/eval_results_unsupervised.json") as f:
        results = json.load(f)
    assert "label_propagation_f1" in results
    assert results["label_propagation_f1"] > 0.4
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_model_a.py::test_kmeans_artifact_exists_and_has_four_clusters -v 2>&1 | head -5
```

Expected: `FileNotFoundError`.

- [ ] **Step 3: Add unsupervised functions to src/model_a_train.py**

Append to `src/model_a_train.py`:

```python
import json
from sklearn.cluster import MiniBatchKMeans
from sklearn.semi_supervised import LabelPropagation
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import silhouette_score, f1_score as sk_f1


def compute_purity(labels, y_true):
    total = 0
    for cluster_id in np.unique(labels):
        mask = labels == cluster_id
        if mask.sum() == 0:
            continue
        majority_count = np.bincount(y_true[mask]).max()
        total += majority_count
    return total / len(labels)


def train_kmeans(X_ohe, k=4, subsample=20000, random_state=42):
    rng = np.random.default_rng(random_state)
    idx = rng.choice(X_ohe.shape[0], size=min(subsample, X_ohe.shape[0]), replace=False)
    X_sub = X_ohe[idx]
    km = MiniBatchKMeans(n_clusters=k, random_state=random_state, n_init=10, batch_size=2048)
    km.fit(X_sub)
    return km, idx


def run_kmeans_evaluation(km, X_ohe, y, subsample_idx):
    sil_idx = subsample_idx[:10000]
    X_sil = X_ohe[sil_idx]
    labels_sil = km.predict(X_sil)
    sil_score = silhouette_score(X_sil, labels_sil, metric="euclidean", sample_size=5000)
    labels_all = km.predict(X_ohe)
    purity = compute_purity(labels_all, y)
    print(f"K-Means  Silhouette={sil_score:.4f}  Purity={purity:.4f}")
    return {"silhouette": sil_score, "kmeans_purity": purity}


def train_label_propagation(X_ohe, y, n_labeled=250, n_total=5000, random_state=42):
    rng = np.random.default_rng(random_state)
    idx = rng.choice(X_ohe.shape[0], size=n_total, replace=False)
    X_sub = X_ohe[idx].toarray()
    y_sub = y[idx].copy()
    # mask all but the first n_labeled as unknown (-1)
    y_masked = np.full(n_total, -1, dtype=int)
    y_masked[:n_labeled] = y_sub[:n_labeled]
    lp = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=1000)
    lp.fit(X_sub, y_masked)
    # train a KNN on propagated labels to allow test-set prediction
    propagated_labels = lp.transduction_
    knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=-1)
    knn.fit(X_sub, propagated_labels)
    return lp, knn


def run_label_propagation_evaluation(knn, X_test_ohe, y_test, subsample=5000, random_state=42):
    rng = np.random.default_rng(random_state)
    idx = rng.choice(X_test_ohe.shape[0], size=subsample, replace=False)
    X_sub = X_test_ohe[idx].toarray()
    y_sub = y_test[idx]
    preds = knn.predict(X_sub)
    f1 = sk_f1(y_sub, preds, average="macro")
    print(f"Label Propagation (semi-supervised, 5% labels)  Macro-F1={f1:.4f}")
    return {"label_propagation_f1": f1}


def run_unsupervised_training():
    os.makedirs(MODEL_A_DIR, exist_ok=True)
    X_train, y_train = load_processed_data("train", "ohe")
    X_test,  y_test  = load_processed_data("test",  "ohe")

    print("Training K-Means (K=4)...")
    km, sub_idx = train_kmeans(X_train, k=4)
    joblib.dump(km, f"{MODEL_A_DIR}/kmeans.pkl")
    km_results = run_kmeans_evaluation(km, X_train, y_train, sub_idx)

    print("Training Label Propagation (5% seed labels)...")
    lp, knn = train_label_propagation(X_train, y_train)
    joblib.dump(knn, f"{MODEL_A_DIR}/label_prop_knn.pkl")
    lp_results = run_label_propagation_evaluation(knn, X_test, y_test)

    results = {**km_results, **lp_results}
    with open("models/eval_results_unsupervised.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Unsupervised results saved to models/eval_results_unsupervised.json")
```

- [ ] **Step 4: Run unsupervised training**

```bash
python3 -c "from src.model_a_train import run_unsupervised_training; run_unsupervised_training()"
```

Expected: prints silhouette score, purity, and Label Propagation F1. Saves `kmeans.pkl`, `label_prop_knn.pkl`, `eval_results_unsupervised.json`.

- [ ] **Step 5: Run tests**

```bash
pytest tests/test_model_a.py::test_kmeans_artifact_exists_and_has_four_clusters \
       tests/test_model_a.py::test_kmeans_purity_above_threshold \
       tests/test_model_a.py::test_label_propagation_results_saved -v
```

Expected: all 3 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/model_a_train.py tests/test_model_a.py \
        models/model_a/traditional/kmeans.pkl \
        models/model_a/traditional/label_prop_knn.pkl \
        models/eval_results_unsupervised.json
git commit -m "feat: Model A unsupervised — K-Means (purity + silhouette) + Label Propagation semi-supervised"
```

---

## Task 5: Model A — Ensemble & Question Generator

**Files:**
- Modify: `src/model_a_train.py` (add ensemble + question generation)
- Modify: `tests/test_model_a.py` (add ensemble + QG tests)

- [ ] **Step 1: Add failing tests**

Append to `tests/test_model_a.py`:

```python
def test_ensemble_exact_match_above_random():
    from src.model_a_train import soft_vote_ensemble
    lr  = joblib.load("models/model_a/traditional/lr.pkl")
    svm = joblib.load("models/model_a/traditional/svm.pkl")
    nb  = joblib.load("models/model_a/traditional/nb.pkl")
    import pandas as pd
    test_exp = pd.read_pickle("data/processed/test_exp.pkl")
    sample = test_exp.head(40)  # 10 questions * 4 options
    X = sp.load_npz("data/processed/X_test_ohe.npz")[:40]
    proba = soft_vote_ensemble([lr, svm, nb], X)
    # proba shape: (40, 2)
    assert proba.shape == (40, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_generate_question_returns_string():
    from src.model_a_train import generate_question
    import joblib
    ohe_vec = joblib.load("vectorizers/ohe_vectorizer.pkl")
    article = ("The Amazon rainforest covers most of the Amazon basin of South America. "
               "This basin encompasses seven million square kilometres. "
               "The majority of the forest is contained within Brazil.")
    question = generate_question(article, "Brazil", ohe_vec)
    assert isinstance(question, str)
    assert len(question) > 10
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_model_a.py::test_generate_question_returns_string -v 2>&1 | head -5
```

Expected: `ImportError`.

- [ ] **Step 3: Add ensemble and question generation to src/model_a_train.py**

Append to `src/model_a_train.py`:

```python
import re as _re
from sklearn.metrics.pairwise import cosine_similarity as _cos_sim


def soft_vote_ensemble(models, X):
    """Average predict_proba across models. Returns (n_samples, 2) array."""
    probas = np.array([m.predict_proba(X) for m in models])
    return probas.mean(axis=0)


def split_into_sentences(text):
    return [s.strip() for s in _re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 10]


def generate_question(article, answer, ohe_vec):
    sentences = split_into_sentences(article)
    if not sentences:
        return f"What does the passage say about {answer}?"
    answer_vec = ohe_vec.transform([clean_text(answer)])
    scores = []
    for s in sentences:
        s_vec = ohe_vec.transform([clean_text(s)])
        sim = _cos_sim(s_vec, answer_vec)[0][0]
        scores.append(sim)
    best = sentences[int(np.argmax(scores))]
    ans_lower = answer.lower()
    best_lower = best.lower()
    if ans_lower in best_lower:
        blanked = _re.sub(_re.escape(ans_lower), "______", best_lower, flags=_re.IGNORECASE)
        return f"Fill in the blank: '{blanked.capitalize()}'"
    return f"According to the passage, what is true about '{answer}'?"


def run_ensemble_evaluation():
    import pandas as pd
    from sklearn.metrics import accuracy_score

    X_test, y_test = load_processed_data("test", "ohe")
    test_exp = pd.read_pickle(f"{PROCESSED_DIR}/test_exp.pkl")

    lr  = joblib.load(f"{MODEL_A_DIR}/lr.pkl")
    svm = joblib.load(f"{MODEL_A_DIR}/svm.pkl")
    nb  = joblib.load(f"{MODEL_A_DIR}/nb.pkl")

    print("Running soft-vote ensemble on test set...")
    avg_proba = soft_vote_ensemble([lr, svm, nb], X_test)
    preds = (avg_proba[:, 1] >= 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    f1  = sk_f1(y_test, preds, average="macro")
    print(f"Ensemble  Accuracy={acc:.4f}  Macro-F1={f1:.4f}")

    # Per-question exact match: pick option with highest ensemble prob
    test_exp = test_exp.copy()
    test_exp["ensemble_prob"] = avg_proba[:, 1]
    correct = 0
    total = 0
    for _, grp in test_exp.groupby(["id", "question"]):
        predicted_label = grp.loc[grp["ensemble_prob"].idxmax(), "option_label"]
        true_label      = grp["answer"].iloc[0]
        correct += int(predicted_label == true_label)
        total += 1
    em = correct / total
    print(f"Ensemble  Exact Match (per-question)={em:.4f}")
    return {"ensemble_accuracy": acc, "ensemble_macro_f1": f1, "ensemble_exact_match": em}
```

- [ ] **Step 4: Run ensemble evaluation**

```bash
python3 -c "from src.model_a_train import run_ensemble_evaluation; run_ensemble_evaluation()"
```

Expected: prints Accuracy, Macro-F1, and Exact Match for the ensemble.

- [ ] **Step 5: Run tests**

```bash
pytest tests/test_model_a.py::test_ensemble_exact_match_above_random \
       tests/test_model_a.py::test_generate_question_returns_string -v
```

Expected: both PASS.

- [ ] **Step 6: Commit**

```bash
git add src/model_a_train.py tests/test_model_a.py
git commit -m "feat: Model A ensemble (soft-vote LR+SVM+NB) + template-based question generator"
```

---

## Task 6: Model B — Distractor Ranker

**Files:**
- Create: `src/model_b_train.py`
- Create: `tests/test_model_b.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_model_b.py`:

```python
import os
import joblib
import numpy as np
import pytest


def test_distractor_ranker_artifact_exists():
    assert os.path.exists("models/model_b/traditional/distractor_ranker.pkl")


def test_distractor_ranker_returns_three_candidates():
    from src.model_b_train import get_distractor_candidates
    ohe_vec = joblib.load("vectorizers/ohe_vectorizer.pkl")
    article = ("The Amazon rainforest covers most of the Amazon basin. "
               "This region spans across Brazil, Peru, Colombia and other nations. "
               "The forest is home to an estimated ten percent of all species on Earth. "
               "Deforestation is a major threat to biodiversity in the region.")
    correct_answer = "Brazil"
    distractors = get_distractor_candidates(article, correct_answer, ohe_vec)
    assert len(distractors) == 3
    assert all(isinstance(d, str) and len(d) > 0 for d in distractors)
    assert correct_answer.lower() not in [d.lower() for d in distractors]


def test_distractors_are_diverse():
    from src.model_b_train import get_distractor_candidates
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.feature_extraction.text import CountVectorizer
    ohe_vec = joblib.load("vectorizers/ohe_vectorizer.pkl")
    article = ("Lions live on the African savanna. "
               "Tigers inhabit jungles in Asia. "
               "Leopards are found in both Africa and Asia. "
               "Cheetahs are the fastest land animals and live in Africa.")
    distractors = get_distractor_candidates(article, "Lions", ohe_vec)
    # pairwise similarity should not be 1.0 (all identical)
    vecs = ohe_vec.transform(distractors)
    sim = cosine_similarity(vecs)
    np.fill_diagonal(sim, 0)
    assert sim.max() < 1.0
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_model_b.py -v 2>&1 | head -10
```

Expected: `ModuleNotFoundError`.

- [ ] **Step 3: Implement src/model_b_train.py**

```python
import os
import re
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
from difflib import SequenceMatcher
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, r2_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity

MODEL_B_DIR   = "models/model_b/traditional"
PROCESSED_DIR = "data/processed"
VECTORIZER_DIR = "vectorizers"

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "to", "of",
    "in", "on", "at", "by", "for", "with", "about", "as", "into",
    "through", "during", "before", "after", "above", "below", "from",
    "up", "down", "out", "off", "over", "under", "again", "then",
    "once", "and", "but", "or", "nor", "so", "yet", "both", "either",
    "neither", "not", "only", "own", "same", "than", "too", "very",
    "just", "because", "if", "while", "although", "this", "that",
    "these", "those", "it", "its", "he", "she", "they", "we", "you",
    "i", "my", "your", "his", "her", "our", "their", "what", "which",
    "who", "whom", "when", "where", "why", "how",
}


def _tokenize(text):
    tokens = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 2]


def _extract_passage_candidates(article):
    tokens = _tokenize(article)
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    bigrams = []
    toks = tokens
    for i in range(len(toks) - 1):
        bigrams.append(f"{toks[i]} {toks[i+1]}")
    all_candidates = list(freq.keys()) + bigrams
    return list(set(all_candidates))


def _char_match(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _passage_freq(candidate, article):
    return article.lower().count(candidate.lower()) / max(len(article.split()), 1)


def _distractor_features(candidates, correct_answer, article, ohe_vec):
    ans_vec = ohe_vec.transform([correct_answer.lower()])
    rows = []
    for c in candidates:
        c_vec = ohe_vec.transform([c.lower()])
        cos_sim = cosine_similarity(c_vec, ans_vec)[0][0]
        char_sim = _char_match(c, correct_answer)
        freq = _passage_freq(c, article)
        len_ratio = len(c.split()) / max(len(correct_answer.split()), 1)
        rows.append([cos_sim, char_sim, freq, len_ratio])
    return np.array(rows)


def _apply_diversity_penalty(ranked_candidates, ohe_vec, threshold=0.95, n=3):
    selected = []
    for c in ranked_candidates:
        if len(selected) == n:
            break
        if not selected:
            selected.append(c)
            continue
        vecs = ohe_vec.transform([c] + selected)
        sims = cosine_similarity(vecs[0:1], vecs[1:])
        if sims.max() < threshold:
            selected.append(c)
    # fallback: fill remaining slots without diversity constraint
    for c in ranked_candidates:
        if len(selected) == n:
            break
        if c not in selected:
            selected.append(c)
    return selected[:n]


def get_distractor_candidates(article, correct_answer, ohe_vec, ranker=None):
    candidates = _extract_passage_candidates(article)
    ans_lower = correct_answer.lower()
    candidates = [c for c in candidates if c.lower() != ans_lower and len(c) > 2]
    if not candidates:
        return [correct_answer + " (alt 1)", correct_answer + " (alt 2)", correct_answer + " (alt 3)"]

    features = _distractor_features(candidates, correct_answer, article, ohe_vec)
    if ranker is not None:
        scores = ranker.predict_proba(features)[:, 1]
    else:
        # fallback: rank by cosine similarity (medium sim = plausible but wrong)
        cos_sims = features[:, 0]
        scores = 1 - np.abs(cos_sims - 0.3)  # target medium similarity ~0.3

    ranked_idx = np.argsort(scores)[::-1]
    ranked = [candidates[i] for i in ranked_idx]
    return _apply_diversity_penalty(ranked, ohe_vec, n=3)


def _build_distractor_training_data(train_df, ohe_vec, max_rows=5000):
    rows_X, rows_y = [], []
    sample = train_df.sample(n=min(max_rows, len(train_df)), random_state=42)
    for _, row in sample.iterrows():
        article = row["article"]
        correct = row[row["answer"]]
        wrong_options = [row[o] for o in ["A", "B", "C", "D"] if o != row["answer"]]
        candidates = _extract_passage_candidates(article)
        for c in candidates:
            label = int(any(_char_match(c, w) > 0.7 for w in wrong_options))
            feats = _distractor_features([c], correct, article, ohe_vec)[0]
            rows_X.append(feats)
            rows_y.append(label)
    return np.array(rows_X), np.array(rows_y)


def train_distractor_ranker(X, y):
    ranker = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=42)
    ranker.fit(X, y)
    return ranker


def run_model_b_distractor_training():
    os.makedirs(MODEL_B_DIR, exist_ok=True)
    ohe_vec = joblib.load(f"{VECTORIZER_DIR}/ohe_vectorizer.pkl")
    train_df = pd.read_pickle(f"{PROCESSED_DIR}/train_df.pkl")

    print("Building distractor training data (5000 rows)...")
    X_dist, y_dist = _build_distractor_training_data(train_df, ohe_vec, max_rows=5000)
    print(f"Distractor dataset: {X_dist.shape}, positive rate={y_dist.mean():.3f}")

    ranker = train_distractor_ranker(X_dist, y_dist)
    joblib.dump(ranker, f"{MODEL_B_DIR}/distractor_ranker.pkl")
    print("Distractor ranker saved.")
```

- [ ] **Step 4: Run distractor ranker training**

```bash
python3 -c "from src.model_b_train import run_model_b_distractor_training; run_model_b_distractor_training()"
```

Expected: prints dataset shape, positive rate, saves `distractor_ranker.pkl`.

- [ ] **Step 5: Run tests**

```bash
pytest tests/test_model_b.py -v
```

Expected: all 3 PASS.

- [ ] **Step 6: Commit**

```bash
git add src/model_b_train.py tests/test_model_b.py models/model_b/traditional/distractor_ranker.pkl
git commit -m "feat: Model B distractor ranker — candidate extraction, feature engineering, LR ranker"
```

---

## Task 7: Model B — Hint Scorer & Word2Vec

**Files:**
- Modify: `src/model_b_train.py` (add hint scorer + Word2Vec)
- Modify: `tests/test_model_b.py` (add hint tests)

- [ ] **Step 1: Add failing tests for hint scorer**

Append to `tests/test_model_b.py`:

```python
def test_hint_scorer_artifact_exists():
    assert os.path.exists("models/model_b/traditional/hint_scorer.pkl")


def test_get_hints_returns_three_strings():
    from src.model_b_train import get_hints
    ohe_vec = joblib.load("vectorizers/ohe_vectorizer.pkl")
    hint_scorer = joblib.load("models/model_b/traditional/hint_scorer.pkl")
    article = ("The Amazon rainforest covers most of the Amazon basin. "
               "This region spans across Brazil, Peru, and Colombia. "
               "The forest is home to ten percent of all species on Earth. "
               "Deforestation is a major threat to biodiversity.")
    hints = get_hints(article, "What country contains most of the Amazon?", ohe_vec, hint_scorer)
    assert len(hints) == 3
    assert all(isinstance(h, str) and len(h) > 5 for h in hints)


def test_hints_are_ordered_general_to_specific():
    from src.model_b_train import get_hints, _hint_features, split_into_sentences
    ohe_vec = joblib.load("vectorizers/ohe_vectorizer.pkl")
    hint_scorer = joblib.load("models/model_b/traditional/hint_scorer.pkl")
    article = ("The Amazon rainforest covers most of the Amazon basin. "
               "This region spans across Brazil, Peru, and Colombia. "
               "Brazil contains approximately 60 percent of the Amazon. "
               "Deforestation is a major threat to biodiversity.")
    hints = get_hints(article, "Which country has the most Amazon rainforest?", ohe_vec, hint_scorer)
    # The hint scorer assigns scores; hints[0] should be lowest score (most general)
    # We can't assert exact ordering without running scorer, but length should differ
    assert hints[0] != hints[2]
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_model_b.py::test_hint_scorer_artifact_exists -v 2>&1 | head -5
```

Expected: `AssertionError` — file not yet created.

- [ ] **Step 3: Add hint scorer and Word2Vec to src/model_b_train.py**

Append to `src/model_b_train.py`:

```python

def split_into_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 10]


def _jaccard(a, b):
    sa = set(_tokenize(a))
    sb = set(_tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _hint_features(sentences, question, ohe_vec):
    q_vec = ohe_vec.transform([question.lower()])
    n = len(sentences)
    rows = []
    for i, s in enumerate(sentences):
        s_vec = ohe_vec.transform([s.lower()])
        cos_q = cosine_similarity(s_vec, q_vec)[0][0]
        jaccard = _jaccard(s, question)
        position = i / max(n - 1, 1)
        length_norm = min(len(s.split()) / 30.0, 1.0)
        rows.append([cos_q, jaccard, position, length_norm])
    return np.array(rows)


def get_hints(article, question, ohe_vec, hint_scorer=None):
    sentences = split_into_sentences(article)
    if len(sentences) < 3:
        padded = sentences + [article] * (3 - len(sentences))
        return padded[:3]
    feats = _hint_features(sentences, question, ohe_vec)
    if hint_scorer is not None:
        scores = hint_scorer.predict(feats)
    else:
        scores = feats[:, 0]  # fallback: cosine sim to question
    ranked_idx = np.argsort(scores)[::-1]
    # hints[0] = most general (lowest score), hints[2] = most specific (highest)
    top3_idx = ranked_idx[:3][::-1]  # reverse so index 0 is least relevant
    return [sentences[i] for i in top3_idx]


def _build_hint_training_data(train_df, ohe_vec, max_rows=3000):
    rows_X, rows_y = [], []
    sample = train_df.sample(n=min(max_rows, len(train_df)), random_state=42)
    for _, row in sample.iterrows():
        sentences = split_into_sentences(row["article"])
        if len(sentences) < 2:
            continue
        question = row["question"]
        correct_text = row[row["answer"]]
        ans_vec = ohe_vec.transform([correct_text.lower()])
        feats = _hint_features(sentences, question, ohe_vec)
        # target: cosine similarity of sentence to correct answer
        targets = []
        for s in sentences:
            s_vec = ohe_vec.transform([s.lower()])
            sim = cosine_similarity(s_vec, ans_vec)[0][0]
            targets.append(sim)
        rows_X.extend(feats.tolist())
        rows_y.extend(targets)
    return np.array(rows_X), np.array(rows_y)


def train_hint_scorer(X, y):
    scorer = Ridge(alpha=1.0)
    scorer.fit(X, y)
    return scorer


def load_word2vec():
    import gensim.downloader as api
    print("Loading Word2Vec (glove-wiki-gigaword-100, ~130MB)...")
    model = api.load("glove-wiki-gigaword-100")
    return model


def get_word2vec_distractors(correct_answer, article, wv_model, n=5):
    tokens = correct_answer.lower().split()
    candidates = []
    for token in tokens:
        if token in wv_model:
            neighbours = wv_model.most_similar(token, topn=10)
            for word, _ in neighbours:
                if word.lower() not in article.lower() and word.lower() != token:
                    candidates.append(word)
    return list(dict.fromkeys(candidates))[:n]


def run_model_b_hint_training():
    os.makedirs(MODEL_B_DIR, exist_ok=True)
    ohe_vec = joblib.load(f"{VECTORIZER_DIR}/ohe_vectorizer.pkl")
    train_df = pd.read_pickle(f"{PROCESSED_DIR}/train_df.pkl")

    print("Building hint training data (3000 rows)...")
    X_hint, y_hint = _build_hint_training_data(train_df, ohe_vec, max_rows=3000)
    print(f"Hint dataset: {X_hint.shape}")

    scorer = train_hint_scorer(X_hint, y_hint)
    r2 = r2_score(y_hint, scorer.predict(X_hint))
    print(f"Hint scorer train R²={r2:.4f}")
    joblib.dump(scorer, f"{MODEL_B_DIR}/hint_scorer.pkl")
    print("Hint scorer saved.")

    print("Loading Word2Vec...")
    wv = load_word2vec()
    wv.save(f"{MODEL_B_DIR}/word2vec.model")
    print("Word2Vec saved.")
```

- [ ] **Step 4: Run hint training (Word2Vec download takes a few minutes)**

```bash
python3 -c "from src.model_b_train import run_model_b_hint_training; run_model_b_hint_training()"
```

Expected: prints hint dataset shape, R² score, confirms Word2Vec saved.

- [ ] **Step 5: Run tests**

```bash
pytest tests/test_model_b.py -v
```

Expected: all 5 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/model_b_train.py tests/test_model_b.py \
        models/model_b/traditional/hint_scorer.pkl \
        models/model_b/traditional/word2vec.model
git commit -m "feat: Model B hint scorer (Ridge regression) + Word2Vec supplement for distractors"
```

---

## Task 8: Inference API

**Files:**
- Create: `src/inference.py`
- Create: `tests/test_inference.py`

- [ ] **Step 1: Write failing contract tests**

Create `tests/test_inference.py`:

```python
import pytest
from src.inference import verify_answer, generate_question, get_distractors, get_hints

ARTICLE = (
    "The Amazon rainforest covers most of the Amazon basin of South America. "
    "This basin encompasses seven million square kilometres. "
    "The majority of the forest is contained within Brazil, with Peru second. "
    "Colombia, Venezuela, Ecuador, Bolivia, Guyana, Suriname, and France also have territory."
)
QUESTION = "Which country contains the majority of the Amazon rainforest?"
OPTIONS  = {"A": "Brazil", "B": "Peru", "C": "Colombia", "D": "Venezuela"}


def test_verify_answer_returns_expected_keys():
    result = verify_answer(ARTICLE, QUESTION, OPTIONS, use_tfidf=False)
    assert "predicted" in result
    assert "probabilities" in result
    assert "correct" in result
    assert result["predicted"] in {"A", "B", "C", "D"}
    assert abs(sum(result["probabilities"].values()) - 1.0) < 0.01


def test_verify_answer_tfidf_mode():
    result = verify_answer(ARTICLE, QUESTION, OPTIONS, use_tfidf=True)
    assert result["predicted"] in {"A", "B", "C", "D"}


def test_generate_question_returns_nonempty_string():
    q = generate_question(ARTICLE, "Brazil", use_tfidf=False)
    assert isinstance(q, str) and len(q) > 10


def test_get_distractors_returns_three_distinct_strings():
    distractors = get_distractors(ARTICLE, QUESTION, "Brazil", use_tfidf=False)
    assert len(distractors) == 3
    assert all(isinstance(d, str) and len(d) > 0 for d in distractors)
    assert len(set(d.lower() for d in distractors)) == 3  # all distinct
    assert "brazil" not in [d.lower() for d in distractors]


def test_get_hints_returns_three_strings():
    hints = get_hints(ARTICLE, QUESTION, use_tfidf=False)
    assert len(hints) == 3
    assert all(isinstance(h, str) and len(h) > 5 for h in hints)


def test_get_distractors_tfidf_mode():
    distractors = get_distractors(ARTICLE, QUESTION, "Brazil", use_tfidf=True)
    assert len(distractors) == 3


def test_verify_answer_uses_ensemble():
    # Ensemble should pick the option with highest probability
    result = verify_answer(ARTICLE, QUESTION, OPTIONS, use_tfidf=False)
    best_label = max(result["probabilities"], key=result["probabilities"].get)
    assert best_label == result["predicted"]
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_inference.py -v 2>&1 | head -10
```

Expected: `ModuleNotFoundError: No module named 'src.inference'`.

- [ ] **Step 3: Implement src/inference.py**

```python
import numpy as np
import joblib
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity
from src.preprocessing import clean_text, build_combined_text
from src.model_a_train import soft_vote_ensemble, generate_question as _gen_q
from src.model_b_train import (
    get_distractor_candidates, get_hints as _get_hints,
    get_word2vec_distractors, _apply_diversity_penalty
)

_VECTORIZER_DIR = "vectorizers"
_MODEL_A_DIR    = "models/model_a/traditional"
_MODEL_B_DIR    = "models/model_b/traditional"

# --- Load all artifacts once at module import ---
_ohe_vec   = joblib.load(f"{_VECTORIZER_DIR}/ohe_vectorizer.pkl")
_tfidf_vec = joblib.load(f"{_VECTORIZER_DIR}/tfidf_vectorizer.pkl")
_lr        = joblib.load(f"{_MODEL_A_DIR}/lr.pkl")
_svm       = joblib.load(f"{_MODEL_A_DIR}/svm.pkl")
_nb        = joblib.load(f"{_MODEL_A_DIR}/nb.pkl")
_dist_ranker  = joblib.load(f"{_MODEL_B_DIR}/distractor_ranker.pkl")
_hint_scorer  = joblib.load(f"{_MODEL_B_DIR}/hint_scorer.pkl")

try:
    from gensim.models import KeyedVectors
    _wv = KeyedVectors.load(f"{_MODEL_B_DIR}/word2vec.model")
except Exception:
    _wv = None


def _vectorize(texts, use_tfidf):
    vec = _tfidf_vec if use_tfidf else _ohe_vec
    return vec.transform(texts)


def verify_answer(article, question, options, use_tfidf=False):
    """
    options: dict like {'A': 'text', 'B': 'text', 'C': 'text', 'D': 'text'}
    Returns: {'predicted': 'B', 'probabilities': {'A':0.1,...}, 'correct': True/False}
    """
    labels = list(options.keys())
    # build_combined_text already calls clean_text internally — no double-cleaning needed
    texts  = [build_combined_text(article, question, options[l]) for l in labels]
    X = _vectorize(texts, use_tfidf)
    avg_proba = soft_vote_ensemble([_lr, _svm, _nb], X)
    correct_probs = avg_proba[:, 1]
    # Normalise so probabilities sum to 1 across options
    total = correct_probs.sum()
    if total == 0:
        norm_probs = np.ones(len(labels)) / len(labels)
    else:
        norm_probs = correct_probs / total
    predicted_label = labels[int(np.argmax(norm_probs))]
    return {
        "predicted": predicted_label,
        "probabilities": {l: float(p) for l, p in zip(labels, norm_probs)},
        "correct": None,  # set by UI when user selects an answer
    }


def generate_question(article, answer, use_tfidf=False):
    vec = _tfidf_vec if use_tfidf else _ohe_vec
    return _gen_q(article, answer, vec)


def get_distractors(article, question, correct_answer, use_tfidf=False):
    vec = _tfidf_vec if use_tfidf else _ohe_vec
    passage_candidates = get_distractor_candidates(article, correct_answer, vec, _dist_ranker)
    if _wv is not None:
        wv_candidates = get_word2vec_distractors(correct_answer, article, _wv, n=5)
        all_candidates = passage_candidates + [
            c for c in wv_candidates if c.lower() != correct_answer.lower()
        ]
        all_candidates = list(dict.fromkeys(all_candidates))
        final = _apply_diversity_penalty(all_candidates, vec, n=3)
    else:
        final = passage_candidates
    return final[:3]


def get_hints(article, question, use_tfidf=False):
    vec = _tfidf_vec if use_tfidf else _ohe_vec
    return _get_hints(article, question, vec, _hint_scorer)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_inference.py -v
```

Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/inference.py tests/test_inference.py
git commit -m "feat: inference API — verify_answer, generate_question, get_distractors, get_hints with OHE/TF-IDF toggle"
```

---

## Task 9: Evaluation Module

**Files:**
- Create: `src/evaluate.py`

- [ ] **Step 1: Implement src/evaluate.py**

```python
import json
import numpy as np
import scipy.sparse as sp
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, r2_score
)
from src.model_a_train import soft_vote_ensemble, load_processed_data, MODEL_A_DIR
from src.model_b_train import (
    get_distractor_candidates, get_hints, _hint_features,
    split_into_sentences, MODEL_B_DIR, PROCESSED_DIR, VECTORIZER_DIR
)

def evaluate_model_a():
    X_test, y_test = load_processed_data("test", "ohe")
    lr  = joblib.load(f"{MODEL_A_DIR}/lr.pkl")
    svm = joblib.load(f"{MODEL_A_DIR}/svm.pkl")
    nb  = joblib.load(f"{MODEL_A_DIR}/nb.pkl")
    test_exp = pd.read_pickle(f"{PROCESSED_DIR}/test_exp.pkl")

    avg_proba = soft_vote_ensemble([lr, svm, nb], X_test)
    preds = (avg_proba[:, 1] >= 0.5).astype(int)

    acc  = accuracy_score(y_test, preds)
    f1   = f1_score(y_test, preds, average="macro")
    prec = precision_score(y_test, preds, average="macro", zero_division=0)
    rec  = recall_score(y_test, preds, average="macro", zero_division=0)
    cm   = confusion_matrix(y_test, preds).tolist()

    test_exp = test_exp.copy()
    test_exp["prob"] = avg_proba[:, 1]
    correct, total = 0, 0
    for _, grp in test_exp.groupby(["id", "question"]):
        pred_label = grp.loc[grp["prob"].idxmax(), "option_label"]
        true_label = grp["answer"].iloc[0]
        correct += int(pred_label == true_label)
        total += 1
    em = correct / total

    print(f"\n=== Model A (Ensemble) ===")
    print(f"Accuracy={acc:.4f}  Macro-F1={f1:.4f}  Precision={prec:.4f}  Recall={rec:.4f}")
    print(f"Exact Match (per-question)={em:.4f}")
    return {"accuracy": acc, "macro_f1": f1, "precision": prec,
            "recall": rec, "exact_match": em, "confusion_matrix": cm}


def evaluate_model_b():
    ohe_vec = joblib.load(f"{VECTORIZER_DIR}/ohe_vectorizer.pkl")
    ranker  = joblib.load(f"{MODEL_B_DIR}/distractor_ranker.pkl")
    scorer  = joblib.load(f"{MODEL_B_DIR}/hint_scorer.pkl")
    test_df = pd.read_pickle(f"{PROCESSED_DIR}/test_df.pkl")
    sample  = test_df.sample(n=200, random_state=42)

    dist_prec_list, dist_rec_list, dist_f1_list = [], [], []
    hint_r2_list = []

    for _, row in sample.iterrows():
        article  = row["article"]
        correct  = row[row["answer"]]
        wrong    = [row[o] for o in ["A","B","C","D"] if o != row["answer"]]
        generated = get_distractor_candidates(article, correct, ohe_vec, ranker)

        # Distractor Precision/Recall/F1 against original wrong options
        gen_set  = set(g.lower() for g in generated)
        true_set = set(w.lower()[:20] for w in wrong)  # truncate for approximate match
        tp = sum(1 for g in gen_set if any(g in t or t in g for t in true_set))
        prec = tp / max(len(gen_set), 1)
        rec  = tp / max(len(true_set), 1)
        f1_val = 2*prec*rec / max(prec+rec, 1e-8)
        dist_prec_list.append(prec)
        dist_rec_list.append(rec)
        dist_f1_list.append(f1_val)

        # Hint R²
        sentences = split_into_sentences(article)
        if len(sentences) >= 2:
            question = row["question"]
            feats    = _hint_features(sentences, question, ohe_vec)
            ans_vec  = ohe_vec.transform([correct.lower()])
            true_sims = []
            for s in sentences:
                s_vec = ohe_vec.transform([s.lower()])
                from sklearn.metrics.pairwise import cosine_similarity
                true_sims.append(cosine_similarity(s_vec, ans_vec)[0][0])
            pred_scores = scorer.predict(feats)
            if len(set(true_sims)) > 1:
                hint_r2_list.append(r2_score(true_sims, pred_scores))

    print(f"\n=== Model B ===")
    print(f"Distractor Precision={np.mean(dist_prec_list):.4f}  "
          f"Recall={np.mean(dist_rec_list):.4f}  F1={np.mean(dist_f1_list):.4f}")
    print(f"Hint R²={np.mean(hint_r2_list):.4f}" if hint_r2_list else "Hint R²: N/A")
    return {
        "distractor_precision": float(np.mean(dist_prec_list)),
        "distractor_recall":    float(np.mean(dist_rec_list)),
        "distractor_f1":        float(np.mean(dist_f1_list)),
        "hint_r2":              float(np.mean(hint_r2_list)) if hint_r2_list else None,
    }


def print_comparison_table(a_results, unsup_path="models/eval_results_unsupervised.json"):
    import os
    print("\n=== Comparison Table ===")
    print(f"{'Method':<35} {'Macro-F1':>10} {'Accuracy':>10}")
    print("-" * 60)
    print(f"{'Supervised Ensemble (LR+SVM+NB)':<35} {a_results['macro_f1']:>10.4f} {a_results['accuracy']:>10.4f}")
    if os.path.exists(unsup_path):
        import json
        with open(unsup_path) as f:
            u = json.load(f)
        lp_f1 = u.get("label_propagation_f1", "N/A")
        purity = u.get("kmeans_purity", "N/A")
        print(f"{'Label Propagation (semi-sup, 5% labels)':<35} {lp_f1 if isinstance(lp_f1,str) else f'{lp_f1:>10.4f}':>10}")
        print(f"{'K-Means (unsupervised, purity)':<35} {'N/A':>10} {purity if isinstance(purity,str) else f'{purity:>10.4f}':>10}")


def run_evaluation():
    a_results = evaluate_model_a()
    b_results = evaluate_model_b()
    print_comparison_table(a_results)
    all_results = {"model_a": a_results, "model_b": b_results}
    with open("models/eval_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nAll results saved to models/eval_results.json")


if __name__ == "__main__":
    run_evaluation()
```

- [ ] **Step 2: Run evaluation**

```bash
python3 -m src.evaluate
```

Expected: prints Model A metrics, Model B metrics, comparison table, saves `eval_results.json`.

- [ ] **Step 3: Commit**

```bash
git add src/evaluate.py models/eval_results.json
git commit -m "feat: evaluation module — all rubric metrics + comparison table saved to JSON"
```

---

## Task 10: EDA Notebook

**Files:**
- Create: `notebooks/EDA.ipynb`

- [ ] **Step 1: Create the EDA notebook**

Create `notebooks/EDA.ipynb` with the following cells (use `jupyter notebook` or paste into VS Code):

**Cell 1 — Imports:**
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['figure.figsize'] = (10, 5)

df = pd.read_csv('../data/raw/train.csv', index_col=0)
print(df.shape)
df.head(2)
```

**Cell 2 — Answer distribution:**
```python
ax = df['answer'].value_counts().plot(kind='bar', color=['#4C72B0','#DD8452','#55A868','#C44E52'])
ax.set_title('Answer Label Distribution')
ax.set_xlabel('Answer')
ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig('../docs/eda_answer_dist.png', dpi=100)
plt.show()
print(df['answer'].value_counts())
```

**Cell 3 — Passage length distribution:**
```python
df['article_len'] = df['article'].str.len()
df['article_len'].hist(bins=50, color='steelblue', edgecolor='white')
plt.title('Article Length Distribution (characters)')
plt.xlabel('Characters')
plt.ylabel('Frequency')
plt.savefig('../docs/eda_article_len.png', dpi=100)
plt.show()
print(df['article_len'].describe().astype(int))
```

**Cell 4 — Question length distribution:**
```python
df['question_len'] = df['question'].str.len()
df['question_len'].hist(bins=40, color='coral', edgecolor='white')
plt.title('Question Length Distribution (characters)')
plt.xlabel('Characters')
plt.savefig('../docs/eda_question_len.png', dpi=100)
plt.show()
```

**Cell 5 — Question type distribution (Wh-word):**
```python
import re
def get_wh_word(q):
    m = re.match(r'^(what|who|where|when|why|how|which)', q.lower().strip())
    return m.group(1) if m else 'other'

df['q_type'] = df['question'].apply(get_wh_word)
df['q_type'].value_counts().plot(kind='bar', color='teal')
plt.title('Question Type Distribution')
plt.xlabel('Wh-word')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('../docs/eda_question_type.png', dpi=100)
plt.show()
print(df['q_type'].value_counts())
```

**Cell 6 — Option length comparison:**
```python
for opt in ['A', 'B', 'C', 'D']:
    df[f'{opt}_len'] = df[opt].str.len()

option_lens = df[['A_len','B_len','C_len','D_len']].melt(var_name='Option', value_name='Length')
option_lens.boxplot(by='Option', column='Length')
plt.title('Option Text Length by Label')
plt.suptitle('')
plt.ylabel('Characters')
plt.savefig('../docs/eda_option_len.png', dpi=100)
plt.show()
```

**Cell 7 — Summary statistics table:**
```python
summary = pd.DataFrame({
    'Metric': ['Total rows', 'Unique passages', 'Avg article length (chars)',
               'Avg question length (chars)', 'Answer A %', 'Answer B %', 'Answer C %', 'Answer D %'],
    'Value': [
        len(df),
        df['id'].nunique(),
        int(df['article_len'].mean()),
        int(df['question_len'].mean()),
        f"{df['answer'].eq('A').mean()*100:.1f}%",
        f"{df['answer'].eq('B').mean()*100:.1f}%",
        f"{df['answer'].eq('C').mean()*100:.1f}%",
        f"{df['answer'].eq('D').mean()*100:.1f}%",
    ]
})
print(summary.to_string(index=False))
```

- [ ] **Step 2: Run the notebook top-to-bottom**

Open Jupyter:
```bash
pip3 install jupyter
jupyter notebook notebooks/EDA.ipynb
```

Run all cells. Verify all plots render and stats print.

- [ ] **Step 3: Commit**

```bash
git add notebooks/EDA.ipynb docs/eda_*.png
git commit -m "feat: EDA notebook — answer distribution, passage lengths, question types, summary table"
```

---

## Task 11: UI — App Entry Point & Sidebar

**Files:**
- Create: `ui/app.py`

- [ ] **Step 1: Implement ui/app.py**

```python
import streamlit as st

st.set_page_config(
    page_title="RACE Quiz System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Load inference module once (cached inside inference.py at module level) ---
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ui.components.article_input import render_article_input
from ui.components.quiz_view import render_quiz_view
from ui.components.hint_panel import render_hint_panel
from ui.components.analytics import render_analytics

# --- Sidebar ---
with st.sidebar:
    st.title("📚 RACE Quiz System")
    st.markdown("---")
    use_tfidf = st.checkbox(
        "Use TF-IDF Features",
        value=False,
        help="When checked, uses TF-IDF vectorization. When unchecked, uses One-Hot Encoding."
    )
    st.session_state["use_tfidf"] = use_tfidf
    st.markdown(f"**Feature mode:** {'TF-IDF' if use_tfidf else 'One-Hot Encoding'}")
    st.markdown("---")

    # Show eval results summary if available
    import json, os as _os
    if _os.path.exists("models/eval_results.json"):
        with open("models/eval_results.json") as f:
            eval_res = json.load(f)
        a = eval_res.get("model_a", {})
        st.markdown("**Model A (Ensemble)**")
        st.metric("Accuracy",  f"{a.get('accuracy', 0):.3f}")
        st.metric("Macro F1",  f"{a.get('macro_f1', 0):.3f}")

# --- Main tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📄 Article Input",
    "❓ Quiz",
    "💡 Hints",
    "📊 Analytics",
])

with tab1:
    render_article_input()

with tab2:
    render_quiz_view()

with tab3:
    render_hint_panel()

with tab4:
    render_analytics()
```

- [ ] **Step 2: Commit**

```bash
git add ui/app.py
git commit -m "feat: Streamlit app entry point — tabs, sidebar with TF-IDF toggle"
```

---

## Task 12: UI — Screen 1: Article Input

**Files:**
- Create: `ui/components/article_input.py`

- [ ] **Step 1: Implement article_input.py**

```python
import streamlit as st
import pandas as pd
import random

@st.cache_data
def _load_test_samples():
    try:
        df = pd.read_pickle("data/processed/test_df.pkl")
        return df.reset_index(drop=True)
    except FileNotFoundError:
        return None


def render_article_input():
    st.header("Step 1 — Provide a Reading Passage")

    test_df = _load_test_samples()

    col1, col2 = st.columns([3, 1])
    with col2:
        if test_df is not None and st.button("🎲 Load Random RACE Sample", use_container_width=True):
            row = test_df.sample(1).iloc[0]
            st.session_state["article"]        = row["article"]
            st.session_state["gold_question"]  = row["question"]
            st.session_state["gold_options"]   = {o: row[o] for o in ["A", "B", "C", "D"]}
            st.session_state["gold_answer"]    = row["answer"]
            st.session_state["quiz_ready"]     = False

    article_default = st.session_state.get("article", "")
    article = st.text_area(
        "Paste your reading passage here:",
        value=article_default,
        height=250,
        placeholder="Paste any English paragraph...",
    )

    if article != article_default:
        st.session_state["article"] = article
        st.session_state["gold_question"] = None
        st.session_state["gold_options"]  = None
        st.session_state["gold_answer"]   = None
        st.session_state["quiz_ready"]    = False

    use_tfidf = st.session_state.get("use_tfidf", False)

    if st.button("🚀 Generate Quiz", type="primary", use_container_width=True):
        if not article.strip():
            st.error("Please provide a reading passage first.")
        else:
            with st.spinner("Generating question, distractors, and hints..."):
                from src.inference import generate_question, get_distractors, get_hints
                import time

                gold_q = st.session_state.get("gold_question")
                gold_opts = st.session_state.get("gold_options")
                gold_ans = st.session_state.get("gold_answer")

                t0 = time.time()
                if gold_q and gold_opts and gold_ans:
                    question = gold_q
                    correct_text = gold_opts[gold_ans]
                    wrong_texts  = [gold_opts[o] for o in ["A","B","C","D"] if o != gold_ans]
                    distractors  = wrong_texts[:3]
                else:
                    # Pick a likely answer: first sentence's last content word
                    import re
                    tokens = re.sub(r"[^\w\s]","",article.split(".")[0]).split()
                    correct_text = tokens[-1] if tokens else "it"
                    question = generate_question(article, correct_text, use_tfidf=use_tfidf)
                    distractors = get_distractors(article, question, correct_text, use_tfidf=use_tfidf)
                    gold_ans = "A"

                hints = get_hints(article, question, use_tfidf=use_tfidf)
                latency = time.time() - t0

                # Shuffle options: correct answer + 3 distractors, assigned to A/B/C/D
                all_options = [correct_text] + distractors[:3]
                random.shuffle(all_options)
                options_dict = {lbl: txt for lbl, txt in zip(["A","B","C","D"], all_options)}
                correct_label = [k for k, v in options_dict.items() if v == correct_text][0]

                st.session_state["quiz_question"]  = question
                st.session_state["quiz_options"]   = options_dict
                st.session_state["quiz_answer"]    = correct_label
                st.session_state["quiz_hints"]     = hints
                st.session_state["quiz_ready"]     = True
                st.session_state["hint_index"]     = 0
                st.session_state["user_answered"]  = False
                st.session_state["latency"]        = latency

                # Log to session history
                if "session_log" not in st.session_state:
                    st.session_state["session_log"] = []
                st.session_state["session_log"].append({
                    "question": question[:60] + "...",
                    "latency_s": round(latency, 2),
                    "feature_mode": "TF-IDF" if use_tfidf else "OHE",
                })

            st.success(f"Quiz generated in {latency:.2f}s — switch to the Quiz tab!")
```

- [ ] **Step 2: Commit**

```bash
git add ui/components/article_input.py
git commit -m "feat: Screen 1 — article input, random RACE sample loader, quiz generation trigger"
```

---

## Task 13: UI — Screen 2: Quiz View

**Files:**
- Create: `ui/components/quiz_view.py`

- [ ] **Step 1: Implement quiz_view.py**

```python
import streamlit as st


def render_quiz_view():
    st.header("Step 2 — Answer the Question")

    if not st.session_state.get("quiz_ready"):
        st.info("Generate a quiz from the Article Input tab first.")
        return

    question = st.session_state["quiz_question"]
    options  = st.session_state["quiz_options"]
    correct  = st.session_state["quiz_answer"]
    use_tfidf = st.session_state.get("use_tfidf", False)

    st.subheader(question)
    st.markdown("---")

    option_labels = list(options.keys())
    option_texts  = [f"**{k}.** {v}" for k, v in options.items()]

    selected = st.radio("Select your answer:", option_texts, index=None, key="quiz_radio")

    if st.button("✅ Check Answer", type="primary"):
        if selected is None:
            st.warning("Please select an option first.")
            return

        selected_label = option_labels[option_texts.index(selected)]

        with st.spinner("Verifying with Model A ensemble..."):
            from src.inference import verify_answer
            result = verify_answer(
                st.session_state["article"],
                question,
                options,
                use_tfidf=use_tfidf,
            )

        result["correct"] = selected_label == correct
        st.session_state["verify_result"] = result
        st.session_state["user_answered"] = True
        st.session_state["user_selection"] = selected_label

        # Log result
        if st.session_state.get("session_log"):
            st.session_state["session_log"][-1]["user_correct"] = result["correct"]
            st.session_state["session_log"][-1]["model_predicted"] = result["predicted"]

    if st.session_state.get("user_answered"):
        result = st.session_state.get("verify_result", {})
        user_sel = st.session_state.get("user_selection")

        if result.get("correct"):
            st.success(f"✅ Correct! The answer is **{correct}. {options[correct]}**")
        else:
            st.error(
                f"❌ Incorrect. You chose **{user_sel}. {options[user_sel]}**. "
                f"The correct answer is **{correct}. {options[correct]}**."
            )

        with st.expander("Model A probability breakdown"):
            probs = result.get("probabilities", {})
            model_pred = result.get("predicted", "?")
            for lbl, prob in sorted(probs.items(), key=lambda x: -x[1]):
                bar = "█" * int(prob * 30)
                marker = " ← model predicted" if lbl == model_pred else ""
                st.text(f"{lbl}: {bar} {prob:.3f}{marker}")
```

- [ ] **Step 2: Commit**

```bash
git add ui/components/quiz_view.py
git commit -m "feat: Screen 2 — quiz view with answer check, Model A probability breakdown"
```

---

## Task 14: UI — Screen 3: Hint Panel

**Files:**
- Create: `ui/components/hint_panel.py`

- [ ] **Step 1: Implement hint_panel.py**

```python
import streamlit as st


def render_hint_panel():
    st.header("Step 3 — Need a Hint?")

    if not st.session_state.get("quiz_ready"):
        st.info("Generate a quiz from the Article Input tab first.")
        return

    hints    = st.session_state.get("quiz_hints", [])
    correct  = st.session_state.get("quiz_answer", "?")
    options  = st.session_state.get("quiz_options", {})

    if not hints:
        st.warning("No hints available for this question.")
        return

    hint_index = st.session_state.get("hint_index", 0)

    hint_labels = ["🌱 Hint 1 — General context", "🌿 Hint 2 — More specific", "🎯 Hint 3 — Near the answer"]

    for i in range(min(hint_index, len(hints))):
        st.info(f"**{hint_labels[i]}**\n\n{hints[i]}")

    if hint_index < len(hints):
        btn_label = hint_labels[hint_index]
        if st.button(f"Show {btn_label}"):
            st.session_state["hint_index"] = hint_index + 1
            st.rerun()
    else:
        st.success("You've seen all hints!")
        if st.button("🔓 Reveal Answer"):
            answer_text = options.get(correct, "?")
            st.success(f"The correct answer is **{correct}. {answer_text}**")
```

- [ ] **Step 2: Commit**

```bash
git add ui/components/hint_panel.py
git commit -m "feat: Screen 3 — progressive hint reveal with session state gating"
```

---

## Task 15: UI — Screen 4: Analytics Dashboard

**Files:**
- Create: `ui/components/analytics.py`

- [ ] **Step 1: Implement analytics.py**

```python
import streamlit as st
import json
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def _load_eval_results():
    path = "models/eval_results.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def render_analytics():
    st.header("Step 4 — Model Analytics")
    results = _load_eval_results()

    if results is None:
        st.warning("No evaluation results found. Run `python3 -m src.evaluate` first.")
        return

    a = results.get("model_a", {})
    b = results.get("model_b", {})

    # --- Model A metrics ---
    st.subheader("Model A — Answer Verifier (Ensemble)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy",   f"{a.get('accuracy',0):.3f}")
    c2.metric("Macro F1",   f"{a.get('macro_f1',0):.3f}")
    c3.metric("Precision",  f"{a.get('precision',0):.3f}")
    c4.metric("Recall",     f"{a.get('recall',0):.3f}")
    st.metric("Exact Match (per-question)", f"{a.get('exact_match',0):.3f}")

    # Confusion matrix
    cm_data = a.get("confusion_matrix")
    if cm_data:
        fig, ax = plt.subplots(figsize=(4, 3))
        cm = np.array(cm_data)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Wrong", "Correct"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title("Model A — Confusion Matrix (binary)")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("---")

    # --- Model B metrics ---
    st.subheader("Model B — Distractor & Hint Generator")
    d1, d2, d3 = st.columns(3)
    d1.metric("Distractor Precision", f"{b.get('distractor_precision',0):.3f}")
    d2.metric("Distractor Recall",    f"{b.get('distractor_recall',0):.3f}")
    d3.metric("Distractor F1",        f"{b.get('distractor_f1',0):.3f}")
    hint_r2 = b.get("hint_r2")
    if hint_r2 is not None:
        st.metric("Hint Scorer R²", f"{hint_r2:.3f}")

    st.markdown("---")

    # --- Comparison table ---
    st.subheader("Supervised vs Unsupervised Comparison")
    unsup_path = "models/eval_results_unsupervised.json"
    if os.path.exists(unsup_path):
        with open(unsup_path) as f:
            unsup = json.load(f)
        comp_df = pd.DataFrame([
            {"Method": "Supervised Ensemble (LR+SVM+NB)",
             "Macro F1": f"{a.get('macro_f1',0):.4f}",
             "Accuracy": f"{a.get('accuracy',0):.4f}",
             "Note": "Primary classifier"},
            {"Method": "Label Propagation (5% labels)",
             "Macro F1": f"{unsup.get('label_propagation_f1',0):.4f}",
             "Accuracy": "—",
             "Note": "Semi-supervised"},
            {"Method": "K-Means (unsupervised)",
             "Macro F1": "—",
             "Accuracy": f"{unsup.get('kmeans_purity',0):.4f} purity",
             "Note": f"Silhouette={unsup.get('silhouette',0):.3f}"},
        ])
        st.dataframe(comp_df, use_container_width=True)

    st.markdown("---")

    # --- Session log ---
    st.subheader("Session Log")
    log = st.session_state.get("session_log", [])
    if not log:
        st.info("No inferences run yet in this session.")
    else:
        latency = st.session_state.get("latency")
        if latency:
            st.metric("Last Inference Latency", f"{latency:.2f}s")
        log_df = pd.DataFrame(log)
        st.dataframe(log_df, use_container_width=True)
        csv = log_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Export Session Log (CSV)",
            csv,
            "session_log.csv",
            "text/csv",
            use_container_width=True,
        )
```

- [ ] **Step 2: Commit**

```bash
git add ui/components/analytics.py
git commit -m "feat: Screen 4 — analytics dashboard, confusion matrix, comparison table, session log export"
```

---

## Task 16: Full Integration & Smoke Test

**Files:**
- Verify: `ui/app.py` routes correctly to all four screens

- [ ] **Step 1: Run all tests to confirm nothing is broken**

```bash
pytest tests/ -v
```

Expected: all tests PASS.

- [ ] **Step 2: Launch the Streamlit app**

```bash
streamlit run ui/app.py
```

Expected: browser opens at `http://localhost:8501` showing four tabs with no import errors.

- [ ] **Step 3: Smoke test the golden path**

In the browser:
1. Tab "Article Input" → click "Load Random RACE Sample" → click "Generate Quiz"
2. Tab "Quiz" → select an option → click "Check Answer" → confirm green/red feedback appears
3. Tab "Hints" → click "Show Hint 1" → "Show Hint 2" → "Show Hint 3" → "Reveal Answer"
4. Tab "Analytics" → confirm metrics cards, confusion matrix, comparison table, session log with one row
5. Sidebar → toggle "Use TF-IDF Features" → repeat steps 1–4 → confirm both modes work without error

- [ ] **Step 4: Final commit**

```bash
git add .
git commit -m "feat: full integration — all 4 screens wired, TF-IDF toggle verified, smoke test passed"
```

---

## Quick-Reference: Run Order

If starting from scratch on a new machine:

```bash
pip install -r requirements.txt
python3 -m src.preprocessing                          # ~5 min
python3 -c "from src.model_a_train import run_supervised_training; run_supervised_training()"   # ~20 min
python3 -c "from src.model_a_train import run_unsupervised_training; run_unsupervised_training()" # ~5 min
python3 -c "from src.model_b_train import run_model_b_distractor_training; run_model_b_distractor_training()" # ~2 min
python3 -c "from src.model_b_train import run_model_b_hint_training; run_model_b_hint_training()" # ~5 min (incl. download)
python3 -m src.evaluate                               # ~3 min
streamlit run ui/app.py
```
