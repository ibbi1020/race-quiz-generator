import os
import json
import re as _re
import numpy as np
import scipy.sparse as sp
import joblib
import pathlib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.cluster import MiniBatchKMeans
from sklearn.semi_supervised import LabelPropagation
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity as _cos_sim

_PROJECT_ROOT = pathlib.Path(__file__).parent.parent
MODEL_A_DIR   = str(_PROJECT_ROOT / "models" / "model_a" / "traditional")
PROCESSED_DIR = str(_PROJECT_ROOT / "data" / "processed")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_processed_data(split="train", feature="ohe"):
    X = sp.load_npz(f"{PROCESSED_DIR}/X_{split}_{feature}.npz")
    y = np.load(f"{PROCESSED_DIR}/y_{split}.npy")
    return X, y


# ---------------------------------------------------------------------------
# Supervised classifiers
# ---------------------------------------------------------------------------

def train_logistic_regression(X_train, y_train):
    lr = LogisticRegression(
        C=1.0, max_iter=1000, class_weight="balanced",
        random_state=42, solver="saga", n_jobs=-1,
    )
    lr.fit(X_train, y_train)
    return lr


def train_svm(X_train, y_train):
    base = LinearSVC(C=1.0, class_weight="balanced", random_state=42, max_iter=2000)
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


# ---------------------------------------------------------------------------
# Unsupervised: K-Means
# ---------------------------------------------------------------------------

def compute_purity(labels, y_true):
    total = 0
    for cluster_id in np.unique(labels):
        mask = labels == cluster_id
        if mask.sum() == 0:
            continue
        total += np.bincount(y_true[mask]).max()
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


# ---------------------------------------------------------------------------
# Semi-supervised: Label Propagation
# ---------------------------------------------------------------------------

def train_label_propagation(X_ohe, y, n_labeled=250, n_total=5000, random_state=42):
    rng = np.random.default_rng(random_state)
    idx = rng.choice(X_ohe.shape[0], size=n_total, replace=False)
    X_sub = X_ohe[idx].toarray()
    y_sub = y[idx].copy()
    y_masked = np.full(n_total, -1, dtype=int)
    y_masked[:n_labeled] = y_sub[:n_labeled]
    lp = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=1000)
    lp.fit(X_sub, y_masked)
    # Wrap in KNN so we can predict on held-out test data
    knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=-1)
    knn.fit(X_sub, lp.transduction_)
    return lp, knn


def run_label_propagation_evaluation(knn, X_test_ohe, y_test, subsample=5000, random_state=42):
    rng = np.random.default_rng(random_state)
    idx = rng.choice(X_test_ohe.shape[0], size=min(subsample, X_test_ohe.shape[0]), replace=False)
    X_sub = X_test_ohe[idx].toarray()
    y_sub = y_test[idx]
    preds = knn.predict(X_sub)
    f1 = f1_score(y_sub, preds, average="macro")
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
    out_path = str(_PROJECT_ROOT / "models" / "eval_results_unsupervised.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Unsupervised results saved to {out_path}")


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------

def soft_vote_ensemble(models, X):
    lr_p, svm_p, nb_p = [m.predict_proba(X) for m in models]
    return (2 * lr_p + 1 * svm_p + 2 * nb_p) / 5.0


def run_ensemble_evaluation():
    import pandas as pd

    X_test, y_test = load_processed_data("test", "ohe")
    test_exp = pd.read_pickle(f"{PROCESSED_DIR}/test_exp.pkl")

    lr  = joblib.load(f"{MODEL_A_DIR}/lr.pkl")
    svm = joblib.load(f"{MODEL_A_DIR}/svm.pkl")
    nb  = joblib.load(f"{MODEL_A_DIR}/nb.pkl")

    print("Running soft-vote ensemble on test set...")
    avg_proba = soft_vote_ensemble([lr, svm, nb], X_test)
    preds = (avg_proba[:, 1] >= 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, average="macro")
    print(f"Ensemble  Accuracy={acc:.4f}  Macro-F1={f1:.4f}")

    # Per-question exact match
    test_exp = test_exp.copy()
    test_exp["ensemble_prob"] = avg_proba[:, 1]
    correct = total = 0
    for _, grp in test_exp.groupby(["id", "question"]):
        pred_label = grp.loc[grp["ensemble_prob"].idxmax(), "option_label"]
        true_label = grp["answer"].iloc[0]
        correct += int(pred_label == true_label)
        total += 1
    em = correct / total
    print(f"Ensemble  Exact Match (per-question)={em:.4f}")
    return {"ensemble_accuracy": acc, "ensemble_macro_f1": f1, "ensemble_exact_match": em}


# ---------------------------------------------------------------------------
# Question generation
# ---------------------------------------------------------------------------

def split_into_sentences(text):
    parts = _re.split(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])|\n+", text)
    return [s.strip() for s in parts if len(s.strip()) > 10]


_WH_GENERIC = {
    "What":  "What does the passage say about '{}'?",
    "Who":   "Who is '{}' according to the passage?",
    "Where": "Where is '{}' located according to the passage?",
    "When":  "When is '{}' relevant according to the passage?",
    "Why":   "Why is '{}' important according to the passage?",
}


_CAUSAL = ["because", "since", "therefore", "in order to", "so that", "due to", "as a result"]
_TEMPORAL_WORDS = {"year", "years", "month", "months", "day", "days",
                   "week", "weeks", "ago", "century", "era", "period", "decade"}
_ARTICLE_START = _re.compile(r'^(The|A|An|It|This|That|To|Be|Get|Make|Have)\b')


def _detect_wh_word(sentence, answer):
    s = sentence.lower()
    a = answer.lower()
    a_words = set(a.split())

    # Why: causal keywords in the ANSWER first, then fall back to sentence
    if any(w in a for w in _CAUSAL) or any(w in s for w in _CAUSAL[:5]):
        return "Why"

    # When: year pattern OR temporal word must appear in the ANSWER
    if (_re.search(r'\b(19|20)\d{2}\b', a) or a_words & _TEMPORAL_WORDS):
        return "When"

    # Where: location preposition in the ANSWER + proper noun in answer
    # Exclude answers that start with an article/abstract word (not a place name)
    if (not _ARTICLE_START.match(answer)
            and _re.search(r'\b(in|at|near|from|between)\b', a)
            and _re.search(r'[A-Z][a-z]', answer)):
        return "Where"

    # Who: short proper-noun answer + person signal in sentence
    # Exclude article-started answers ("The water...", "The company...")
    first_word = a_words and a.split()[0] or ""
    if (not _ARTICLE_START.match(answer)
            and _re.search(r'^[A-Z][a-z]', answer)
            and len(answer.split()) <= 6
            and any(w in s for w in ["he", "she", "they", "his", "her", "person",
                                     "people", "student", "teacher", "author",
                                     "man", "woman", "who"])):
        return "Who"

    return "What"


def generate_question(article, answer, ohe_vec):
    from src.preprocessing import clean_text
    sentences = split_into_sentences(article)
    if not sentences:
        return _WH_GENERIC["What"].format(answer)
    answer_vec = ohe_vec.transform([clean_text(answer)])
    scores = [
        _cos_sim(ohe_vec.transform([clean_text(s)]), answer_vec)[0][0]
        for s in sentences
    ]
    best = sentences[int(np.argmax(scores))]
    wh = _detect_wh_word(best, answer)
    ans_lower = answer.lower()
    if ans_lower in best.lower():
        blanked = _re.sub(_re.escape(ans_lower), "______", best,
                          flags=_re.IGNORECASE, count=1)
        return f"{wh}: '{blanked.rstrip('.!?,;')}?'"
    return _WH_GENERIC[wh].format(answer)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "supervised"
    if mode == "supervised":
        run_supervised_training()
    elif mode == "unsupervised":
        run_unsupervised_training()
    elif mode == "ensemble":
        run_ensemble_evaluation()
    else:
        print(f"Unknown mode '{mode}'. Use: supervised | unsupervised | ensemble")
