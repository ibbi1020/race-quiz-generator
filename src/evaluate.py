"""
Evaluation script — computes all rubric metrics and saves to models/eval_results.json.

Run: python3 -m src.evaluate
"""
import json
import numpy as np
import scipy.sparse as sp
import joblib
import pathlib
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, r2_score,
)

_PROJECT_ROOT  = pathlib.Path(__file__).parent.parent
MODEL_A_DIR    = str(_PROJECT_ROOT / "models" / "model_a" / "traditional")
MODEL_B_DIR    = str(_PROJECT_ROOT / "models" / "model_b" / "traditional")
PROCESSED_DIR  = str(_PROJECT_ROOT / "data" / "processed")
VECTORIZER_DIR = str(_PROJECT_ROOT / "vectorizers")
RESULTS_PATH   = str(_PROJECT_ROOT / "models" / "eval_results.json")


# ---------------------------------------------------------------------------
# Model A — supervised evaluation
# ---------------------------------------------------------------------------

def evaluate_model_a():
    X_test = sp.load_npz(f"{PROCESSED_DIR}/X_test_ohe.npz")
    y_test = np.load(f"{PROCESSED_DIR}/y_test.npy")
    test_exp = pd.read_pickle(f"{PROCESSED_DIR}/test_exp.pkl")

    lr  = joblib.load(f"{MODEL_A_DIR}/lr.pkl")
    svm = joblib.load(f"{MODEL_A_DIR}/svm.pkl")
    nb  = joblib.load(f"{MODEL_A_DIR}/nb.pkl")

    results = {}
    for name, model in [("lr", lr), ("svm", svm), ("nb", nb)]:
        preds = model.predict(X_test)
        results[name] = {
            "accuracy":  float(accuracy_score(y_test, preds)),
            "macro_f1":  float(f1_score(y_test, preds, average="macro")),
            "precision": float(precision_score(y_test, preds, average="macro")),
            "recall":    float(recall_score(y_test, preds, average="macro")),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        }
        print(f"{name.upper()}  acc={results[name]['accuracy']:.4f}  "
              f"macro-F1={results[name]['macro_f1']:.4f}")

    # Weighted ensemble: LR and NB given 2x weight, SVM 1x.
    # SVM's CalibratedLinearSVC probabilities are compressed (never reach 0.5
    # due to 75/25 training imbalance), so equal weighting would let SVM
    # dominate toward all-zero predictions. LR and NB each get double weight.
    lr_p  = lr.predict_proba(X_test)
    svm_p = svm.predict_proba(X_test)
    nb_p  = nb.predict_proba(X_test)
    probas = (2 * lr_p + 1 * svm_p + 2 * nb_p) / 5.0
    ens_preds = (probas[:, 1] >= 0.5).astype(int)
    results["ensemble"] = {
        "accuracy":  float(accuracy_score(y_test, ens_preds)),
        "macro_f1":  float(f1_score(y_test, ens_preds, average="macro")),
        "precision": float(precision_score(y_test, ens_preds, average="macro")),
        "recall":    float(recall_score(y_test, ens_preds, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, ens_preds).tolist(),
    }
    print(f"ENSEMBLE  acc={results['ensemble']['accuracy']:.4f}  "
          f"macro-F1={results['ensemble']['macro_f1']:.4f}")

    # Per-question exact match
    test_exp = test_exp.copy()
    test_exp["ens_prob"] = probas[:, 1]
    correct = total = 0
    for _, grp in test_exp.groupby(["id", "question"]):
        pred_lbl  = grp.loc[grp["ens_prob"].idxmax(), "option_label"]
        true_lbl  = grp["answer"].iloc[0]
        correct  += int(pred_lbl == true_lbl)
        total    += 1
    em = correct / total if total else 0.0
    results["ensemble"]["exact_match"] = float(em)
    print(f"ENSEMBLE  exact-match={em:.4f}  (over {total} questions)")

    return results


# ---------------------------------------------------------------------------
# Model A — unsupervised / semi-supervised
# ---------------------------------------------------------------------------

def evaluate_model_a_unsupervised():
    unsup_path = str(_PROJECT_ROOT / "models" / "eval_results_unsupervised.json")
    try:
        with open(unsup_path) as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"  {unsup_path} not found — run model_a_train.py unsupervised first.")
        return {}


# ---------------------------------------------------------------------------
# Model B — distractor evaluation
# ---------------------------------------------------------------------------

def _token_set(text):
    """Lowercase unigram token set, stripping punctuation."""
    import re
    _STOP = frozenset(["a","an","the","is","are","was","were","be","been",
                       "to","of","in","and","or","for","with","it","its"])
    tokens = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
    return {t for t in tokens if t not in _STOP and len(t) > 1}


def evaluate_model_b_distractors(max_rows=500):
    """
    Token-level Precision/Recall/F1: compare tokens in top-3 generated
    distractor candidates against tokens in RACE wrong-option strings.
    RACE distractors are full sentences; our candidates are short phrases,
    so token overlap is the appropriate metric (not exact string match).
    Distractor Accuracy: fraction where none of top-3 tokens overlap > 50%
    with the correct answer (i.e., we don't accidentally surface the answer).
    """
    from src.model_b_train import _extract_candidates, build_candidate_features

    ohe_vec     = joblib.load(f"{VECTORIZER_DIR}/ohe_vectorizer.pkl")
    dist_ranker = joblib.load(f"{MODEL_B_DIR}/distractor_ranker.pkl")
    test_df     = pd.read_pickle(f"{PROCESSED_DIR}/test_df.pkl")

    sample = test_df.sample(min(max_rows, len(test_df)), random_state=42)

    precision_list, recall_list, f1_list, safe_list = [], [], [], []
    for _, row in sample.iterrows():
        article    = str(row["article"])
        answer_col = row["answer"]
        correct    = str(row[answer_col])
        gold_tokens = set()
        for c in ["A", "B", "C", "D"]:
            if c != answer_col:
                gold_tokens |= _token_set(str(row[c]))

        candidates = _extract_candidates(article)
        candidates = [c for c in candidates if c.lower() != correct.lower()]
        if not candidates:
            continue

        feats = build_candidate_features(candidates, correct, article, ohe_vec,
                                          question=str(row["question"]), wv=None)
        scores = dist_ranker.predict_proba(feats)[:, 1]
        top3_idx = np.argsort(scores)[-3:]
        pred_tokens = set()
        for i in top3_idx:
            pred_tokens |= _token_set(candidates[i])

        tp = len(pred_tokens & gold_tokens)
        p  = tp / max(len(pred_tokens), 1)
        r  = tp / max(len(gold_tokens),  1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        precision_list.append(p)
        recall_list.append(r)
        f1_list.append(f1)

        # Safe = top candidate tokens don't overly overlap with correct answer
        ans_toks = _token_set(correct)
        max_overlap = max(
            (len(_token_set(candidates[i]) & ans_toks) / max(len(_token_set(candidates[i])), 1))
            for i in top3_idx
        )
        safe_list.append(int(max_overlap < 0.5))

    return {
        "distractor_precision": float(np.mean(precision_list)),
        "distractor_recall":    float(np.mean(recall_list)),
        "distractor_f1":        float(np.mean(f1_list)),
        "distractor_accuracy":  float(np.mean(safe_list)),
    }


# ---------------------------------------------------------------------------
# Model B — hint scorer R²
# ---------------------------------------------------------------------------

def evaluate_model_b_hints(max_rows=500):
    from src.preprocessing import clean_text
    from src.model_b_train import _split_sentences, build_sentence_features

    ohe_vec     = joblib.load(f"{VECTORIZER_DIR}/ohe_vectorizer.pkl")
    hint_scorer = joblib.load(f"{MODEL_B_DIR}/hint_scorer.pkl")
    test_df     = pd.read_pickle(f"{PROCESSED_DIR}/test_df.pkl")

    sample = test_df.sample(min(max_rows, len(test_df)), random_state=42)
    y_true_all, y_pred_all = [], []

    for _, row in sample.iterrows():
        article    = str(row["article"])
        question   = str(row["question"])
        answer_col = row["answer"]
        correct    = str(row[answer_col])
        sentences  = _split_sentences(article)
        if len(sentences) < 2:
            continue

        feats  = build_sentence_features(sentences, question, ohe_vec)
        preds  = hint_scorer.predict(feats)
        ans_vec = ohe_vec.transform([clean_text(correct)])
        labels  = np.array([
            float(_cos_sim_scalar(ohe_vec.transform([clean_text(s)]), ans_vec))
            for s in sentences
        ])
        y_true_all.extend(labels.tolist())
        y_pred_all.extend(preds.tolist())

    r2 = float(r2_score(y_true_all, y_pred_all)) if y_true_all else 0.0
    return {"hint_r2": r2}


def _cos_sim_scalar(a, b):
    from sklearn.metrics.pairwise import cosine_similarity
    return float(cosine_similarity(a, b)[0, 0])


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def print_comparison_table(results):
    unsup = results.get("unsupervised", {})
    sup   = results.get("supervised", {})
    print("\n" + "=" * 60)
    print(f"{'Method':<35}{'Metric':<20}{'Score':>8}")
    print("-" * 60)
    print(f"{'K-Means (k=4)':<35}{'Purity':<20}{unsup.get('kmeans_purity', 'N/A'):>8}")
    print(f"{'K-Means (k=4)':<35}{'Silhouette':<20}{unsup.get('silhouette', 'N/A'):>8}")
    print(f"{'Label Propagation (5% labels)':<35}{'Macro-F1':<20}{unsup.get('label_propagation_f1', 'N/A'):>8}")
    print(f"{'Logistic Regression (supervised)':<35}{'Macro-F1':<20}{sup.get('lr', {}).get('macro_f1', 'N/A'):>8}")
    print(f"{'SVM (supervised)':<35}{'Macro-F1':<20}{sup.get('svm', {}).get('macro_f1', 'N/A'):>8}")
    print(f"{'Ensemble LR+SVM+NB':<35}{'Exact Match':<20}{sup.get('ensemble', {}).get('exact_match', 'N/A'):>8}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_evaluation():
    print("=" * 50)
    print("Evaluating Model A (supervised)...")
    sup_results = evaluate_model_a()

    print("\nLoading unsupervised results...")
    unsup_results = evaluate_model_a_unsupervised()

    print("\nEvaluating Model B (distractors)...")
    dist_results = evaluate_model_b_distractors()
    for k, v in dist_results.items():
        print(f"  {k}: {v:.4f}")

    print("\nEvaluating Model B (hints)...")
    hint_results = evaluate_model_b_hints()
    for k, v in hint_results.items():
        print(f"  {k}: {v:.4f}")

    full_results = {
        "supervised":   sup_results,
        "unsupervised": unsup_results,
        "model_b":      {**dist_results, **hint_results},
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(full_results, f, indent=2)
    print(f"\nAll results saved to {RESULTS_PATH}")
    print_comparison_table(full_results)
    return full_results


if __name__ == "__main__":
    run_evaluation()
