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
    # LR uses class_weight="balanced" on a 75/25 split — trades accuracy for
    # recall balance; actual accuracy is ~0.51.
    assert acc > 0.45, f"LR accuracy too low: {acc}"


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
