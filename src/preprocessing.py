import re
import os
import pathlib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

_PROJECT_ROOT  = pathlib.Path(__file__).parent.parent
DATA_PATH      = str(_PROJECT_ROOT / "data" / "raw" / "train.csv")
PROCESSED_DIR  = str(_PROJECT_ROOT / "data" / "processed")
VECTORIZER_DIR = str(_PROJECT_ROOT / "vectorizers")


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
    if text is None or (isinstance(text, float) and text != text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)   # strip punctuation first
    text = re.sub(r"\d+", " ", text)        # then strip digits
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
    X_train_ohe = None
    for name, texts in [("train", train_texts), ("val", val_texts), ("test", test_texts)]:
        X_ohe   = ohe_vec.transform(texts)
        X_tfidf = tfidf_vec.transform(texts)
        sp.save_npz(f"{PROCESSED_DIR}/X_{name}_ohe.npz",   X_ohe)
        sp.save_npz(f"{PROCESSED_DIR}/X_{name}_tfidf.npz", X_tfidf)
        if name == "train":
            X_train_ohe = X_ohe

    np.save(f"{PROCESSED_DIR}/y_train.npy", train_exp["label"].values)
    np.save(f"{PROCESSED_DIR}/y_val.npy",   val_exp["label"].values)
    np.save(f"{PROCESSED_DIR}/y_test.npy",  test_exp["label"].values)

    print(f"Done. Train shape: {X_train_ohe.shape}")


if __name__ == "__main__":
    run_preprocessing()
