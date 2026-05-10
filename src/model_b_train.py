import os
import re
import json
import numpy as np
import pandas as pd
import joblib
import pathlib
from collections import Counter
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics.pairwise import cosine_similarity as _cos_sim

_PROJECT_ROOT  = pathlib.Path(__file__).parent.parent
MODEL_B_DIR    = str(_PROJECT_ROOT / "models" / "model_b" / "traditional")
PROCESSED_DIR  = str(_PROJECT_ROOT / "data" / "processed")
VECTORIZER_DIR = str(_PROJECT_ROOT / "vectorizers")

_STOP = frozenset([
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "up", "about", "into", "through",
    "during", "before", "after", "above", "below", "between", "each",
    "but", "and", "or", "not", "so", "if", "this", "that", "these",
    "those", "it", "its", "i", "he", "she", "they", "we", "you",
    "over", "under", "then", "than", "also", "just", "more", "when",
])


# ---------------------------------------------------------------------------
# Shared text utilities
# ---------------------------------------------------------------------------

def _tokenize(text):
    tokens = re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()
    return [t for t in tokens if t not in _STOP and len(t) > 1]


def _split_sentences(text):
    # Split on: sentence-ending punctuation + whitespace/capital, or bare newlines
    parts = re.split(r"(?<=[.!?])\s+|(?<=[.!?])(?=[A-Z])|\n+", text)
    return [s.strip() for s in parts if len(s.strip()) > 10]


# ---------------------------------------------------------------------------
# Distractor ranker — feature engineering
# ---------------------------------------------------------------------------

def _extract_candidates(article):
    tokens = _tokenize(article)
    freq = Counter(tokens)
    unigrams = list(freq.keys())
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
    bigrams_ok = list(set(bigrams))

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
                named.append(" ".join(run))  # preserve original casing
        i += 1

    # Passage sentences: provide sentence-level candidates matching the length
    # and form of real RACE distractor options. Cap at 35 words to exclude
    # run-on paragraph chunks that appear in some RACE articles.
    sentences = [s for s in _split_sentences(article) if len(s.split()) <= 35]

    # Deduplicate case-insensitively, preferring original-case entries
    seen_lower = set()
    out = []
    for c in named + sentences + unigrams + bigrams_ok:
        key = c.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            out.append(c)
    return out


def _char_bigram_jaccard(s1, s2):
    def bigrams(s):
        s = s.lower().replace(" ", "")
        return set(s[i:i + 2] for i in range(len(s) - 1)) if len(s) >= 2 else set()

    a, b = bigrams(s1), bigrams(s2)
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _passage_freq(candidate, article_tokens):
    cand_tokens = candidate.lower().split()
    if not cand_tokens:
        return 0.0
    total = len(article_tokens) + 1
    return sum(article_tokens.count(t) for t in cand_tokens) / (len(cand_tokens) * total)


def build_candidate_features(candidates, correct_answer, article, ohe_vec,
                              question="", wv=None):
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

        # wv_sim: Word2Vec cosine similarity to correct answer (sweet spot 0.3–0.7)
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


def build_distractor_training_data(df, ohe_vec, wv=None, max_rows=70000, random_state=42):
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

        # Identify positives: candidates with highest OHE cosine similarity to
        # any real RACE wrong option.  This works for both word-level and
        # sentence-level candidates because RACE wrong options span both forms.
        from src.preprocessing import clean_text
        wrong_matrix = ohe_vec.transform([clean_text(o) for o in wrong_opts])
        cand_matrix  = ohe_vec.transform([clean_text(c) for c in candidates])
        sim_matrix   = _cos_sim(wrong_matrix, cand_matrix)  # (n_wrong, n_cands)
        max_sims     = sim_matrix.max(axis=0)               # (n_cands,)

        pos_mask = max_sims >= 0.12
        pos_cands = [candidates[i] for i in range(len(candidates)) if pos_mask[i]]
        neg_cands = [candidates[i] for i in range(len(candidates)) if not pos_mask[i]]
        if not pos_cands:
            continue

        n_neg = min(len(pos_cands) * 4, len(neg_cands))
        neg_idx = rng.choice(len(neg_cands), size=n_neg, replace=False)
        neg_cands = [neg_cands[i] for i in neg_idx]

        all_cands = pos_cands + neg_cands
        labels    = [1] * len(pos_cands) + [0] * len(neg_cands)
        feats = build_candidate_features(all_cands, correct, article, ohe_vec,
                                         question=question, wv=wv)
        X_parts.append(feats)
        y_parts.append(np.array(labels, dtype=np.int32))

    if not X_parts:
        return np.zeros((0, 6), dtype=np.float32), np.zeros(0, dtype=np.int32)
    return np.vstack(X_parts), np.concatenate(y_parts)


def train_distractor_ranker(X, y):
    lr = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=42)
    lr.fit(X, y)
    return lr


# ---------------------------------------------------------------------------
# Hint scorer — feature engineering
# ---------------------------------------------------------------------------

def _jaccard_token_overlap(s1, s2):
    a, b = set(_tokenize(s1)), set(_tokenize(s2))
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_sentence_features(sentences, question, ohe_vec):
    from src.preprocessing import clean_text
    q_vec = ohe_vec.transform([clean_text(question)])
    n = len(sentences)
    rows = []
    for i, sent in enumerate(sentences):
        jaccard = _jaccard_token_overlap(sent, question)
        position = i / max(n - 1, 1)
        length_norm = min(len(sent.split()) / 50.0, 1.0)
        s_vec = ohe_vec.transform([clean_text(sent)])
        cos_sim = float(_cos_sim(s_vec, q_vec)[0, 0])
        rows.append([jaccard, position, length_norm, cos_sim])
    return np.array(rows, dtype=np.float32)


def build_hint_training_data(df, ohe_vec, max_rows=70000, random_state=42):
    from src.preprocessing import clean_text
    sample = df.sample(min(max_rows, len(df)), random_state=random_state)
    X_parts, y_parts = [], []

    for _, row in sample.iterrows():
        article = str(row["article"])
        question = str(row["question"])
        answer_col = row["answer"]
        correct = str(row[answer_col])
        sentences = _split_sentences(article)
        if len(sentences) < 2:
            continue
        feats = build_sentence_features(sentences, question, ohe_vec)
        ans_vec = ohe_vec.transform([clean_text(correct)])
        labels = np.array(
            [float(_cos_sim(ohe_vec.transform([clean_text(s)]), ans_vec)[0, 0]) for s in sentences],
            dtype=np.float32,
        )
        X_parts.append(feats)
        y_parts.append(labels)

    if not X_parts:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.vstack(X_parts), np.concatenate(y_parts)


def train_hint_scorer(X, y):
    ridge = Ridge(alpha=1.0)
    ridge.fit(X, y)
    return ridge


# ---------------------------------------------------------------------------
# Word2Vec loading (gensim downloader)
# ---------------------------------------------------------------------------

def load_and_save_word2vec(save_path, model_name="glove-wiki-gigaword-100"):
    import gensim.downloader as gensim_dl
    print(f"  Downloading {model_name} (~130 MB)...")
    wv = gensim_dl.load(model_name)
    wv.save(save_path)
    print(f"  Word2Vec saved to {save_path}")
    return wv


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _backup_pkl(path):
    import shutil
    p = pathlib.Path(path)
    if p.exists():
        backup = p.with_name(p.stem + "_backup" + p.suffix)
        shutil.copy2(str(p), str(backup))
        print(f"  Backed up {p.name} → {backup.name}")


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

    print("Building distractor ranker training data (up to 70 000 rows)...")
    X_dist, y_dist = build_distractor_training_data(train_df, ohe_vec, wv=wv)
    print(f"  Samples: {len(y_dist)}, positive rate: {y_dist.mean():.3f}")
    dist_ranker = train_distractor_ranker(X_dist, y_dist)
    joblib.dump(dist_ranker, dist_path)
    print("  distractor_ranker.pkl saved.")

    print("Building hint scorer training data (up to 70 000 rows)...")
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


if __name__ == "__main__":
    run_model_b_training()
