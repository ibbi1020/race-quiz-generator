"""
Inference API — four public functions, each accepting a use_tfidf bool flag.
All models and vectorizers are lazy-loaded on first use.
"""
import re
import numpy as np
import joblib
import pathlib
from sklearn.metrics.pairwise import cosine_similarity as _cos_sim

_PROJECT_ROOT  = pathlib.Path(__file__).parent.parent
_MODEL_A_DIR   = str(_PROJECT_ROOT / "models" / "model_a" / "traditional")
_MODEL_B_DIR   = str(_PROJECT_ROOT / "models" / "model_b" / "traditional")
_VEC_DIR       = str(_PROJECT_ROOT / "vectorizers")

_cache = {}


def _load(key, path):
    if key not in _cache:
        _cache[key] = joblib.load(path)
    return _cache[key]


def _ohe():
    return _load("ohe", f"{_VEC_DIR}/ohe_vectorizer.pkl")


def _tfidf():
    return _load("tfidf", f"{_VEC_DIR}/tfidf_vectorizer.pkl")


def _vec(use_tfidf):
    return _tfidf() if use_tfidf else _ohe()


def _lr():
    return _load("lr", f"{_MODEL_A_DIR}/lr.pkl")


def _svm():
    return _load("svm", f"{_MODEL_A_DIR}/svm.pkl")


def _nb():
    return _load("nb", f"{_MODEL_A_DIR}/nb.pkl")


def _dist_ranker():
    return _load("dist", f"{_MODEL_B_DIR}/distractor_ranker.pkl")


def _hint_scorer():
    return _load("hint", f"{_MODEL_B_DIR}/hint_scorer.pkl")


def _wv():
    if "wv" not in _cache:
        try:
            from gensim.models import KeyedVectors
            _cache["wv"] = KeyedVectors.load(f"{_MODEL_B_DIR}/word2vec.model")
        except Exception:
            _cache["wv"] = None
    return _cache["wv"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _combined_text(article, question, option):
    from src.preprocessing import build_combined_text
    return build_combined_text(article, question, option)


def _split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 10]


def _tokenize_simple(text):
    _STOP = frozenset([
        "a", "an", "the", "is", "are", "was", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "can", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "and", "or", "not", "it", "its",
        "this", "that", "i", "he", "she", "they", "we", "you",
    ])
    tokens = re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split()
    return [t for t in tokens if t not in _STOP and len(t) > 1]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def verify_answer(article, question, options, gold_answer=None, use_tfidf=False):
    """
    Verify which option is most likely correct using the soft-vote ensemble.

    Parameters
    ----------
    article : str
    question : str
    options  : dict mapping label ('A'/'B'/'C'/'D') to option text,
               or list of 4 strings (treated as A/B/C/D in order)
    gold_answer : str or None  — 'A','B','C','D' if known
    use_tfidf   : bool

    Returns
    -------
    dict with keys:
        predicted   — predicted option label ('A'–'D')
        probabilities — {'A': float, ...}
        correct     — True/False or None if gold_answer not supplied
    """
    if isinstance(options, list):
        options = {lbl: txt for lbl, txt in zip(["A", "B", "C", "D"], options)}

    vec = _vec(use_tfidf)
    labels = list(options.keys())
    texts = [_combined_text(article, question, options[lbl]) for lbl in labels]
    X = vec.transform(texts)

    lr, svm, nb = _lr(), _svm(), _nb()
    # For NB, always use OHE features (NB requires non-negative OHE input)
    X_ohe = _ohe().transform(texts)
    avg_proba = (
        lr.predict_proba(X)
        + svm.predict_proba(X)
        + nb.predict_proba(X_ohe)
    ) / 3.0

    # prob of being correct (class index 1)
    scores = avg_proba[:, 1]
    best_idx = int(np.argmax(scores))
    predicted = labels[best_idx]

    probs = {lbl: float(scores[i]) for i, lbl in enumerate(labels)}
    correct = (predicted == gold_answer) if gold_answer is not None else None
    return {"predicted": predicted, "probabilities": probs, "correct": correct}


def generate_question(article, answer, use_tfidf=False):
    """
    Generate a fill-in-the-blank or Wh-question from article centred on answer.

    Returns
    -------
    str — generated question
    """
    from src.model_a_train import generate_question as _gen_q
    vec = _vec(use_tfidf)
    # generate_question in model_a_train uses OHE cosine internally;
    # we pass the chosen vectorizer for consistency.
    return _gen_q(article, answer, vec)


def get_distractors(article, question, correct_answer, use_tfidf=False, n=3, diversity_thresh=0.85):
    """
    Generate n plausible but incorrect distractors for correct_answer.

    Returns
    -------
    list[str] — up to n distractor strings
    """
    from src.preprocessing import clean_text
    from src.model_b_train import _extract_candidates, build_candidate_features

    vec = _vec(use_tfidf)
    ranker = _dist_ranker()

    # Candidate pool from passage
    candidates = _extract_candidates(article)
    candidates = [c for c in candidates if c.lower() != correct_answer.lower()]

    # Augment with Word2Vec neighbours not already in article
    wv = _wv()
    if wv is not None:
        ans_tokens = _tokenize_simple(correct_answer)
        for tok in ans_tokens[:3]:
            if tok in wv:
                try:
                    neighbours = [w for w, _ in wv.most_similar(tok, topn=10)]
                    for nb_word in neighbours:
                        if nb_word.lower() not in article.lower() and nb_word.lower() != correct_answer.lower():
                            candidates.append(nb_word)
                except Exception:
                    pass

    if not candidates:
        return []

    # Score candidates
    feats = build_candidate_features(candidates, correct_answer, article, _ohe(),
                                      question=question, wv=_wv())
    scores = ranker.predict_proba(feats)[:, 1]

    # Greedy diverse selection
    order = np.argsort(scores)[::-1]
    selected = []
    for idx in order:
        cand = candidates[idx]
        cand_vec = vec.transform([clean_text(cand)])
        # Reject if too similar to already selected distractors
        too_similar = any(
            _cos_sim(cand_vec, vec.transform([clean_text(s)]))[0, 0] >= diversity_thresh
            for s in selected
        )
        if not too_similar:
            selected.append(cand)
        if len(selected) >= n:
            break

    return selected


def get_hints(article, question, use_tfidf=False, n=3):
    """
    Return n hints ordered from general context (hint 1) to near-explicit clue (hint n).

    Returns
    -------
    list[str] — hint strings, len <= n
    """
    from src.model_b_train import build_sentence_features

    vec = _vec(use_tfidf)
    scorer = _hint_scorer()
    sentences = _split_sentences(article)
    if not sentences:
        return []

    feats = build_sentence_features(sentences, question, _ohe())
    scores = scorer.predict(feats)

    order = np.argsort(scores)[::-1]
    top_idx = order[:n]
    # Sort selected hints by score ascending so hint 1 is most general
    top_idx_sorted = sorted(top_idx, key=lambda i: scores[i])
    return [sentences[i] for i in top_idx_sorted]
