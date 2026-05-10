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
    from src.model_a_train import generate_question as _gen_q
    vec = _vec(use_tfidf)
    # generate_question in model_a_train uses OHE cosine internally;
    # we pass the chosen vectorizer for consistency.
    return _gen_q(article, answer, vec)


def get_distractors(article, question, correct_answer, use_tfidf=False, n=3, diversity_thresh=0.85):
    from src.preprocessing import clean_text
    from src.model_b_train import _extract_candidates, build_candidate_features

    vec = _vec(use_tfidf)
    ranker = _dist_ranker()

    # Candidate pool from passage
    candidates = _extract_candidates(article)
    candidates = [c for c in candidates if c.lower() != correct_answer.lower()]

    ans_words = correct_answer.split()
    if len(ans_words) > 5:
        # Long answer: force sentence-level candidates so the ranker can't
        # waste picks on single-word or bigram fragments.
        sent_cands = [c for c in candidates if len(c.split()) >= 5]
        if len(sent_cands) >= n:
            candidates = sent_cands
    elif len(ans_words) <= 3 and ans_words[0][0].isupper():
        # Proper-noun answer: prefer named-entity candidates, cap at 6 words.
        cap_cands = [c for c in candidates if c[0].isupper() and len(c.split()) <= 6]
        if len(cap_cands) >= n:
            candidates = cap_cands
    else:
        # Short lowercase answer: word/short-phrase candidates only.
        candidates = [c for c in candidates if len(c.split()) <= 6]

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

    # Zero out candidates whose OHE cosine to the correct answer is >= 0.9.
    # feats[:, 0] is the cos_sim feature computed inside build_candidate_features.
    # This catches near-duplicate bigrams like "hotel sahrai" when the answer is
    # "The Hotel Sahrai." — same tokens, cos_sim = 1.0, but string != answer.
    scores[feats[:, 0] >= 0.9] = 0.0

    # Greedy diverse selection
    order = np.argsort(scores)[::-1]
    selected = []
    for idx in order:
        if scores[idx] == 0.0:
            break
        cand = candidates[idx]
        cand_vec = vec.transform([clean_text(cand)])
        too_similar = any(
            _cos_sim(cand_vec, vec.transform([clean_text(s)]))[0, 0] >= diversity_thresh
            for s in selected
        )
        if not too_similar:
            selected.append(_fix_distractor_case(cand))
        if len(selected) >= n:
            break

    return selected


def _fix_distractor_case(cand):
    # All-lowercase short phrases are extracted tokens — restore readable casing.
    # Sentences already have mixed case and are left as-is.
    if cand == cand.lower() and len(cand.split()) <= 5:
        return cand.title()
    if cand and cand[0].islower():
        return cand[0].upper() + cand[1:]
    return cand


def get_hints(article, question, use_tfidf=False, n=3):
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
