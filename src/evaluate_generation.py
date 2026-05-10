"""
Generation-focused evaluation: BLEU, ROUGE, METEOR scores.

Compares our generated text (questions + distractors) against the
reference RACE text using NLP generation metrics.

Run: python3 -m src.evaluate_generation
Run with TF-IDF: python3 -m src.evaluate_generation --tfidf
"""
import json
import pathlib
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer


_PROJECT_ROOT  = pathlib.Path(__file__).parent.parent
PROCESSED_DIR  = str(_PROJECT_ROOT / "data" / "processed")
RESULTS_PATH   = str(_PROJECT_ROOT / "models" / "eval_results_generation.json")


def _bleu(ref, hyp, weights=(0.25, 0.25, 0.25, 0.25)):
    """Sentence-level BLEU with smoothing (handles short references)."""
    smooth = SmoothingFunction().method1
    return sentence_bleu([word_tokenize(ref.lower())],
                         word_tokenize(hyp.lower()),
                         weights=weights,
                         smoothing_function=smooth)


def _meteor(ref, hyp):
    return meteor_score([word_tokenize(ref.lower())], word_tokenize(hyp.lower()))


def _rouge_scores(ref, hyp, scorer):
    s = scorer.score(ref, hyp)
    return {
        "rouge1_f": s["rouge1"].fmeasure,
        "rouge2_f": s["rouge2"].fmeasure,
        "rougeL_f": s["rougeL"].fmeasure,
    }


# ---------------------------------------------------------------------------
# Question generation evaluation
# ---------------------------------------------------------------------------

def evaluate_question_generation(test_df, n_samples=300, use_tfidf=False):
    """Generate questions from articles and compare against RACE reference questions."""
    from src.inference import generate_question

    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    bleu1, bleu2, bleu4, meteor, r1, r2, rl = [], [], [], [], [], [], []

    for _, row in sample.iterrows():
        article    = str(row["article"])
        ref_q      = str(row["question"])
        gold_col   = row["answer"]
        correct_t  = str(row[gold_col])

        gen_q = generate_question(article, correct_t, use_tfidf=use_tfidf)
        if not gen_q.strip():
            continue

        bleu1.append(_bleu(ref_q, gen_q, weights=(1.0, 0, 0, 0)))
        bleu2.append(_bleu(ref_q, gen_q, weights=(0.5, 0.5, 0, 0)))
        bleu4.append(_bleu(ref_q, gen_q))
        meteor.append(_meteor(ref_q, gen_q))
        rs = _rouge_scores(ref_q, gen_q, scorer)
        r1.append(rs["rouge1_f"])
        r2.append(rs["rouge2_f"])
        rl.append(rs["rougeL_f"])

    return {
        "n_samples":  len(bleu1),
        "bleu_1":     float(np.mean(bleu1)),
        "bleu_2":     float(np.mean(bleu2)),
        "bleu_4":     float(np.mean(bleu4)),
        "meteor":     float(np.mean(meteor)),
        "rouge_1":    float(np.mean(r1)),
        "rouge_2":    float(np.mean(r2)),
        "rouge_l":    float(np.mean(rl)),
    }


# ---------------------------------------------------------------------------
# Distractor generation evaluation
# ---------------------------------------------------------------------------

def evaluate_distractor_generation(test_df, n_samples=200, use_tfidf=False):
    """Generate distractors and compare to the RACE reference wrong options.
    For each row, score each generated distractor against its best-matching
    reference distractor (max over the 3 references)."""
    from src.inference import get_distractors

    sample = test_df.sample(min(n_samples, len(test_df)), random_state=42)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    bleu1, bleu2, bleu4, meteor, r1, r2, rl = [], [], [], [], [], [], []

    for _, row in sample.iterrows():
        article    = str(row["article"])
        question   = str(row["question"])
        gold_col   = row["answer"]
        correct_t  = str(row[gold_col])
        ref_wrong  = [str(row[c]) for c in ["A", "B", "C", "D"] if c != gold_col]

        try:
            gen_distractors = get_distractors(article, question, correct_t,
                                              use_tfidf=use_tfidf, n=3)
        except Exception:
            continue
        if not gen_distractors:
            continue

        # For each generated distractor, take best match against the 3 references
        for gen in gen_distractors:
            if not gen.strip():
                continue
            scores_b1, scores_b2, scores_b4 = [], [], []
            scores_m, scores_r1, scores_r2, scores_rl = [], [], [], []
            for ref in ref_wrong:
                scores_b1.append(_bleu(ref, gen, weights=(1.0, 0, 0, 0)))
                scores_b2.append(_bleu(ref, gen, weights=(0.5, 0.5, 0, 0)))
                scores_b4.append(_bleu(ref, gen))
                scores_m.append(_meteor(ref, gen))
                rs = _rouge_scores(ref, gen, scorer)
                scores_r1.append(rs["rouge1_f"])
                scores_r2.append(rs["rouge2_f"])
                scores_rl.append(rs["rougeL_f"])
            bleu1.append(max(scores_b1))
            bleu2.append(max(scores_b2))
            bleu4.append(max(scores_b4))
            meteor.append(max(scores_m))
            r1.append(max(scores_r1))
            r2.append(max(scores_r2))
            rl.append(max(scores_rl))

    return {
        "n_distractors_scored": len(bleu1),
        "bleu_1":   float(np.mean(bleu1)) if bleu1 else 0.0,
        "bleu_2":   float(np.mean(bleu2)) if bleu2 else 0.0,
        "bleu_4":   float(np.mean(bleu4)) if bleu4 else 0.0,
        "meteor":   float(np.mean(meteor)) if meteor else 0.0,
        "rouge_1":  float(np.mean(r1)) if r1 else 0.0,
        "rouge_2":  float(np.mean(r2)) if r2 else 0.0,
        "rouge_l":  float(np.mean(rl)) if rl else 0.0,
    }


# ---------------------------------------------------------------------------
# Pretty-print
# ---------------------------------------------------------------------------

def _print_scores(label, scores):
    print(f"\n{label}")
    print("-" * 50)
    for k, v in scores.items():
        if isinstance(v, float):
            print(f"  {k:<14} {v:.4f}")
        else:
            print(f"  {k:<14} {v}")


def run_generation_evaluation(use_tfidf=False):
    feature_label = "TF-IDF" if use_tfidf else "OHE"
    print(f"Loading test data… (features: {feature_label})")
    test_df = pd.read_pickle(f"{PROCESSED_DIR}/test_df.pkl")

    print(f"Evaluating question generation on test sample…")
    q_scores = evaluate_question_generation(test_df, n_samples=300, use_tfidf=use_tfidf)
    _print_scores(f"Question Generation [{feature_label}]", q_scores)

    print(f"\nEvaluating distractor generation on test sample…")
    d_scores = evaluate_distractor_generation(test_df, n_samples=200, use_tfidf=use_tfidf)
    _print_scores(f"Distractor Generation [{feature_label}]", d_scores)

    results = {
        "feature_set":           feature_label,
        "question_generation":   q_scores,
        "distractor_generation": d_scores,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {RESULTS_PATH}")
    return results


if __name__ == "__main__":
    import sys
    use_tfidf = "--tfidf" in sys.argv
    run_generation_evaluation(use_tfidf=use_tfidf)
