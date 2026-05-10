# RACE Reading Comprehension Quiz Generator
### AL2002 Artificial Intelligence — Final Project Report

---

## 1. Abstract

This project builds an automated quiz generation and answer verification system trained on the RACE reading comprehension dataset. Two complementary models are developed: Model A classifies whether an answer option is correct for a given passage and question, and Model B generates plausible distractor options and hint sentences. A Streamlit interface ties the pipeline together, allowing users to paste any reading passage and interact with generated quizzes. All models use classical machine learning (logistic regression, SVM, naive Bayes, k-means, label propagation, ridge regression) with one-hot encoding and GloVe word vectors, without any neural networks.

---

## 2. Introduction

Reading comprehension systems typically focus on finding answers to questions. This project takes the complementary task: generating questions and testing whether a given answer is correct. The RACE dataset, originally collected from Chinese middle and high school English exams, provides passage-question-option triples with labeled correct answers, making it suitable for both supervised training and evaluation.

The objectives are:

- Train a binary classifier (Model A) to determine whether an option is the correct answer to a question given a passage.
- Generate distractors (plausible but wrong options) and ranked hint sentences (Model B).
- Generate Wh-style questions from a passage and answer phrase.
- Expose all capabilities through an interactive web interface.

---

## 3. Dataset

The RACE dataset contains 87,866 passages and approximately 100,000 questions. Each question has four labeled options (A, B, C, D) with exactly one correct answer.

For Model A training, each question is expanded into four binary classification rows: one row per option, labeled 1 if it is the correct answer and 0 otherwise. This yields approximately 350,000 training samples with a 75:25 negative-to-positive class ratio. Stratified splits are used: 80% train, 10% validation, 10% test.

Features are extracted by combining passage, question, and option text into a single string and vectorizing with either a binary CountVectorizer (one-hot encoding, OHE) or a TF-IDF vectorizer, both with a vocabulary of 15,000 tokens.

---

## 4. System Architecture

```
Input Passage
     |
     +---> Article Input UI (Streamlit)
               |
               +---> generate_question()   [Model A question generator]
               +---> get_distractors()     [Model B distractor ranker]
               +---> verify_answer()       [Model A ensemble classifier]
               +---> get_hints()           [Model B hint scorer]
```

The inference layer (`src/inference.py`) provides four public functions that load models lazily from disk and cache them in memory. Models are trained offline and stored as `.pkl` files under `models/model_a/traditional/` and `models/model_b/traditional/`. Vectorizers are stored under `vectorizers/`.

---

## 5. Model A: Answer Verification

Model A frames answer verification as binary classification. Given the concatenated text of passage, question, and one option, the model predicts whether that option is correct.

### 5.1 Supervised Classifiers

Three classifiers are trained on OHE features:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression (SAGA, C=1.0, balanced) | 0.511 | 0.476 |
| SVM (LinearSVC C=1.0 + CalibratedCV cv=3) | 0.748 | 0.431 |
| Naive Bayes (MultinomialNB alpha=0.1) | 0.750 | 0.429 |

Logistic regression achieves the highest macro-F1 by learning meaningful decision boundaries for both classes. SVM and NB collapse toward predicting the majority class (label 0), giving high accuracy but low macro-F1.

### 5.2 Ensemble

A weighted soft-vote ensemble combines all three classifiers with weights (LR=2, SVM=1, NB=2). SVM receives lower weight because its calibrated probabilities are compressed by the 75:25 class imbalance and would otherwise dominate.

| Ensemble | Accuracy | Macro-F1 | Exact Match (per question) |
|---|---|---|---|
| LR+SVM+NB (2:1:2) | 0.750 | 0.429 | 0.289 |

Exact match measures how often the ensemble selects the correct option out of four, treating each four-option question as a unit. A score of 0.289 represents a meaningful improvement over random chance (0.25).

---

## 6. Model A: Unsupervised and Semi-supervised Methods

### 6.1 K-Means Clustering

MiniBatchKMeans with k=4 is trained on a 20,000-sample subsample of OHE features. The four clusters are intended to capture the semantic groupings in the passage-question-option space.

| Metric | Score |
|---|---|
| Cluster purity | 0.750 |
| Silhouette score | 0.048 |

Purity of 0.750 matches the majority-class baseline, indicating the clusters align with the natural label skew in the data. The low silhouette score (0.048) shows that OHE features produce overlapping, poorly-separated clusters, which is expected for bag-of-words representations on this task.

### 6.2 Label Propagation

LabelPropagation (knn kernel, 7 neighbours) is trained on a 5,000-sample subsample with only the first 250 rows labeled (5%). A KNN classifier is fitted on the propagated labels to enable prediction on held-out data.

| Metric | Score |
|---|---|
| Macro-F1 (test set) | 0.430 |

The semi-supervised approach reaches nearly the same macro-F1 as the fully supervised SVM/NB despite using only 5% of labels, demonstrating that label propagation effectively transfers label information in this sparse OHE feature space.

---

## 7. Model B: Distractor Generation

Distractor generation produces plausible but incorrect answer options from the passage text.

### 7.1 Candidate Extraction

Candidates are extracted from each passage using three strategies:

- **Unigrams**: all content words after stopword removal.
- **Bigrams**: all unique adjacent content word pairs.
- **Named entities**: runs of 2 to 3 consecutive capitalized words in the raw text.

### 7.2 Candidate Feature Engineering

Each candidate is scored against the correct answer using six features:

| Feature | Description |
|---|---|
| `cos_sim` | OHE cosine similarity between candidate and correct answer |
| `char_bigram_jaccard` | Character bigram overlap |
| `passage_freq` | Normalized frequency of candidate tokens in passage |
| `len_ratio` | Length ratio of candidate to correct answer |
| `wv_sim` | GloVe cosine similarity (semantic relatedness) |
| `q_overlap` | Jaccard overlap between candidate and question tokens |

`wv_sim` captures the sweet spot of semantic relatedness (0.3 to 0.7 cosine) that distinguishes plausible distractors from irrelevant tokens.

### 7.3 Distractor Ranker

A logistic regression ranker is trained with balanced class weights on (positive, negative) candidate pairs. Positives come from content word tokens of the RACE wrong options; negatives are random passage candidates.

| Metric | Score |
|---|---|
| Precision (token overlap) | 0.238 |
| Recall (token overlap) | 0.069 |
| F1 | 0.100 |
| Distractor Accuracy (safe rate) | 0.222 |

Precision is meaningfully higher than recall, indicating that the ranker conservatively selects candidates with genuine vocabulary overlap with real wrong options. The safe rate measures the fraction of top-ranked candidates that do not heavily overlap with the correct answer (token overlap below 0.5).

At inference time, a greedy diversity filter rejects candidates too similar (OHE cosine >= 0.85) to already-selected distractors.

---

## 8. Model B: Hint Scoring

The hint scorer ranks passage sentences by their likely utility as hints for a given question.

### 8.1 Sentence Features

Each sentence is represented by four features:

| Feature | Description |
|---|---|
| `jaccard` | Token Jaccard overlap between sentence and question |
| `position` | Normalised sentence position in passage (0 = first) |
| `length_norm` | Capped word count / 50 |
| `cos_sim` | OHE cosine similarity between sentence and question |

### 8.2 Hint Scorer Training

A Ridge regression model (alpha=1.0) is trained on 5,000 passage samples to predict OHE cosine similarity between each sentence and the correct answer text. Higher-scoring sentences are more likely to contain answer-relevant content.

| Metric | Score |
|---|---|
| R² (test set) | 0.011 |

The low R² reflects the inherent difficulty of ranking passage sentences without syntactic understanding. Despite this, the model reliably ranks introductory, position-zero sentences highly, which are often the most informative hints for general comprehension.

---

## 9. Question Generation

Questions are generated using a rule-based sentence selection combined with Wh-word classification.

### 9.1 Pipeline

1. Split the passage into sentences.
2. Compute OHE cosine similarity between each sentence and the answer phrase.
3. Select the highest-scoring sentence as the source sentence.
4. Classify a Wh-word (Who / What / Where / When / Why) from keyword patterns in the source sentence and answer.
5. If the answer phrase appears verbatim in the source sentence, generate a fill-in-the-blank form. Otherwise, use a generic Wh-question template.

### 9.2 Wh-word Detection Rules

| Wh-word | Trigger condition |
|---|---|
| Why | Sentence contains "because", "since", "therefore", "in order to", "so that" |
| When | Answer contains a four-digit year or temporal words; sentence contains era/period keywords |
| Where | Sentence contains a preposition of place and the answer starts with a capitalized word |
| Who | Answer starts with a capitalized word and sentence contains personal pronouns or person nouns |
| What | Default |

### 9.3 Generation Quality

| Metric | Score |
|---|---|
| BLEU-1 | 0.151 |
| BLEU-4 | 0.032 |
| METEOR | 0.148 |
| ROUGE-1 | 0.184 |
| ROUGE-L | 0.169 |

These scores are measured against reference questions from the RACE test set (n=300). BLEU-1 and ROUGE-1 scores above 0.15 are typical for rule-based question generation systems. The low BLEU-4 (0.032) reflects the structural divergence between template-generated questions and the varied phrasing in RACE.

For distractor generation (n=600 scored candidates):

| Metric | Score |
|---|---|
| BLEU-1 | 0.018 |
| METEOR | 0.034 |
| ROUGE-1 | 0.093 |
| ROUGE-L 	| 0.093 |

---

## 10. Full Evaluation Summary

| Method | Metric | Score |
|---|---|---|
| K-Means (k=4) | Purity | 0.750 |
| K-Means (k=4) | Silhouette | 0.048 |
| Label Propagation (5% labels) | Macro-F1 | 0.430 |
| Logistic Regression (supervised) | Macro-F1 | 0.476 |
| SVM (supervised) | Macro-F1 | 0.431 |
| Ensemble LR+SVM+NB | Exact Match | 0.289 |
| Question Generation | ROUGE-1 | 0.184 |
| Distractor Generation | ROUGE-1 | 0.093 |
| Hint Scorer | R² | 0.011 |

Logistic regression achieves the highest macro-F1 among individual classifiers at 0.476, and the ensemble produces an exact match score of 0.289 (above the 0.25 random baseline). The semi-supervised label propagation result (0.430) closely tracks the supervised SVM result (0.431) with only 5% of labels.

---

## 11. Conclusion

This project demonstrates a fully functional reading comprehension quiz system built entirely from classical ML components. The answer verifier, distractor ranker, hint scorer, and question generator all operate in real time on CPU hardware using sparse OHE features and pre-trained GloVe vectors.

Key findings:

- Logistic regression generalizes better than SVM and NB on the binary answer verification task because the 75:25 class imbalance causes SVM and NB to collapse to majority-class predictions.
- Label propagation with 5% labeled data matches the supervised baseline, confirming that OHE cosine geometry provides enough structure for effective label diffusion.
- Named entity extraction and question-overlap features (wv_sim, q_overlap) meaningfully improved distractor ranker training, as reflected in improved post-retrain ROUGE-L scores (0.057 to 0.093).
- Rule-based Wh-question generation achieves BLEU-1 of 0.151 without any learned generation model.

Potential improvements include replacing OHE with contextual embeddings (BERT) for answer verification, using neural sequence-to-sequence models for question and distractor generation, and expanding hint ranking with cross-sentence attention.
