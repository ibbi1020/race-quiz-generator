# RACE Quiz Generator — Presentation Slides
### AL2002 Artificial Intelligence — Final Project

---

## Slide 1: Title

**RACE Reading Comprehension Quiz Generator**

AL2002 Artificial Intelligence — Final Project

Ibraheem Farooq

---

## Slide 2: Problem Statement

**Goal:** Automate multiple-choice quiz generation and answer verification from reading passages.

**Why it matters:**
- Manual exam creation is time-consuming
- RACE dataset provides 87,866 passages from real English exams
- Practical application: instant quizzes for any reading material

**Three sub-tasks:**
1. Answer Verification (is this option correct?)
2. Distractor Generation (generate plausible wrong answers)
3. Hint Ranking (which sentences help most?)

---

## Slide 3: Dataset and Feature Engineering

**RACE Dataset**
- 87,866 passages, ~100,000 questions, 4 options per question (A/B/C/D)
- Stratified 80/10/10 train/val/test split

**Expansion for binary classification**
- Each question -> 4 rows (one per option)
- Label: 1 if correct option, 0 otherwise
- ~350,000 samples, 75:25 class imbalance

**Features**
- One-hot encoding (CountVectorizer, binary=True, 15,000 tokens)
- TF-IDF (sublinear_tf, bigrams, 15,000 tokens)
- Combined text: passage + question + option

---

## Slide 4: Model A — Answer Verification (Supervised)

**Three classifiers trained on OHE features:**

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression | 0.511 | **0.476** |
| SVM (LinearSVC + Calibrated) | 0.748 | 0.431 |
| Naive Bayes | 0.750 | 0.429 |

**Weighted Soft-Vote Ensemble (LR:SVM:NB = 2:1:2)**
- Accuracy: 0.750 | Macro-F1: 0.429
- **Exact Match: 0.289** (random baseline = 0.25)

Note: LR has the highest macro-F1 because it generalizes across both classes. SVM and NB collapse to predicting the majority class.

---

## Slide 5: Model A — Unsupervised and Semi-supervised

**K-Means Clustering (k=4)**
- Trained on 20,000-sample subsample of OHE features
- Purity: 0.750 | Silhouette: 0.048
- Clusters align with class distribution; low silhouette reflects OHE feature overlap

**Label Propagation (5% labeled seed)**
- 5,000 samples, 250 labeled (one per four classes)
- kNN kernel, 7 neighbours, propagated to all 5,000 samples
- KNN fitted on propagated labels for held-out inference
- **Macro-F1: 0.430** (matches full supervised SVM with only 5% of labels)

---

## Slide 6: Model B — Distractor Generation

**Candidate extraction per passage:**
- Unigrams, bigrams, named entity runs (2-3 consecutive capitalized words)

**6 features per candidate:**

| Feature | Role |
|---|---|
| OHE cosine similarity | Surface form overlap with correct answer |
| Char bigram Jaccard | Character-level similarity |
| Passage frequency | How common the candidate is |
| Length ratio | Similar length to correct answer |
| GloVe cosine (wv_sim) | Semantic relatedness (0.3-0.7 sweet spot) |
| Question overlap (q_overlap) | Topical relevance to question |

**Logistic regression ranker trained on RACE wrong-option content words as positives**

| Metric | Score |
|---|---|
| Precision | 0.238 |
| Recall | 0.069 |
| F1 | 0.100 |
| ROUGE-1 | 0.093 |

---

## Slide 7: Question Generation

**Rule-based Wh-question generation pipeline:**

1. Split passage into sentences
2. Rank sentences by OHE cosine similarity to answer phrase
3. Classify Wh-word from keyword patterns:
   - **Why**: causal keywords (because, since, therefore...)
   - **When**: year pattern or temporal words
   - **Where**: place preposition + capitalized answer
   - **Who**: personal pronouns/person nouns + capitalized answer
   - **What**: default
4. Generate fill-in-the-blank if answer appears in top sentence, else use template

**Results (n=300 test questions):**

| Metric | Score |
|---|---|
| BLEU-1 | 0.151 |
| BLEU-4 | 0.032 |
| METEOR | 0.148 |
| ROUGE-1 | 0.184 |
| ROUGE-L | 0.169 |

---

## Slide 8: Streamlit Interface

**Four tabs:**

1. **Article Input** — paste any passage, click Generate Quiz
   - Calls question generator + distractor ranker to build a full 4-option question

2. **Quiz** — answer the generated question
   - Ensemble classifier verifies the answer and shows per-option confidence scores

3. **Hints** — progressive hint reveal
   - Hint scorer ranks passage sentences, reveals from most general to most specific

4. **Analytics** — model performance dashboard
   - Displays all evaluation metrics, comparison table, confusion matrix, session accuracy and inference latency

**Sidebar:** toggle between OHE and TF-IDF features at inference time

---

## Slide 9: Conclusions and Future Work

**Summary:**
- End-to-end quiz generation system using only classical ML, no neural networks
- Semi-supervised label propagation reaches supervised performance with 5% labels (Macro-F1 = 0.430 vs 0.431)
- Named entity extraction and wv_sim/q_overlap features improved distractor ROUGE-L from 0.057 to 0.093 after retraining
- Rule-based question generation achieves BLEU-1 = 0.151 without a learned generation model

**Limitations:**
- Bag-of-words features miss syntactic and long-range semantic relationships
- Exact match of 0.289 leaves room for improvement; models frequently predict majority class
- Low distractor precision (0.238) reflects the difficulty of matching RACE-style academic distractors with passage candidates

**Future work:**
- Replace OHE with BERT embeddings for answer verification
- Sequence-to-sequence model for question and distractor generation
- Answer extraction (find the span in the passage automatically)
- Cross-sentence attention for hint ranking
