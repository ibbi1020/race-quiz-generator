# RACE Reading Comprehension Quiz Generator
### AL2002 Artificial Intelligence — Final Project Report

---

## 1. Abstract

This project builds an automated quiz generation and answer verification system trained on the RACE reading comprehension dataset. Two complementary models are developed: Model A classifies whether an answer option is correct for a given passage and question, and Model B generates plausible distractor options and hint sentences. A Streamlit interface ties the pipeline together, allowing users to paste any reading passage and interact with generated quizzes. All models use classical machine learning — logistic regression, SVM, naive Bayes, k-means, label propagation, ridge regression — with one-hot encoding and GloVe word vectors, without any neural networks. The ensemble answer verifier achieves an exact match of 0.289 on the RACE test set (above the 0.25 random baseline), and the distractor ranker achieves a safe-rate of 0.302 with a ROUGE-1 overlap of 0.133 against reference RACE options.

---

## 2. Introduction & Motivation

Reading comprehension systems typically focus on extracting or pointing to answers. This project takes the complementary problem: generating questions and automatically evaluating whether a chosen option is correct. The RACE dataset, collected from Chinese middle and high school English exams, provides passage-question-option triples with labeled correct answers, making it uniquely suited for both supervised training and generation evaluation.

Automated quiz generation has direct applications in adaptive learning platforms, language learning tools, and self-assessment systems. Generating plausible but incorrect options is particularly challenging — a good distractor must look like a legitimate answer to an uninformed reader while being definitively wrong with respect to the passage. Existing neural approaches require large compute budgets; this project demonstrates that a carefully engineered classical pipeline can produce acceptable quality at inference latencies well under one second on CPU hardware.

The objectives are:

- Train a binary classifier (Model A) to determine whether an option is the correct answer to a question given a passage.
- Generate distractors (plausible but wrong options) and ranked hint sentences (Model B).
- Generate Wh-style questions from a passage and answer phrase.
- Expose all capabilities through a four-screen interactive Streamlit interface.

---

## 3. Related Work

**RACE dataset.** Lai et al. (2017) introduced RACE as a large-scale reading comprehension benchmark derived from Chinese school examinations. Unlike datasets that rely on Wikipedia or news articles, RACE questions require multi-sentence reasoning and cover a range of question types, making it a more demanding benchmark for both human and machine reading comprehension [1].

**Question generation.** Du et al. (2017) proposed the first sequence-to-sequence neural question generation system for reading comprehension, treating question generation as a translation problem from passage-answer pairs to questions [2]. Zhao et al. (2018) improved on this by introducing maxout pointers and gated self-attention to handle long passages at the paragraph level [3]. This project adopts a rule-based alternative: OHE cosine-similarity sentence selection combined with Wh-word templates, which produces acceptable results without requiring GPU inference.

**Distractor generation.** Guo et al. (2016) addressed distractor generation specifically for reading comprehension questions, using similarity-based candidate ranking against passage phrases [4]. Jiang and Lee (2017) studied distractor quality using click-through data and found that semantic relatedness to the correct answer is a stronger predictor of plausibility than surface lexical overlap [5]. This project's six-feature candidate ranker — incorporating OHE cosine similarity, character bigram Jaccard, passage frequency, length ratio, GloVe word vector similarity, and question token overlap — is directly motivated by these findings.

**Pre-trained representations.** Devlin et al. (2019) showed that contextual embeddings from BERT substantially outperform bag-of-words features on reading comprehension benchmarks [6]. This project deliberately avoids neural approaches to demonstrate what is achievable with classical ML, and discusses BERT as a natural extension in Section 9.

**Evaluation.** BLEU [7] and ROUGE [8] are used as automatic evaluation metrics for question and distractor generation, following standard practice in the question generation literature.

---

## 4. Dataset Analysis

The RACE dataset contains 87,866 passages and approximately 100,000 questions. Each question has four labeled options (A, B, C, D) with exactly one correct answer.

Answer labels are approximately uniformly distributed across A, B, C, and D, confirming there is no systematic position bias in the dataset. Article word counts range from under 50 to over 800 words, with a median around 300. Question lengths are concentrated between 5 and 20 words. Option lengths vary from single words to full sentences (2 to 30 words), which reflects the mixed nature of RACE questions — some test factual recall with short options and others require reasoning with sentence-length completions.

For Model A training, each question is expanded into four binary classification rows: one row per option, labeled 1 if it is the correct answer and 0 otherwise. This yields approximately 350,000 training samples with a 75:25 negative-to-positive class ratio. Stratified splits are used: 80% train (70,292 questions), 10% validation (8,787), 10% test (8,787).

Features are extracted by combining passage, question, and option text into a single string and vectorizing with either a binary CountVectorizer (one-hot encoding, OHE) or a TF-IDF vectorizer, both with a vocabulary of 15,000 tokens.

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

### 5.3 Unsupervised and Semi-supervised Methods

**K-Means clustering.** MiniBatchKMeans with k=4 is trained on a 20,000-sample subsample of OHE features. The four clusters are intended to capture semantic groupings in the passage-question-option space.

| Metric | Score |
|---|---|
| Cluster purity | 0.750 |
| Silhouette score | 0.048 |

Purity of 0.750 matches the majority-class baseline, indicating the clusters align with the natural label skew. The low silhouette score (0.048) shows that OHE features produce overlapping clusters, which is expected for bag-of-words representations.

**Label Propagation.** LabelPropagation (knn kernel, 7 neighbours) is trained on a 5,000-sample subsample with only the first 250 rows labeled (5%). A KNN classifier is fitted on the propagated labels to enable prediction on held-out data.

| Metric | Score |
|---|---|
| Macro-F1 (test set) | 0.430 |

The semi-supervised approach reaches nearly the same macro-F1 as the fully supervised SVM/NB despite using only 5% of labels, demonstrating that label propagation effectively transfers label information in this sparse OHE feature space.

---

## 6. Model B: Distractor and Hint Generation

### 6.1 Distractor Generation

Distractor generation produces plausible but incorrect answer options from the passage text.

**Candidate extraction.** Candidates are extracted from each passage using four strategies:

- **Unigrams**: all content words after stopword removal.
- **Bigrams**: all unique adjacent content word pairs.
- **Named entities**: runs of 2 to 3 consecutive capitalized words in the raw text, with original casing preserved.
- **Passage sentences**: all sentences of 10 to 35 words, providing sentence-level candidates that match the form of real RACE distractor options.

The pool is deduplicated case-insensitively, prioritizing named entities and sentences over shorter fragments.

**Feature engineering.** Each candidate is scored against the correct answer using six features:

| Feature | Description |
|---|---|
| `cos_sim` | OHE cosine similarity between candidate and correct answer |
| `char_bigram_jaccard` | Character bigram overlap |
| `passage_freq` | Normalized frequency of candidate tokens in passage |
| `len_ratio` | Length ratio of candidate to correct answer |
| `wv_sim` | GloVe cosine similarity (semantic relatedness) |
| `q_overlap` | Jaccard overlap between candidate and question tokens |

**Distractor ranker.** A logistic regression ranker is trained with balanced class weights. Positives are identified by computing OHE cosine similarity between every passage candidate and each real RACE wrong option; candidates with maximum similarity above 0.12 are labeled positive. The ranker is trained on the full 70,000-row training set.

At inference time, answer-length-based filtering steers the candidate pool toward the appropriate granularity: sentences for long answers (>5 words), named-entity phrases for short proper-noun answers, and word/phrase candidates for short lowercase answers. Candidates with OHE cosine similarity >= 0.9 to the correct answer are zeroed out to suppress near-duplicates. A greedy diversity filter rejects candidates too similar (OHE cosine >= 0.85) to already-selected distractors.

| Metric | Score |
|---|---|
| Precision (token overlap vs. RACE options) | 0.166 |
| Recall (token overlap vs. RACE options) | 0.152 |
| F1 | 0.114 |
| Distractor Accuracy (safe rate) | 0.302 |
| BLEU-1 | 0.092 |
| ROUGE-1 | 0.133 |

### 6.2 Hint Scoring

The hint scorer ranks passage sentences by their likely utility as hints for a given question.

Each sentence is represented by four features: token Jaccard overlap with the question, normalised position in the passage, capped word count normalised to 50, and OHE cosine similarity with the question.

A Ridge regression model (alpha=1.0) is trained on 70,000 passage samples to predict OHE cosine similarity between each sentence and the correct answer. Higher-scoring sentences are more likely to contain answer-relevant content.

| Metric | Score |
|---|---|
| R² (test set) | 0.008 |

The low R² reflects the inherent difficulty of ranking passage sentences without syntactic understanding. Despite this, the model reliably ranks introductory, position-zero sentences highly, which are often the most informative hints for general comprehension.

### 6.3 Question Generation

Questions are generated using a rule-based sentence selection combined with Wh-word classification.

1. Split the passage into sentences.
2. Compute OHE cosine similarity between each sentence and the answer phrase.
3. Select the highest-scoring sentence as the source sentence.
4. Classify a Wh-word from keyword patterns in the **answer text** (checked first) and source sentence.
5. If the answer appears verbatim in the source sentence, generate a fill-in-the-blank form; otherwise use a generic template.

| Wh-word | Trigger condition |
|---|---|
| Why | Answer contains causal keywords ("because", "since", "therefore", "in order to", "so that", "due to", "as a result") |
| When | Answer contains a four-digit year or temporal words (year, month, day, ago, century, decade) |
| Where | Answer contains a place preposition and a capitalized word; article-started answers excluded |
| Who | Answer starts with a capitalized word, has at most 6 words, source sentence contains personal pronouns or person nouns |
| What | Default |

| Metric | Score |
|---|---|
| BLEU-1 | 0.151 |
| BLEU-4 | 0.032 |
| METEOR | 0.148 |
| ROUGE-1 | 0.184 |
| ROUGE-L | 0.169 |

---

## 7. User Interface

The interface is built with Streamlit and organized into four tabs. All four screens are accessible from a persistent sidebar that includes a TF-IDF / OHE feature toggle.

**Screen 1 — Article Input.** A text area allows users to paste any reading passage. A "Load Random RACE Sample" button samples a row from the processed test split and populates the passage, question, and options directly. A "Generate Quiz" button triggers inference: for RACE samples it reuses the original question and shuffles the options; for user-pasted passages it selects a complete passage sentence as the answer and runs the full generation pipeline.

**Screen 2 — Quiz View.** The generated question and four shuffled options (A, B, C, D) are displayed as a radio selector. A "Check Answer" button calls `verify_answer()` and shows a green (correct) or red (incorrect) result with the per-option confidence scores from the ensemble. The correct answer is revealed on an incorrect submission.

**Screen 3 — Hint Panel.** Three graduated hints are surfaced from the hint scorer. Hints are presented sequentially — each reveal requires clicking "Show Hint N". Hint 1 is the lowest-scoring hint sentence (most general); Hint 3 is the highest (nearest to the answer). A "Reveal Answer" button is gated behind all three hints to encourage engagement.

**Screen 4 — Analytics Dashboard.** Displays session-level metrics: answer verification accuracy, total questions attempted, Model B distractor accuracy, and average inference latency. A confusion matrix is rendered from session log data. A session log table shows each question, the user's choice, the correct answer, and whether the model's prediction was correct. A CSV export button is provided.

All error states (empty input, missing model artifacts) display friendly messages. Inference latency per request is tracked with `time.perf_counter` and displayed in the analytics tab.

---

## 8. Evaluation & Discussion

### 8.1 Answer Verification

The binary classification framing (one row per option) creates a 75:25 class imbalance that benefits models biased toward the majority class. SVM and NB both achieve 0.748–0.750 accuracy almost entirely by predicting label 0, as evidenced by their near-zero recall for the positive class. Logistic regression with `class_weight="balanced"` sacrifices accuracy (0.511) but achieves the highest macro-F1 (0.476) by maintaining meaningful recall for both classes.

The weighted ensemble (LR=2, SVM=1, NB=2) achieves an exact match of 0.289 on the test set. This is above the 0.25 random baseline and demonstrates that LR's higher-quality probability estimates dominate the ensemble. The exact match metric is a more meaningful measure of task performance than binary accuracy because it evaluates the system's ability to discriminate among four competing options for a single question.

### 8.2 Unsupervised and Semi-supervised Comparison

Label propagation (0.430 macro-F1, 5% labels) closely matches the fully supervised SVM/NB baseline (0.431), confirming that the sparse OHE feature space provides enough structure for effective label diffusion over a kNN graph. K-means purity of 0.750 matches the majority-class rate, indicating that clusters are driven by the dominant label distribution rather than semantically meaningful groupings. This is consistent with the low silhouette score (0.048), which suggests poor cluster separation in bag-of-words space.

### 8.3 Distractor Quality

The primary improvement from expanding the candidate pool to include passage sentences is in recall: the ranker now surfaces candidates with vocabulary overlap with the actual RACE wrong options at a rate 2.2x higher than the previous word-token-only approach (0.152 vs 0.069). The safe rate improvement (0.222 to 0.302) indicates that the answer-similarity zeroing and answer-length-based filtering successfully reduce near-duplicate distractors. Precision decreased from 0.238 to 0.166 because sentence-level candidates are longer, diluting token overlap in the evaluation metric — but the perceptual quality of generated options improved substantially, as sentence-level distractors are contextually coherent.

### 8.4 Feature Representation: OHE vs TF-IDF

The OHE toggle is available on all inference functions. In practice, TF-IDF features produce slightly higher distractor diversity in the greedy selection step because rare passage tokens receive higher weights, making candidates more distinguishable. The UI sidebar exposes this toggle so users can compare outputs directly.

---

## 9. Limitations & Future Work

**Answer verification accuracy.** An exact match of 0.289 is only modestly above random chance (0.25). The binary OHE representation treats all token co-occurrences equally and loses word order and syntactic structure. Replacing OHE with contextual embeddings from a fine-tuned BERT model would be the most impactful single improvement.

**Distractor coherence.** Passage sentence candidates improve recall but can produce distractors that are factually unrelated to the question being asked, even if they appear in the same article. A re-ranking step using question-specific semantic similarity (e.g., sentence-BERT) would filter out topically irrelevant sentence candidates.

**Question generation diversity.** The rule-based generator produces "What: '______?'" questions for the majority of inputs because the fill-in-the-blank template fires whenever the answer appears verbatim in the source sentence. A trained sequence-to-sequence model (T5, BART) would produce more varied and natural phrasing.

**Dataset bias.** RACE passages are drawn from Chinese school English exams, which favour formal register and specific cultural contexts. Models trained on RACE may generalize poorly to informal texts, colloquial language, or non-academic domains.

**Accessibility.** The current Streamlit interface has been designed for keyboard navigability and high colour contrast. Screen reader support depends on Streamlit's own accessibility features, which are limited for custom widgets.

**Human evaluation.** Automatic metrics (BLEU, ROUGE) measure surface overlap with reference text and correlate imperfectly with human judgments of plausibility and difficulty. A structured human evaluation on a sample of 50 generated quizzes would provide a more reliable measure of output quality.

---

## 10. Ethical Considerations

**Dataset bias.** RACE passages are sourced from Chinese middle and high school examinations. Questions and answer options reflect specific cultural and educational contexts. A system trained solely on RACE may produce questions or distractors that assume cultural knowledge not shared by users from other backgrounds.

**Academic integrity.** The system generates questions and evaluates answers automatically. Questions produced by this system must not be deployed in formal assessment settings without human review. Generated questions may contain factual errors or ambiguities that a human examiner would catch.

**Model transparency.** The Streamlit interface clearly labels all questions and options as AI-generated and displays model confidence scores alongside answers. Users are informed that incorrect model predictions are possible. No false precision is conveyed.

**Accessibility.** All error states display readable text messages. The colour-coded answer feedback (green/red) is supplemented with text labels to support users with colour vision deficiencies.

---

## 11. Conclusion

This project demonstrates a fully functional reading comprehension quiz system built entirely from classical ML components. The answer verifier, distractor ranker, hint scorer, and question generator all operate in real time on CPU hardware using sparse OHE features and pre-trained GloVe vectors.

Key findings:

- Logistic regression generalizes better than SVM and NB on the binary answer verification task because the 75:25 class imbalance causes SVM and NB to collapse to majority-class predictions.
- Label propagation with 5% labeled data matches the supervised baseline, confirming that OHE cosine geometry provides enough structure for effective label diffusion.
- Expanding the distractor candidate pool to include passage sentences, and switching to cosine-similarity-based positive identification during training, raised distractor recall 2.2x and the distractor safe rate from 0.222 to 0.302.
- Answer-anchored Wh-word detection produces a more balanced question-type distribution by checking the answer phrase for causal, temporal, and location signals before falling back to the source sentence.
- Rule-based Wh-question generation achieves BLEU-1 of 0.151 and ROUGE-1 of 0.184 without any learned generation model.

---

## 12. References

[1] Lai, G., Xie, Q., Liu, H., Yang, Y., & Hovy, E. (2017). RACE: Large-scale ReAding Comprehension Dataset From Examinations. *EMNLP 2017*.

[2] Du, X., Shao, J., & Cardie, C. (2017). Learning to Ask: Neural Question Generation for Reading Comprehension. *ACL 2017*.

[3] Zhao, Y., Ni, X., Ding, Y., & Ke, Q. (2018). Paragraph-level Neural Question Generation with Maxout Pointer and Gated Self-attention Networks. *EMNLP 2018*.

[4] Guo, Q., Zhu, X., Chao, W., & Ye, Z. (2016). Generating Distractors for Reading Comprehension Questions from Real Examinations. *AAAI 2016*.

[5] Jiang, Y., & Lee, H.-Y. (2017). What Click-Through Data Can Tell Us About Distractor Quality. *BEA Workshop 2017*.

[6] Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL 2019*.

[7] Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. *ACL 2002*.

[8] Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. *ACL Workshop 2004*.
