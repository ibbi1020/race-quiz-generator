import streamlit as st
import random


def _get_random_sample():
    import pathlib
    import pandas as pd
    path = pathlib.Path(__file__).parent.parent.parent / "data" / "processed" / "test_df.pkl"
    try:
        df = pd.read_pickle(str(path))
        row = df.sample(1).iloc[0]
        return {
            "article":  row["article"],
            "question": row["question"],
            "options":  {lbl: row[lbl] for lbl in ["A", "B", "C", "D"]},
            "answer":   row["answer"],
        }
    except FileNotFoundError:
        st.error("Processed data not found. Run `python3 -m src.preprocessing` first.")
        return None


def render(use_tfidf: bool):
    st.header("Article Input")

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("Load Random RACE Sample", use_container_width=True):
            sample = _get_random_sample()
            if sample:
                st.session_state["article"]     = sample["article"]
                st.session_state["question"]    = sample["question"]
                st.session_state["options"]     = sample["options"]
                st.session_state["gold_answer"] = sample["answer"]
                st.session_state["quiz_ready"]  = False
                st.session_state["hint_level"]  = 0
                st.session_state["answer_checked"] = False
            st.rerun()

    with col1:
        article = st.text_area(
            "Paste a reading passage",
            value=st.session_state.get("article", ""),
            height=280,
            placeholder="Enter the reading passage here…",
            key="article_input",
        )

    if article.strip():
        st.session_state["article"] = article.strip()

    st.markdown("---")

    if st.button("Generate Quiz", type="primary", use_container_width=True):
        art = st.session_state.get("article", "").strip()
        if not art:
            st.warning("Please enter or load an article first.")
            return

        gold      = st.session_state.get("gold_answer")
        gold_opts = st.session_state.get("options")

        # If a RACE sample is loaded, reuse its original question and options
        # directly — RACE options are sentence completions, not standalone
        # sentences, so regenerating produces nonsensical questions.
        if gold and gold_opts and st.session_state.get("question"):
            all_options = list(gold_opts.values())
            random.shuffle(all_options)
            correct_text  = gold_opts[gold]
            correct_label = next(lbl for lbl, txt in zip(["A", "B", "C", "D"], all_options)
                                 if txt == correct_text)
            st.session_state["options"]        = {lbl: txt for lbl, txt in zip(["A", "B", "C", "D"], all_options)}
            st.session_state["gold_answer"]    = correct_label
            st.session_state["quiz_ready"]     = True
            st.session_state["hint_level"]     = 0
            st.session_state["answer_checked"] = False
            st.success("Quiz ready! Switch to the **Quiz** tab.")
            return

        # User-pasted article: generate question and distractors from scratch.
        # Pick a complete passage sentence (8–25 words) as the correct answer
        # so the question generator has a self-contained statement to work with.
        with st.spinner("Generating question and distractors…"):
            try:
                from src.inference import generate_question, get_distractors
                from src.model_b_train import _split_sentences

                sentences = _split_sentences(art)
                candidates = [s for s in sentences if 8 <= len(s.split()) <= 25]
                if not candidates:
                    candidates = sentences
                correct_text = candidates[len(candidates) // 2] if candidates else art[:80]

                question    = generate_question(art, correct_text, use_tfidf=use_tfidf)
                distractors = get_distractors(art, question, correct_text, use_tfidf=use_tfidf, n=3)

                fallbacks = ["None of the above", "Cannot be determined", "All of the above"]
                while len(distractors) < 3:
                    distractors.append(fallbacks[len(distractors)])

                all_options = [correct_text] + distractors[:3]
                random.shuffle(all_options)
                correct_label = next(lbl for lbl, txt in zip(["A", "B", "C", "D"], all_options)
                                     if txt == correct_text)

                st.session_state["question"]       = question
                st.session_state["options"]        = {lbl: txt for lbl, txt in zip(["A", "B", "C", "D"], all_options)}
                st.session_state["gold_answer"]    = correct_label
                st.session_state["quiz_ready"]     = True
                st.session_state["hint_level"]     = 0
                st.session_state["answer_checked"] = False
                st.success("Quiz generated! Switch to the **Quiz** tab.")
            except Exception as exc:
                st.error(f"Generation failed: {exc}")
