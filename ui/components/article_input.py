"""Screen 1 — Article Input: paste text or load a random RACE sample."""
import streamlit as st
import random


def _get_random_sample():
    """Load a random row from the RACE test split."""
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
    """
    Render Screen 1. Populates st.session_state keys:
        article, question, options, gold_answer, quiz_ready
    """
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

        with st.spinner("Generating question and distractors…"):
            try:
                from src.inference import generate_question, get_distractors

                # Use RACE gold answer if loaded from sample, else pick most frequent word
                gold = st.session_state.get("gold_answer")
                gold_opts = st.session_state.get("options")

                if gold and gold_opts:
                    correct_text = gold_opts[gold]
                else:
                    # Fallback: pick a content word from the passage
                    import re
                    words = [w for w in re.sub(r"[^a-zA-Z ]", " ", art).split() if len(w) > 4]
                    correct_text = words[len(words) // 2] if words else "it"
                    gold = "A"

                question    = generate_question(art, correct_text, use_tfidf=use_tfidf)
                distractors = get_distractors(art, question, correct_text, use_tfidf=use_tfidf, n=3)

                # Pad distractors if fewer than 3 returned
                fallbacks = ["None of the above", "Cannot be determined", "All of the above"]
                while len(distractors) < 3:
                    distractors.append(fallbacks[len(distractors)])

                all_options = [correct_text] + distractors[:3]
                random.shuffle(all_options)
                correct_label = [lbl for lbl, txt in zip(["A", "B", "C", "D"], all_options)
                                 if txt == correct_text][0]

                st.session_state["question"]       = question
                st.session_state["options"]        = {lbl: txt for lbl, txt in zip(["A", "B", "C", "D"], all_options)}
                st.session_state["gold_answer"]    = correct_label
                st.session_state["quiz_ready"]     = True
                st.session_state["hint_level"]     = 0
                st.session_state["answer_checked"] = False
                st.success("Quiz generated! Switch to the **Quiz** tab.")
            except Exception as exc:
                st.error(f"Generation failed: {exc}")
