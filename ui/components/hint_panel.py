"""Screen 3 — Hint Panel: progressive reveal of 3 hints, then answer."""
import streamlit as st


def render(use_tfidf: bool):
    st.header("Hints")

    if not st.session_state.get("quiz_ready"):
        st.info("No quiz loaded yet. Go to the **Article Input** tab and click **Generate Quiz**.")
        return

    article  = st.session_state.get("article", "")
    question = st.session_state.get("question", "")
    options  = st.session_state.get("options", {})
    gold     = st.session_state.get("gold_answer")

    # Load hints once and cache in session state
    if "hints" not in st.session_state or st.session_state.get("hints_for") != question:
        with st.spinner("Generating hints…"):
            try:
                from src.inference import get_hints
                hints = get_hints(article, question, use_tfidf=use_tfidf, n=3)
                while len(hints) < 3:
                    hints.append("Re-read the passage carefully.")
                st.session_state["hints"] = hints
                st.session_state["hints_for"] = question
            except Exception as exc:
                st.error(f"Hint generation failed: {exc}")
                return

    hints      = st.session_state["hints"]
    hint_level = st.session_state.get("hint_level", 0)

    st.subheader(question)
    st.markdown("---")

    for i in range(min(hint_level, 3)):
        st.info(f"**Hint {i + 1}:** {hints[i]}")

    if hint_level < 3:
        if st.button(f"Show Hint {hint_level + 1}", key=f"hint_btn_{hint_level}"):
            st.session_state["hint_level"] = hint_level + 1
            st.rerun()
    else:
        st.caption("All hints shown.")
        if st.button("Reveal Answer", type="primary"):
            gold_text = options.get(gold, "")
            st.success(f"The correct answer is **{gold}: {gold_text}**")
