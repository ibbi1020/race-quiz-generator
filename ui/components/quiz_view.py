import streamlit as st


def render(use_tfidf: bool):
    st.header("Quiz")

    if not st.session_state.get("quiz_ready"):
        st.info("No quiz loaded yet. Go to the **Article Input** tab and click **Generate Quiz**.")
        return

    article  = st.session_state.get("article", "")
    question = st.session_state.get("question", "")
    options  = st.session_state.get("options", {})
    gold     = st.session_state.get("gold_answer")

    with st.expander("Reading Passage", expanded=False):
        st.write(article)

    st.subheader(question)

    option_labels = sorted(options.keys())
    radio_choices = [f"{lbl}: {options[lbl]}" for lbl in option_labels]
    user_choice = st.radio("Choose your answer:", radio_choices, key="user_answer_radio")
    user_label  = user_choice.split(":")[0].strip() if user_choice else None

    if st.button("Check Answer", type="primary"):
        if not user_label:
            st.warning("Please select an option first.")
            return

        with st.spinner("Verifying…"):
            try:
                import time
                from src.inference import verify_answer
                t0 = time.perf_counter()
                result = verify_answer(article, question, options,
                                       gold_answer=gold, use_tfidf=use_tfidf)
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            except Exception as exc:
                st.error(f"Inference error: {exc}")
                return

        predicted = result["predicted"]
        probs     = result["probabilities"]

        # Log this attempt to session
        log = st.session_state.setdefault("session_log", [])
        log.append({
            "question":     question,
            "selected":     user_label,
            "predicted":    predicted,
            "correct":      gold,
            "user_correct": user_label == gold,
            "latency_ms":   latency_ms,
        })
        st.session_state["answer_checked"] = True

        if user_label == gold:
            st.success(f"Correct! The answer is **{gold}: {options.get(gold, '')}**")
        else:
            st.error(
                f"Incorrect. You selected **{user_label}**, "
                f"but the correct answer is **{gold}: {options.get(gold, '')}**."
            )
            st.caption(f"Model predicted: **{predicted}** with confidence "
                       f"{probs.get(predicted, 0):.1%}")

        # Show probability breakdown
        with st.expander("Model confidence per option"):
            for lbl in option_labels:
                prob = probs.get(lbl, 0.0)
                st.write(f"**{lbl}** — {options[lbl][:60]}…  `{prob:.1%}`")
                st.progress(min(prob, 1.0))
