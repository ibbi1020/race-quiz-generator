"""
RACE Reading Comprehension & Quiz Generation System
Streamlit entry point — run: streamlit run ui/app.py
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import streamlit as st
import json

_PROJECT_ROOT = pathlib.Path(__file__).parent.parent
_RESULTS_PATH = _PROJECT_ROOT / "models" / "eval_results.json"

st.set_page_config(
    page_title="RACE Quiz Generator",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _preload_vectorizers():
    """Load both vectorizers at startup so tab switching is instant."""
    import joblib
    ohe   = joblib.load(str(_PROJECT_ROOT / "vectorizers" / "ohe_vectorizer.pkl"))
    tfidf = joblib.load(str(_PROJECT_ROOT / "vectorizers" / "tfidf_vectorizer.pkl"))
    return ohe, tfidf


def _sidebar():
    with st.sidebar:
        st.title("RACE Quiz Generator")
        st.caption("AL2002 AI — Final Project")
        st.markdown("---")

        use_tfidf = st.checkbox(
            "Use TF-IDF Features",
            value=False,
            help="Toggle between One-Hot Encoding (default) and TF-IDF at inference time.",
        )

        st.markdown("---")
        st.subheader("Model Performance")
        try:
            with open(_RESULTS_PATH) as f:
                results = json.load(f)
            sup = results.get("supervised", {})
            ens = sup.get("ensemble", {})
            st.metric("Ensemble Accuracy", f"{ens.get('accuracy', 0):.1%}")
            st.metric("Ensemble Macro-F1", f"{ens.get('macro_f1', 0):.4f}")
            st.metric("Exact Match",       f"{ens.get('exact_match', 0):.1%}")
        except FileNotFoundError:
            st.info("Run `python3 -m src.evaluate` to see metrics.")

        st.markdown("---")
        st.caption("Feature set: " + ("TF-IDF" if use_tfidf else "OHE (binary CountVectorizer)"))

    return use_tfidf


def main():
    # Ensure session state defaults
    defaults = {
        "article": "",
        "question": "",
        "options": {},
        "gold_answer": None,
        "quiz_ready": False,
        "hint_level": 0,
        "hints": [],
        "hints_for": "",
        "answer_checked": False,
        "session_log": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    try:
        _preload_vectorizers()
    except Exception:
        pass  # vectorizers not yet created — handled per-component

    use_tfidf = _sidebar()

    from ui.components import article_input, quiz_view, hint_panel, analytics

    tab1, tab2, tab3, tab4 = st.tabs(["Article Input", "Quiz", "Hints", "Analytics"])

    with tab1:
        article_input.render(use_tfidf)

    with tab2:
        quiz_view.render(use_tfidf)

    with tab3:
        hint_panel.render(use_tfidf)

    with tab4:
        analytics.render(use_tfidf)


if __name__ == "__main__":
    main()
