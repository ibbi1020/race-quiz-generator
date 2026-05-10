import streamlit as st
import numpy as np
import json
import pathlib


_PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent
_RESULTS_PATH = _PROJECT_ROOT / "models" / "eval_results.json"


def _load_eval_results():
    try:
        with open(_RESULTS_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def _draw_confusion_matrix(cm, title="Confusion Matrix"):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.5, 3))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Incorrect (0)", "Correct (1)"])
    ax.set_yticklabels(["Incorrect (0)", "Correct (1)"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


def render(use_tfidf: bool):
    st.header("Analytics Dashboard")

    results = _load_eval_results()

    # ---------- Model A metrics ----------
    st.subheader("Model A — Answer Verifier")
    if results:
        sup = results.get("supervised", {})
        col1, col2, col3, col4 = st.columns(4)
        ens = sup.get("ensemble", {})
        col1.metric("Ensemble Accuracy",  f"{ens.get('accuracy', 0):.1%}")
        col2.metric("Ensemble Macro-F1",  f"{ens.get('macro_f1', 0):.4f}")
        col3.metric("Exact Match",        f"{ens.get('exact_match', 0):.1%}")
        col4.metric("LR Macro-F1",        f"{sup.get('lr', {}).get('macro_f1', 0):.4f}")

        with st.expander("Per-model breakdown"):
            for name in ["lr", "svm", "nb", "ensemble"]:
                m = sup.get(name, {})
                if not m:
                    continue
                st.markdown(f"**{name.upper()}**  "
                            f"acc={m.get('accuracy', 0):.4f}  "
                            f"F1={m.get('macro_f1', 0):.4f}  "
                            f"P={m.get('precision', 0):.4f}  "
                            f"R={m.get('recall', 0):.4f}")

        # Confusion matrix for ensemble
        cm_data = sup.get("ensemble", {}).get("confusion_matrix")
        if cm_data:
            fig = _draw_confusion_matrix(np.array(cm_data), title="Ensemble Confusion Matrix")
            st.pyplot(fig)
    else:
        st.warning("No evaluation results found. Run `python3 -m src.evaluate` first.")

    # ---------- Unsupervised / semi-supervised ----------
    st.subheader("Comparison: Unsupervised vs. Supervised")
    if results:
        unsup = results.get("unsupervised", {})
        sup   = results.get("supervised", {})

        import pandas as pd
        rows = [
            {"Method": "K-Means (k=4)",              "Metric": "Purity",     "Score": unsup.get("kmeans_purity", "N/A")},
            {"Method": "K-Means (k=4)",              "Metric": "Silhouette", "Score": unsup.get("silhouette", "N/A")},
            {"Method": "Label Prop. (5% labels)",    "Metric": "Macro-F1",   "Score": unsup.get("label_propagation_f1", "N/A")},
            {"Method": "Logistic Regression (sup.)", "Metric": "Macro-F1",   "Score": sup.get("lr", {}).get("macro_f1", "N/A")},
            {"Method": "SVM (sup.)",                 "Metric": "Macro-F1",   "Score": sup.get("svm", {}).get("macro_f1", "N/A")},
            {"Method": "Ensemble LR+SVM+NB",         "Metric": "Exact Match","Score": sup.get("ensemble", {}).get("exact_match", "N/A")},
        ]
        df_cmp = pd.DataFrame(rows)
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)

    # ---------- Model B metrics ----------
    st.subheader("Model B — Distractor & Hint Generator")
    if results:
        b = results.get("model_b", {})
        if b:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Distractor Precision", f"{b.get('distractor_precision', 0):.4f}")
            c2.metric("Distractor Recall",    f"{b.get('distractor_recall', 0):.4f}")
            c3.metric("Distractor F1",        f"{b.get('distractor_f1', 0):.4f}")
            c4.metric("Distractor Accuracy",  f"{b.get('distractor_accuracy', 0):.4f}")
            c5.metric("Hint R²",              f"{b.get('hint_r2', 0):.4f}")
        else:
            st.info("Model B results not available yet.")

    # ---------- Session log ----------
    st.subheader("Session Log")
    log = st.session_state.get("session_log", [])
    if log:
        import pandas as pd
        df_log = pd.DataFrame(log)
        df_log["user_correct"] = df_log["user_correct"].map({True: "✓", False: "✗"})
        st.dataframe(df_log, use_container_width=True, hide_index=True)

        csv_data = df_log.to_csv(index=False).encode()
        st.download_button(
            label="Export Session Log to CSV",
            data=csv_data,
            file_name="session_log.csv",
            mime="text/csv",
        )
        session_acc = sum(1 for r in log if r.get("user_correct") is True) / len(log)
        col_a, col_b = st.columns(2)
        col_a.metric("Session Accuracy", f"{session_acc:.1%}")
        latencies = [r["latency_ms"] for r in log if "latency_ms" in r]
        if latencies:
            col_b.metric("Avg Inference Latency", f"{np.mean(latencies):.0f} ms")
    else:
        st.info("No questions answered yet this session.")
