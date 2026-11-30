import sys
from pathlib import Path
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.results_loader import (  # noqa: E402
    metrics_path, model_label, summary,
)

try:
    st.set_page_config(page_title="Model Performance", layout="wide")
except Exception:
    pass


def waiting(what, hint):
    st.info(f"**{what}** is not available yet. {hint}")


def score_config(columns):
    config = {
        "Test images": st.column_config.NumberColumn("Test images", format="%d"),
        "Precision": st.column_config.ProgressColumn(
            "Precision", min_value=0.0, max_value=1.0, format="%.2f"),
        "Recall": st.column_config.ProgressColumn(
            "Recall", min_value=0.0, max_value=1.0, format="%.2f"),
        "F1": st.column_config.ProgressColumn(
            "F1", min_value=0.0, max_value=1.0, format="%.2f"),
    }
    return {k: v for k, v in config.items() if k in columns}


MAIN_FILE = metrics_path()
main = summary(MAIN_FILE, "test")
chosen_label = model_label(MAIN_FILE.stem)
split = main["label"]
split_word = f"{split} " if split else ""

st.title("Model Performance")
st.caption(f"Results of the chosen model ({chosen_label}).")

if main["error"]:
    st.error(main["error"])
elif main["data"] is None:
    st.warning(f"Metrics file not found: `docs/data_reports/{MAIN_FILE.name}`.")
elif main["accuracy"] is None or main["macro_f1"] is None:
    st.warning("The metrics file was found, but accuracy or macro F1 could not "
               "be read from it.")
    with st.expander("Show the file contents"):
        st.json(main["data"], expanded=1)

st.subheader(f"Headline Numbers ({split} Set)" if split else "Headline Numbers")
h1, h2, h3 = st.columns(3)
h1.metric(f"{split_word}Accuracy",
          f"{main['accuracy']:.1%}" if main["accuracy"] is not None else "—")
h2.metric(f"{split_word}Macro F1",
          f"{main['macro_f1']:.2f}" if main["macro_f1"] is not None else "—")
if main["total_images"] is not None:
    h3.metric("Images", f"{main['total_images']:,}")
elif main["epochs_total"] is not None:
    h3.metric("Epochs Trained", main["epochs_total"])
else:
    h3.metric("Epochs Trained", "—")

if split == "Validation":
    st.caption("These are validation scores, measured on images held out during "
               "training. The test set is kept for one final evaluation.")
elif split == "Test":
    st.caption("These numbers come from the test set: images the model never "
               "saw during training or tuning.")

st.subheader("Per-Class Results")
pc = main["per_class"]
if pc is not None:
    shown = pc.dropna(axis=1, how="all")
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(shown, column_config=score_config(shown.columns))
    with right:
        score_cols = [c for c in ["Precision", "Recall", "F1"] if c in shown.columns]
        st.bar_chart(shown[score_cols])
    if "F1" in shown.columns:
        weak = shown["F1"].idxmin()
        st.caption(f"Weakest class by F1: **{weak}** "
                   f"({shown['F1'].min():.2f}).")
else:
    waiting("The per-class table", "It needs per-class scores in the metrics file.")