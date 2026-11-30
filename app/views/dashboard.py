import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.results_loader import (  
    HISTORY_FILE, MODEL_NAME, comparison_table, find_figure, load_prediction_history,
    metrics_path, model_label, pretty, summary,
)

try:
    st.set_page_config(page_title="Dashboard", layout="wide")
except Exception:
    pass  

main = summary(metrics_path(), "test")
chosen_label = model_label(metrics_path().stem)

# Validation results come from the same metrics file ("val" key).
try:
    val = summary(metrics_path(), "val")
except Exception as exc:  # keep the page alive if the val split can't be read
    val = {"error": str(exc), "accuracy": None, "macro_f1": None,
           "total_images": None, "per_class": None, "data": None,
           "label": "Validation"}


st.title("Road Surface Condition Dashboard")
st.caption("Overview of the model and of the images classified so far.")

if main["error"]:
    st.error(main["error"])


split = main["label"]                     
split_word = f"{split} " if split else ""
pc = main["per_class"]
shown = pc.dropna(axis=1, how="all") if pc is not None else None

vpc = val.get("per_class")
vshown = vpc.dropna(axis=1, how="all") if vpc is not None else None

with st.container(border=True):
    title = f"#### Model Results ({split} Set) · {chosen_label}" if split \
        else f"#### Model Results · {chosen_label}"
    st.markdown(title)
    c1, c2, c3, c4, c5 = st.columns(5)
    best = weak = None
    if shown is not None and "F1" in shown.columns and shown["F1"].notna().any():
        best, weak = shown["F1"].idxmax(), shown["F1"].idxmin()

    c1.metric(f"{split_word}Accuracy",
              f"{main['accuracy']:.1%}" if main["accuracy"] is not None else "—")
    c2.metric(f"{split_word}Macro F1",
              f"{main['macro_f1']:.2f}" if main["macro_f1"] is not None else "—")
    if main["total_images"] is not None:
        c3.metric("Images", f"{main['total_images']:,}")
    else:
        c3.metric("Epochs Trained",
                  main["epochs_total"] if main["epochs_total"] is not None else "—")
    c4.metric("Best Class (F1)", best.title() if best else "—")
    c5.metric("Weakest Class (F1)", weak.title() if weak else "—")
    if main["data"] is None:
        st.caption(f"No results yet. These fill in once "
                   f"`docs/data_reports/{metrics_path().name}` is available.")
    elif split == "Validation":
        st.caption("Validation scores. The test set is kept for one final evaluation.")

    # ---- Validation row ----
    st.markdown("**Validation Set**")
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Validation Accuracy",
              f"{val['accuracy']:.1%}" if val.get("accuracy") is not None else "—")
    v2.metric("Validation Macro F1",
              f"{val['macro_f1']:.2f}" if val.get("macro_f1") is not None else "—")
    v3.metric("Validation Images",
              f"{val['total_images']:,}" if val.get("total_images") is not None else "—")
    if val.get("accuracy") is not None and main["accuracy"] is not None:
        v4.metric("Validation − Test Gap",
                  f"{(val['accuracy'] - main['accuracy']) * 100:+.1f} pts")
    else:
        v4.metric("Validation − Test Gap", "—")
    if val.get("data") is None:
        st.caption("No validation results found in the metrics file.")
    else:
        st.caption("Validation was used to pick the best training epoch, so it reads "
                   "slightly higher than test. Test accuracy is the final, "
                   "unbiased result.")

st.subheader("Per-Class Scores")
if shown is not None:
    score_cols = [c for c in ["Precision", "Recall", "F1"] if c in shown.columns]
    config = {
        "Test images": st.column_config.NumberColumn("Images", format="%d"),
        "Precision": st.column_config.ProgressColumn(
            "Precision", min_value=0.0, max_value=1.0, format="%.2f"),
        "Recall": st.column_config.ProgressColumn(
            "Recall", min_value=0.0, max_value=1.0, format="%.2f"),
        "F1": st.column_config.ProgressColumn(
            "F1", min_value=0.0, max_value=1.0, format="%.2f"),
    }
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.markdown("**Scores per class (test)**")
            st.bar_chart(shown[score_cols])
    with right:
        with st.container(border=True):
            st.markdown("**Table (test)**")
            st.dataframe(shown, column_config={k: v for k, v in config.items()
                                               if k in shown.columns})
else:
    st.info("Per-class scores are not available yet.")

# ---- Validation vs Test per class ----
if shown is not None and vshown is not None:
    common = [c for c in ["Precision", "Recall", "F1"]
              if c in shown.columns and c in vshown.columns]
    if common:
        st.subheader("Validation vs Test (per class)")
        with st.container(border=True):
            metric_name = st.radio("Metric", common, horizontal=True,
                                   index=common.index("F1") if "F1" in common else 0)
            both = pd.concat({"Validation": vshown[metric_name],
                              "Test": shown[metric_name]}, axis=1)
            vl, vr = st.columns([3, 2])
            with vl:
                st.bar_chart(both)
            with vr:
                st.dataframe(both, column_config={
                    "Validation": st.column_config.ProgressColumn(
                        "Validation", min_value=0.0, max_value=1.0, format="%.2f"),
                    "Test": st.column_config.ProgressColumn(
                        "Test", min_value=0.0, max_value=1.0, format="%.2f"),
                })

st.subheader("Model Figures")
f1, f2 = st.columns(2)
with f1:
    with st.container(border=True):
        vcm_path = find_figure(f"{MODEL_NAME}_val_confusion*.png", "*val_confusion*.png")
        st.markdown("**Confusion matrix (validation)**")
        if vcm_path:
            st.image(str(vcm_path))
        else:
            st.info("Validation confusion matrix not found in `docs/figures/`.")
with f2:
    with st.container(border=True):
        cm_path = find_figure(f"{MODEL_NAME}_test_confusion*.png", "*test_confusion*.png")
        st.markdown("**Confusion matrix (test)**")
        if cm_path:
            st.image(str(cm_path))
        else:
            st.info("Confusion matrix not found in `docs/figures/`.")

with st.container(border=True):
    curves = find_figure(f"{MODEL_NAME}*curve*.png", f"{MODEL_NAME}*history*.png")
    st.markdown("**Learning curves**")
    if curves:
        st.image(str(curves))
    else:
        st.info("Learning curves not found in `docs/figures/`.")

comp = comparison_table()
if comp is not None:
    st.subheader("Model Comparison")
    with st.container(border=True):
        st.dataframe(comp, column_config={
            "Accuracy": st.column_config.ProgressColumn(
                "Accuracy", min_value=0.0, max_value=1.0, format="%.2f"),
            "Macro F1": st.column_config.ProgressColumn(
                "Macro F1", min_value=0.0, max_value=1.0, format="%.2f"),
        })


st.subheader("Prediction History")

import json

from pathlib import Path

history_file = Path(__file__).resolve().parent / "history.json"

with st.container(border=True):
    if not history_file.exists():
        st.metric("Total Predictions", 0)
        st.metric("Classes Seen", 0)
        st.info("No prediction history found.")

    else:
        try:
            with open(history_file, "r", encoding="utf-8") as file:
                records = json.load(file)

            if isinstance(records, dict):
                records = records.get(
                    "history",
                    records.get("predictions", records.get("data", []))
                )

            history = pd.DataFrame(records)

            st.metric("Total Predictions", len(history))

            if "labels" in history.columns:
                classes = []

                for labels in history["labels"]:
                    if isinstance(labels, list):
                        classes.extend(labels)
                    elif isinstance(labels, str) and labels.strip():
                        classes.append(labels.strip())

            else:
                class_column = next(
                    (col for col in [
                        "predicted_class",
                        "predicted_label",
                        "prediction",
                        "label",
                        "class"
                    ] if col in history.columns),
                    None
                )

                classes = (
                    history[class_column].dropna().astype(str).tolist()
                    if class_column else []
                )

            classes = [
                c.strip() for c in classes
                if c.strip() and c.strip().lower() != "not recognized"
            ]

            counts = pd.Series(classes).value_counts()

            st.metric("Classes Seen", len(counts))

            if not counts.empty:
                st.markdown("**Predictions per class**")
                st.bar_chart(counts)
            else:
                st.info("No recognized classes recorded yet.")

        except Exception as e:
            st.error(f"Error loading prediction history: {e}")
