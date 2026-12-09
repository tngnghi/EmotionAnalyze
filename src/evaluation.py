import numpy as np
import pandas as pd 
import plotly.express as px
import plotly.graph_objects as go
import IPython.display as display
from sklearn.metrics import (precision_recall_fscore_support, multilabel_confusion_matrix)
from data import LABEL_NAMES, frames, Y
from plotting import show_plot
from shared_setup import MODE, RUNS, OUT
from registration import metric_row
FINAL_TEST = False

def comparison_table():
    return pd.DataFrame([{"model":name,"split":s,"threshold":r["meta"]["threshold"],
                          "train_seconds":r["meta"].get("train_seconds"),**m}
                         for name,r in RUNS.items() for s,m in r["meta"]["metrics"].items()])

def per_label(name,split="validation"):
    r=RUNS[name]; pred=r["scores"][split]>=r["meta"]["threshold"]
    p,rec,f,support=precision_recall_fscore_support(Y[split],pred,average=None,zero_division=0)
    return pd.DataFrame({"emotion":LABEL_NAMES,"precision":p,"recall":rec,"f1":f,"support":support})

def errors(name,split="validation",limit=15):
    r=RUNS[name]; pred=r["scores"][split]>=r["meta"]["threshold"]
    wrong=np.where(np.any(pred!=Y[split],axis=1))[0][:limit]
    decode=lambda row:", ".join(np.array(LABEL_NAMES)[np.asarray(row,dtype=bool)]) or "(none)"
    return pd.DataFrame([{"id":frames[split].iloc[i].id,"text":frames[split].iloc[i].text,
                          "actual":decode(Y[split][i]),"predicted":decode(pred[i])} for i in wrong])

def plot_results(split="validation"):
    table=comparison_table(); display(table)
    subset=table[table.split==split]
    if not len(subset): print("No results for",split); return
    show_plot("comparison_"+split,px.bar(subset.melt(id_vars=["model"],value_vars=["macro_f1","micro_f1"]),
         x="model",y="value",color="variable",barmode="group",title=f"{split} F1 (validation scores used for selection)" if split=="validation" else "Held-out test F1"))
    for name,r in RUNS.items():
        if split in r["scores"]:
            per_label(name,split).to_csv(OUT/(name+"_"+split+"_per_label.csv"),index=False)
    table.to_csv(OUT/"comparison.csv",index=False)

def get_predictions(name, split="validation"):
    r = RUNS[name]
    return r["scores"][split] >= r["meta"]["threshold"]

def confusion_stats(name, split="validation"):
    pred = get_predictions(name, split)
    matrices = multilabel_confusion_matrix(Y[split], pred)
    results = []
    for emotion, matrix in zip(LABEL_NAMES, matrices):
        tn, fp, fn, tp = matrix.ravel()
        results.append({
            "emotion": emotion,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "support": tp + fn,
            "total_errors": fp + fn,
            "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
            "false_negative_rate": fn / (fn + tp) if fn + tp else np.nan
        })
    return pd.DataFrame(results)

def plot_emotion_errors(name, split="validation"):
    df = confusion_stats(name, split)
    fig = px.bar(df,  x="emotion",  y=["FP", "FN"], barmode="group", title=f"{name}: Emotion Errors ({split})")
    fig.update_layout(xaxis_title="Emotion", yaxis_title="Number of Errors", xaxis_tickangle=-45)
    show_plot(f"{name}_{split}_emotion_errors", fig)

def plot_confusion_matrix(name, emotion, split="validation"):
    pred = get_predictions(name, split)
    matrices = multilabel_confusion_matrix(Y[split], pred)
    index = LABEL_NAMES.index(emotion)
    matrix = matrices[index]
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["Absent", "Present"],
            y=["Absent", "Present"],
            text=matrix,
            texttemplate="%{text}",
            colorscale="Blues"
        )
    )
    fig.update_layout(title=f"{name}: {emotion} ({split})", xaxis_title="Predicted", yaxis_title="Actual")
    fig.update_yaxes(autorange="reversed")
    show_plot(f"{name}_{split}_{emotion}_confusion", fig)


def detailed_errors(name, split="validation", limit=None):
    pred = get_predictions(name, split)
    actual = np.asarray(Y[split], dtype=bool)
    labels = np.array(LABEL_NAMES)
    wrong = np.where(np.any(pred != actual, axis=1))[0]
    results = []
    for i in wrong:
        fp = pred[i] & ~actual[i]
        fn = actual[i] & ~pred[i]
        results.append({
            "id": frames[split].iloc[i].id,
            "text": frames[split].iloc[i].text,
            "actual": ", ".join(labels[actual[i]]) or "(none)",
            "predicted": ", ".join(labels[pred[i]]) or "(none)",
            "false_positives": ", ".join(labels[fp]),
            "false_negatives": ", ".join(labels[fn]),
            "num_fp": int(fp.sum()),
            "num_fn": int(fn.sum()),
            "num_errors": int(fp.sum() + fn.sum())
        })
    df = pd.DataFrame(results, columns=[
        "id",
        "text",
        "actual",
        "predicted",
        "false_positives",
        "false_negatives",
        "num_fp",
        "num_fn",
        "num_errors"
    ])
    df = df.sort_values("num_errors", ascending=False)
    return df.head(limit) if limit is not None else df


def emotion_comparison(split="validation"):
    results = {}
    for name, r in RUNS.items():
        if split not in r["scores"]:
            continue
        df = per_label(name, split)
        results[name] = df.set_index("emotion")["f1"]
    return pd.DataFrame(results).reindex(LABEL_NAMES)


# Find comments that multiple models classify incorrectly.
def shared_errors(split="validation", limit=None):
    actual = Y[split]
    results = {}
    for name, r in RUNS.items():
        if split not in r["scores"]:
            continue
        pred = get_predictions(name, split)
        results[name] = np.any(pred != actual, axis=1)
    if len(results) < 2:
        print("At least two model runs are required.")
        return pd.DataFrame()
    df = pd.DataFrame(results)
    df["models_wrong"] = df.sum(axis=1)
    df["id"] = frames[split]["id"].to_numpy()
    df["text"] = frames[split]["text"].to_numpy()
    labels = np.array(LABEL_NAMES)
    df["actual"] = [
        ", ".join(labels[row.astype(bool)])
        for row in actual
    ]
    df = df[df["models_wrong"] >= 2]
    df = df.sort_values("models_wrong", ascending=False)
    return df.head(limit) if limit is not None else df


def label_count_analysis(name, split="validation"):
    actual = Y[split]
    pred = get_predictions(name, split)
    label_counts = actual.sum(axis=1)
    groups = {
        "Single Label": label_counts == 1,
        "Multiple Labels": label_counts > 1
    }
    results = []
    for group, mask in groups.items():
        if not np.any(mask):
            continue
        results.append({
            "model": name,
            "group": group,
            "samples": int(mask.sum()),
            **metric_row(actual[mask], pred[mask])
        })
    return pd.DataFrame(results)

def plot_emotion_heatmap(split="validation"):
    df = emotion_comparison(split)
    if df.empty:
        print("No results for", split)
        return
    fig = go.Figure(
        go.Heatmap(
            z=df.to_numpy(),
            x=df.columns.tolist(),
            y=df.index.tolist(),
            text=df.round(2).to_numpy(),
            texttemplate="%{text}",
            colorscale="Viridis",
            zmin=0,
            zmax=1
        )
    )
    fig.update_layout(
        title=f"Per-Emotion F1 Comparison ({split})",
        xaxis_title="Model",
        yaxis_title="Emotion",
        height=900
    )
    fig.update_yaxes(autorange="reversed")
    show_plot(f"emotion_heatmap_{split}", fig)

def plot_threshold_analysis(name):
    meta = RUNS[name]["meta"]
    df = pd.DataFrame(meta["threshold_validation"])
    if len(df) <= 1:
        return
    fig = px.line(
        df,
        x="threshold",
        y=["macro_f1", "micro_f1"],
        markers=True,
        title=f"{name}: Validation Threshold Analysis"
    )
    fig.add_vline(
        x=meta["threshold"],
        line_dash="dash",
        annotation_text="Selected Threshold"
    )
    show_plot(f"{name}_threshold_analysis", fig)



def run_full_evaluation(split="validation"):
    if split == "test" and not FINAL_TEST:
        raise ValueError(
            "Enable FINAL_TEST only after settings are frozen."
        )
    names = [
        name for name, r in RUNS.items()
        if split in r["scores"]
    ]
    if not names:
        print("No registered models for", split)
        return
    # Refresh metrics for runs registered before metric_row was expanded.
    for name in names:
        RUNS[name]["meta"]["metrics"][split] = metric_row(
            Y[split], get_predictions(name, split)
        )
    print(f"Running evaluation: {split}")
    print(f"Mode: {MODE}")
    print(f"Models: {len(names)}")
    if MODE == "DEMO":
        print("SYNTHETIC DEMO - NOT PROJECT RESULTS")
    # Overall model comparison.
    plot_results(split)
    # Per-emotion comparison.
    plot_emotion_heatmap(split)
    emotion_comparison(split).to_csv(
        OUT / f"emotion_comparison_{split}.csv"
    )
    # Evaluate each model individually.
    for name in names:
        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)
        stats = confusion_stats(name, split)
        error_df = detailed_errors(name, split)
        count_df = label_count_analysis(name, split)
        print("Per-emotion performance:")
        display(per_label(name, split))
        print("Confusion statistics:")
        display(stats)
        print("Largest classification errors:")
        display(error_df.head(10))
        print("Single vs. multiple label performance:")
        display(count_df)
        plot_emotion_errors(name, split)
        # Export evaluation results.
        stats.to_csv(
            OUT / f"{name}_{split}_confusion_stats.csv",
            index=False
        )
        error_df.to_csv(
            OUT / f"{name}_{split}_errors.csv",
            index=False
        )
        count_df.to_csv(
            OUT / f"{name}_{split}_label_counts.csv",
            index=False
        )
        if split == "validation":
            plot_threshold_analysis(name)
    # Analyze errors shared across models.
    if len(names) >= 2:
        shared = shared_errors(split)
        print("Shared model failures:")
        display(shared.head(15))
        shared.to_csv(
            OUT / f"shared_errors_{split}.csv",
            index=False
        )
    print("Evaluation complete.")
    print("Results saved to:", OUT)