import ipywidgets as widgets

RADAR_LABELS = ["joy", "sadness", "anger", "fear", "surprise", "love"]


def _summary_html():
    ranked = []
    for name, r in RUNS.items():
        m = r["meta"]["metrics"].get("validation", {})
        ranked.append((m.get("macro_f1", float("nan")), name))
    ranked.sort(reverse=True)
    parts = [
        f"<b>Mode:</b> {MODE}",
        f"<b>Data signature:</b> <code>{DATA_SIGNATURE[:12]}...</code>",
        f"<b>Registered models:</b> {len(RUNS)}",
        f"<b>Live models:</b> {len(LIVE)}",
    ]
    if ranked and np.isfinite(ranked[0][0]):
        parts.append(f"<b>Best validation macro-F1:</b> {ranked[0][1]} ({ranked[0][0]:.4f})")
    if MODE == "DEMO":
        parts.append("<b style='color:#b00020'>Synthetic DEMO data: integration check only, not project results.</b>")
    return "<div style='line-height:1.7'>" + "<br>".join(parts) + "</div>"


overview_out = widgets.Output()


def refresh_overview(_=None):
    with overview_out:
        overview_out.clear_output(wait=True)
        display(widgets.HTML(_summary_html()))
        table = comparison_table()
        if len(table):
            display(table.sort_values(["split", "macro_f1"], ascending=[True, False]).reset_index(drop=True))
        else:
            print("No model results yet. Train here or import a teammate result ZIP.")


model_picker = widgets.Dropdown(options=sorted(RUNS), description="Results:")
split_picker = widgets.Dropdown(options=["validation"] + (["test"] if FINAL_TEST else []), description="Split:")
error_limit = widgets.IntSlider(value=15, min=5, max=50, step=5, description="Errors:")
inspect_button = widgets.Button(description="Inspect model")
inspect_out = widgets.Output()


def inspect(_):
    with inspect_out:
        inspect_out.clear_output(wait=True)
        name = model_picker.value
        if not name or name not in RUNS:
            print("No model selected. Register or import a model first.")
            return
        split = split_picker.value
        r = RUNS[name]
        if split not in r["scores"]:
            print(f"No {split} scores for {name}.")
            return
        meta = r["meta"]
        m = meta["metrics"].get(split, {})
        display(widgets.HTML(
            f"<b>{name}</b><br>"
            f"split={split} | threshold={meta['threshold']} | kind={meta['kind']} | "
            f"author={meta.get('author', '?')}<br>"
            f"macro-F1={m.get('macro_f1', float('nan')):.4f} | "
            f"micro-F1={m.get('micro_f1', float('nan')):.4f} | "
            f"exact-match={m.get('exact_match', float('nan')):.4f}"))
        table = per_label(name, split).sort_values("f1")
        display(table.reset_index(drop=True))
        show_plot(f"dashboard_{name}_{split}_per_label",
                  px.bar(table, x="f1", y="emotion", orientation="h", height=650,
                         title=f"{MODE} | {name} | {split} per-label F1"))
        display(widgets.HTML("<b>Misclassified examples</b>"))
        display(errors(name, split, limit=error_limit.value))


inspect_button.on_click(inspect)

text_input = widgets.Textarea(
    value="I am happy for you, but nervous about tomorrow.",
    description="Comment:",
    layout=widgets.Layout(width="95%", height="85px"))
live_picker = widgets.Dropdown(options=sorted(LIVE), description="Live model:")
top_k = widgets.IntSlider(value=8, min=3, max=10, step=1, description="Top scores:")
predict_button = widgets.Button(description="Classify comment", button_style="primary")
live_out = widgets.Output()


def classify(_):
    with live_out:
        live_out.clear_output(wait=True)
        text = text_input.value.strip()
        if not text:
            print("Enter a comment.")
            return
        name = live_picker.value
        if not name or name not in LIVE:
            print("No live model selected. Train or load a trusted *_live.joblib first.")
            return
        if name not in RUNS:
            print("Load the matching result ZIP before its live model.")
            return
        meta = RUNS[name]["meta"]
        start = time.perf_counter()
        a = np.asarray(LIVE[name]([text]))
        assert a.shape == (1, len(LABEL_NAMES)) and np.isfinite(a).all()
        v = a[0]
        selected = [LABEL_NAMES[i] for i in np.flatnonzero(v >= meta["threshold"])]
        print("SYNTHETIC DEMO MODEL" if MODE == "DEMO" else "GoEmotions model")
        print("Predicted:", ", ".join(selected) or "No labels passed the threshold")
        print("Threshold:", meta["threshold"], "| latency (seconds):", round(time.perf_counter() - start, 4))
        score_label = ("Estimated probability (not calibrated)" if meta["kind"] == "probability"
                       else "SVM decision score (not probability)")
        table = pd.DataFrame({"emotion": LABEL_NAMES, "score": v}).nlargest(top_k.value, "score").sort_values("score")
        show_plot("dashboard_live_scores",
                  px.bar(table, x="score", y="emotion", orientation="h", title=score_label))
        if meta["kind"] == "probability":
            ids = [LABEL_NAMES.index(e) for e in RADAR_LABELS]
            fig = go.Figure(go.Scatterpolar(
                r=list(v[ids]) + [v[ids[0]]],
                theta=RADAR_LABELS + [RADAR_LABELS[0]],
                fill="toself"))
            fig.update_layout(title="Fixed six-emotion score view (not intensity)",
                              polar={"radialaxis": {"range": [0, 1]}}, showlegend=False)
            fig.show()


predict_button.on_click(classify)

refresh_button = widgets.Button(description="Refresh menus")


def refresh_menus(_=None):
    model_picker.options = sorted(RUNS)
    live_picker.options = sorted(LIVE)
    split_picker.options = ["validation"] + (["test"] if FINAL_TEST else [])
    refresh_overview()


refresh_button.on_click(refresh_menus)

display(widgets.HTML("<h2>Emotion analysis dashboard</h2>"), refresh_button, overview_out,
        widgets.HTML("<h3>Model results and errors</h3>"),
        model_picker, split_picker, error_limit, inspect_button, inspect_out,
        widgets.HTML("<h3>Classify a comment</h3>"),
        text_input, live_picker, top_k, predict_button, live_out)

refresh_overview()
print("Dashboard ready. Use Refresh menus after importing or training more models.")
