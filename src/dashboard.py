import ipywidgets as widgets
model_picker=widgets.Dropdown(options=list(RUNS),description="Results:")
split_picker=widgets.Dropdown(options=["validation"]+(["test"] if FINAL_TEST else []),description="Split:")
inspect_button=widgets.Button(description="Inspect model")
inspect_out=widgets.Output()
def inspect(_):
    with inspect_out:
        inspect_out.clear_output(wait=True)
        name=model_picker.value; split=split_picker.value
        if split not in RUNS[name]["scores"]: print("No results for this split."); return
        table=per_label(name,split)
        display(table)
        px.bar(table.sort_values("f1"),x="f1",y="emotion",orientation="h",height=650,
               title=f"{MODE} | {name} | {split} per-label F1").show()
        display(errors(name,split))
inspect_button.on_click(inspect)

text_input=widgets.Textarea(value="I am happy for you, but nervous about tomorrow.",description="Comment:",layout=widgets.Layout(width="95%",height="85px"))
live_picker=widgets.Dropdown(options=list(LIVE),description="Live model:")
predict_button=widgets.Button(description="Classify comment",button_style="primary")
live_out=widgets.Output()
# Fixed axes permit comparisons across examples/models. Scores do not measure emotion intensity.
RADAR_LABELS=["joy","sadness","anger","fear","surprise","love"]
def classify(_):
    with live_out:
        live_out.clear_output(wait=True)
        if not text_input.value.strip(): print("Enter a comment."); return
        if live_picker.value not in LIVE: print("Train/load a model here first."); return
        name=live_picker.value; meta=RUNS[name]["meta"]
        start=time.perf_counter(); a=np.asarray(LIVE[name]([text_input.value]))
        assert a.shape==(1,28) and np.isfinite(a).all()
        v=a[0]; selected=[LABEL_NAMES[i] for i in np.flatnonzero(v>=meta["threshold"])]
        print("SYNTHETIC DEMO MODEL" if MODE=="DEMO" else "GoEmotions model")
        print("Predicted:",", ".join(selected) or "No labels passed the threshold")
        print("Threshold:",meta["threshold"],"| latency (seconds):",round(time.perf_counter()-start,4))
        score_label="Estimated probability (not calibrated)" if meta["kind"]=="probability" else "SVM decision score (not probability)"
        table=pd.DataFrame({"emotion":LABEL_NAMES,"score":v}).nlargest(8,"score").sort_values("score")
        px.bar(table,x="score",y="emotion",orientation="h",title=score_label).show()
        if meta["kind"]=="probability":
            ids=[LABEL_NAMES.index(e) for e in RADAR_LABELS]
            fig=go.Figure(go.Scatterpolar(r=list(v[ids])+[v[ids[0]]],theta=RADAR_LABELS+[RADAR_LABELS[0]],fill="toself"))
            fig.update_layout(title="Fixed six-emotion score view (not intensity)",polar={"radialaxis":{"range":[0,1]}},showlegend=False)
            fig.show()
predict_button.on_click(classify)
display(widgets.HTML("<h3>Model results and errors</h3>"),model_picker,split_picker,inspect_button,inspect_out,
        widgets.HTML("<h3>Classify a comment</h3>"),text_input,live_picker,predict_button,live_out)
print("After importing or registering more models, rerun this dashboard cell to refresh menus.")
