# Training-frequency baseline; no model fitting.
most_common=int(Y["train"].sum(axis=0).argmax())
def baseline_predict(texts):
    a=np.zeros((len(texts),28)); a[:,most_common]=1; return a
register_model("constant_baseline",val_scores=baseline_predict(frames["validation"].text),
 val_ids=frames["validation"].id.tolist(),label_names=LABEL_NAMES,kind="probability",
 predict_texts=baseline_predict,tune_threshold=False,
 test_scores=baseline_predict(frames["test"].text) if FINAL_TEST else None,
 test_ids=frames["test"].id.tolist() if FINAL_TEST else None)
