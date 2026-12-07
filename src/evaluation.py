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
