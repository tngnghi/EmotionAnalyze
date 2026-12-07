counts=pd.DataFrame({"emotion":LABEL_NAMES,"count":Y["train"].sum(0)}).sort_values("count")
counts.to_csv(OUT/"training_label_counts.csv",index=False)
show_plot("label_counts",px.bar(counts,x="count",y="emotion",orientation="h",title="Training label frequency",height=700))
show_plot("labels_per_comment",px.histogram(x=Y["train"].sum(1),nbins=7,title="Labels per training comment",labels={"x":"Number of labels"}))
co=Y["train"].T@Y["train"]
show_plot("cooccurrence",px.imshow(co,x=LABEL_NAMES,y=LABEL_NAMES,title="Training co-occurrence counts (diagonal = label frequency)",height=700))
show_plot("comment_lengths",px.histogram(x=frames["train"].text.str.split().str.len(),nbins=35,
            title="Training comment lengths",labels={"x":"Word count"}))
# PASTE additional EDA here; analyze training data, not held-out test labels.
