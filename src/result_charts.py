import pandas as pd
import plotly.express as px

run_full_evaluation("validation")
for name,hist in HISTORIES.items():
    show_plot(name+"_loss",px.line(pd.DataFrame(hist),x="epoch",y=["train_loss","validation_loss"],title=name+" learning progress"))
