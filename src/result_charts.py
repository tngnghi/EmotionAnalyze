from evaluation import run_full_evaluation
import pandas as pd
import plotly.express as px
from plotting import show_plot
from shared_setup import HISTORIES


run_full_evaluation("validation")
for name,hist in HISTORIES.items():
    show_plot(name+"_loss",px.line(pd.DataFrame(hist),x="epoch",y=["train_loss","validation_loss"],title=name+" learning progress"))
