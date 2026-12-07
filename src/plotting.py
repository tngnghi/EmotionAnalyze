import plotly.express as px
import plotly.graph_objects as go
try:
    from google.colab import output
    output.enable_custom_widget_manager()
except ImportError:
    pass
FIGURES={}
def show_plot(key,fig):
    if MODE=="DEMO": fig.add_annotation(text="SYNTHETIC DEMO — NOT PROJECT RESULTS",xref="paper",yref="paper",x=0,y=1.15,showarrow=False)
    FIGURES[key]=fig
    fig.write_html(str(OUT/(key+".html")),include_plotlyjs=True)
    fig.show()
