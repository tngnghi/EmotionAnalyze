from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss
import numpy as np
from data import LABEL_NAMES, frames, Y, DATA_SIGNATURE
from shared_setup import RUNS, RUN_ID, MODE, LIVE, HISTORIES
from features import FEATURE_CONFIG
FINAL_TEST = False
AUTHOR = "your_name"

def metric_row(y,p):
    return {"macro_f1":float(f1_score(y,p,average="macro",zero_division=0)),
            "micro_f1":float(f1_score(y,p,average="micro",zero_division=0)),
            "weighted_f1": float(f1_score(y, p, average="weighted", zero_division=0)),
            "micro_precision": float(precision_score(y, p, average="micro", zero_division=0)),
            "micro_recall": float(recall_score(y, p, average="micro", zero_division=0)),
            "exact_match":float(np.mean(np.all(y==p,axis=1))),
            "hamming_loss": float(hamming_loss(y, p))}

def check_scores(scores, row_ids, split, label_names, kind):
    a=np.asarray(scores,dtype=np.float64)
    assert list(label_names)==LABEL_NAMES, "Wrong column/label order"
    assert list(row_ids)==frames[split].id.tolist(), "Wrong row order or split"
    assert a.shape==Y[split].shape, f"Expected {Y[split].shape}, got {a.shape}"
    assert np.isfinite(a).all(), "NaN/inf scores"
    assert kind in {"probability","margin"}
    if kind=="probability": assert ((a>=0)&(a<=1)).all(), "Probabilities must be within [0,1]"
    return a

def register_model(name, *, val_scores, val_ids, label_names, kind,
                   predict_texts=None, test_scores=None, test_ids=None,
                   tune_threshold=True, train_seconds=None, config=None, history=None):
    name = name + "__" + RUN_ID
    if name in RUNS: raise ValueError("Duplicate model name. Use a new name or explicitly remove the old run.")
    v=check_scores(val_scores,val_ids,"validation",label_names,kind)
    grid=[0.] if kind=="margin" else ([0.2,0.3,0.4,0.5,0.6] if tune_threshold else [0.5])
    table=[{"threshold":t,**metric_row(Y["validation"],v>=t)} for t in grid]
    best=max(table,key=lambda r:(r["macro_f1"],-abs(r["threshold"]-0.5)))
    meta={"name":name,"mode":MODE,"data_signature":DATA_SIGNATURE,"labels":LABEL_NAMES,
          "kind":kind,"threshold":best["threshold"],"train_seconds":train_seconds,
          "feature_config":FEATURE_CONFIG.copy(),"model_config":config or {},"author":AUTHOR,
          "threshold_validation":table,"metrics":{},"run_id":RUN_ID}
    scores={"validation":v}
    if test_scores is not None:
        assert FINAL_TEST, "Set FINAL_TEST only after settings are frozen."
        scores["test"]=check_scores(test_scores,test_ids,"test",label_names,kind)
    RUNS[name]={"meta":meta,"scores":scores}
    for split,a in scores.items(): meta["metrics"][split]=metric_row(Y[split],a>=meta["threshold"])
    if predict_texts is not None: LIVE[name]=predict_texts
    if history is not None: HISTORIES[name]=history
    print(name, meta["metrics"],"selected threshold:",meta["threshold"])

