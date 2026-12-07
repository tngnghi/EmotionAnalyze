
from pathlib import Path
import joblib

def save_live_packages():
    for name,r in RUNS.items():
        if name not in LIVE: continue
        meta=r["meta"]; base=name.split("__",1)[0]
        old=OUT/(base+".joblib")
        if old.exists():
            obj=joblib.load(old); obj["meta"]=meta
            joblib.dump(obj,OUT/(name+"_live.joblib"))
        elif base.startswith("mlp_"):
            import torch
            chk=torch.load(OUT/"mlp_checkpoint.pt",map_location="cpu",weights_only=True)
            joblib.dump({"type":"mlp","checkpoint":chk,"vectorizer":vectorizer,
                         "svd":svd,"scaler":scaler,"meta":meta},OUT/(name+"_live.joblib"))
    print("Live packages saved for reference LR/SVM/MLP. Custom models must supply their own loader.")

def load_live_package(path):
    """Only load a package from a trusted teammate: joblib can execute code."""
    obj=joblib.load(path); meta=obj["meta"]; name=meta["name"]
    assert meta["labels"]==LABEL_NAMES and meta["data_signature"]==DATA_SIGNATURE
    assert name in RUNS, "Import the matching result ZIP first."
    assert meta["threshold"]==RUNS[name]["meta"]["threshold"]
    if obj.get("type")=="mlp":
        import torch
        from torch import nn
        ck=obj["checkpoint"]
        net=nn.Sequential(nn.Linear(ck["input_dim"],128),nn.ReLU(),nn.Dropout(0.2),
                          nn.Linear(128,64),nn.ReLU(),nn.Linear(64,28))
        net.load_state_dict(ck["state_dict"]); net.eval()
        def predict(texts,obj=obj,net=net):
            a=obj["scaler"].transform(obj["svd"].transform(obj["vectorizer"].transform(list(texts)))).astype("float32")
            with torch.no_grad(): return torch.sigmoid(net(torch.tensor(a))).numpy()
    else:
        def predict(texts,obj=obj):
            a=obj["vectorizer"].transform(list(texts))
            return obj["model"].predict_proba(a) if obj["meta"]["kind"]=="probability" else obj["model"].decision_function(a)
    LIVE[name]=predict
    print("Ready for live prediction:",name)
