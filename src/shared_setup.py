# Run once using %run -i src/shared_setup.py after defining AUTHOR and ARTIFACT_ROOT.
# This is an explicit NEW RUN: it resets in-memory results. Export before rerunning.
import json
_cfg=json.loads(Path("configs/base.json").read_text()) if "Path" in globals() else json.loads(open("configs/base.json").read())
MODE=_cfg["mode"]; SEED=_cfg["seed"]; NGRAM_RANGE=tuple(_cfg["ngram_range"])
MAX_FEATURES=_cfg["max_features"]; C_VALUE=_cfg["C"]; SVD_COMPONENTS=_cfg["svd_components"]
EPOCHS=_cfg["epochs"]; DATASET_REVISION=_cfg["dataset_revision"]
from pathlib import Path
from datetime import datetime, timezone
import numpy as np, pandas as pd, json, hashlib, time, random, re, zipfile, io
from sklearn.metrics import f1_score, precision_recall_fscore_support, multilabel_confusion_matrix
from IPython.display import display
random.seed(SEED); np.random.seed(SEED)
assert MODE in {"DEMO", "GOEMOTIONS"}
assert re.fullmatch(r"[A-Za-z0-9_-]+", AUTHOR), "Use letters, numbers, _ or - for AUTHOR."
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "_" + AUTHOR
OUT = Path(ARTIFACT_ROOT) / RUN_ID
OUT.mkdir(parents=True, exist_ok=True)
RUNS, LIVE, HISTORIES = {}, {}, {}
print("*** SYNTHETIC DEMO — DO NOT REPORT AS RESULTS ***" if MODE == "DEMO" else "Real GoEmotions run")
print("Output folder:", OUT)
