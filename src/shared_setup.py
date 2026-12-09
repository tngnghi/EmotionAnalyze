# Run once using %run -i src/shared_setup.py after defining AUTHOR and ARTIFACT_ROOT.
# This is an explicit NEW RUN: it resets in-memory results. Export before rerunning.
import json
from pathlib import Path
_cfg=json.loads(Path("configs/base.json").read_text(encoding="utf-8"))
# Personal notebooks/runners can override a run without editing the team's base file.
_cfg.update(globals().get("RUN_CONFIG_OVERRIDES", {}))
MODE=_cfg["mode"]; SEED=_cfg["seed"]; NGRAM_RANGE=tuple(_cfg["ngram_range"])
MAX_FEATURES=_cfg["max_features"]; C_VALUE=_cfg["C"]; SVD_COMPONENTS=_cfg["svd_components"]
EPOCHS=_cfg["epochs"]; DATASET_REVISION=_cfg["dataset_revision"]
from datetime import datetime, timezone
import numpy as np, pandas as pd, json, hashlib, time, random, re, zipfile, io
from sklearn.metrics import f1_score, precision_recall_fscore_support, multilabel_confusion_matrix
try:
    from IPython.display import display
except ImportError:
    display = print  # A headless data-readiness check does not need a notebook kernel.
random.seed(SEED); np.random.seed(SEED)
assert MODE in {"DEMO", "GOEMOTIONS"}
assert re.fullmatch(r"[A-Za-z0-9_-]+", AUTHOR), "Use letters, numbers, _ or - for AUTHOR."
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "_" + AUTHOR
OUT = Path(ARTIFACT_ROOT) / RUN_ID
OUT.mkdir(parents=True, exist_ok=True)
RUNS, LIVE, HISTORIES = {}, {}, {}
print("*** SYNTHETIC DEMO — DO NOT REPORT AS RESULTS ***" if MODE == "DEMO" else "Real GoEmotions run")
print("Output folder:", OUT)
