# Jaxon's neural-network results and team handoff

This folder is the small, GitHub-friendly record of the audited neural run
`20261209T023725758818_Jaxon_Hill`. Large models, arrays, and figures belong in the
shared Google Drive package **`CS450_Jaxon_Neural_Artifacts.zip`**.

**Shared Google Drive link:** Add the shared Google Drive link here.

## What was completed

The model used Shawyan's exact supplied TF-IDF/SVD/scaler and 100-feature arrays,
without refitting preprocessing. Missing text and emotion targets were recovered by
comment ID from GoEmotions and checked against the complete dataset signature.
All 43,410 training, 5,426 validation, and 5,427 test rows were retained.

| Neural result | Value |
|---|---:|
| Best epoch / recorded epochs | 17 / 20 |
| Validation macro-F1 | 0.272268 |
| Validation micro-F1 | 0.477165 |
| Validation exact match | 0.336896 |
| Validation-selected global threshold | 0.2 |
| Neural fit/evaluation/checkpoint time on CPU | 10.02 seconds |

**These are validation results. `FINAL_TEST=False`; held-out test performance was
not evaluated.** The comparison table contains the constant baseline and this neural
model. LR/SVM results from the other workspace are separate.

The saved inputs, model weights, probabilities, metrics, fresh model reload, and
updated dashboard were checked. Duplicate/overlap audits retain supplied rows while
the group decides whether exclusions are needed. Changed inputs require a new run.

The matching data signature is:

```text
0a5147358d527608aac6f2ac3608570cb37126afdff53119d29deb6dba9b4050
```

## Small results in this folder

| File | Use |
|---|---|
| `mlp_run_summary.md` | Run details and preprocessing explanation |
| `mlp_training_history.csv` | Training/validation loss by epoch |
| `mlp_training_metrics.csv` | Training metrics at default and selected thresholds |
| `mlp_validation_thresholds.csv` | Validation-only threshold comparison |
| `per_emotion_validation.csv` | Precision, recall, F1, and support for all 28 labels |
| `comparison.csv` | Baseline and neural validation comparison |
| `mlp_data_audit.csv`, `mlp_split_overlap.csv` | Retained-row and overlap audits |
| `environment.json`, `run_config.json` | Runtime versions and reproducible settings |
| `mlp_handoff_check.json` | Result import and saved-model reload verification |

Full-precision scores are in the CSV files. The original local run is
`outputs/shawyan/20261209T023725758818_Jaxon_Hill/`.

## Where the large files go

Inside the extracted Drive package are these folders:

| Folder | Contents |
|---|---|
| `trained_model_and_results/` | Checkpoint, live model, result ZIP, reduced arrays, plots, tables, and verification files |
| `shawyan_preprocessing_handoff/` | Shawyan's six original input files, including fitted preprocessing |

Keep source code and the small text reports in GitHub. Keep joblib/PT/NPZ files and
large plot archives in Drive. Share the package link above after uploading it.

## Use the code and artifacts together

1. Get the complete project code from GitHub.
2. Extract the Drive ZIP and open the extracted package folder. Move its
   `shawyan_preprocessing_handoff/` and `trained_model_and_results/` folders into the
   project's **parent directory**, beside the repository folder.
3. Install `requirements-neural.txt`; it pins **scikit-learn 1.6.1**, matching the
   saved objects. Restart an already-running notebook kernel after installation.
4. Open `notebooks/03_Neural_Model.ipynb`. Its default handoff path now works.
   Keep `TEAM_DATA_DIR=None` and `FINAL_TEST=False`.

For a different handoff location, change `TEAM_PREPROCESSING_DIR` in the notebook or run:

```bash
python run_neural.py --preprocessing-dir /path/to/shawyan_preprocessing_handoff
```

The handoff arrays contain features and IDs only. The workflow needs the official
dataset/cache to recover matching text and labels; it verifies their signature and
reuses the saved preprocessing. `TEAM_DATA_DIR` is an alternative input route and
cannot be combined with the fitted handoff route.

## Directions for each teammate

- **Gavin:** use `mlp_reduced_train.npz` and `mlp_reduced_validation.npz` from the large
  package for the controlled LR comparison. They contain `X`, `Y`, IDs, label names,
  and the signature. Test arrays were not exported while final testing was disabled.
- **ZakAbdu:** import the matching `results_*.zip` in a shared namespace prepared with
  this handoff. It includes ordered validation scores, threshold settings, metrics,
  and training history. Check the signature and label order before combining results.
- **Nghi:** first import that result ZIP, then load its matching `*_live.joblib`.
  The live package contains the fitted preprocessing and checkpoint for new comments.
  Only load trusted teammate joblib files.
- **Report/presentation:** use the tables here and the loss PNG/HTML in the large
  package. Report validation metrics accurately and leave final-test claims for the
  team's later locked evaluation.

In the prepared shared notebook namespace, load the existing model in this order:

```python
from pathlib import Path

artifacts = Path("../trained_model_and_results")
result_zip = artifacts / "results_20261209T023725758818_Jaxon_Hill.zip"
live_model = artifacts / "mlp_2gram__20261209T023725758818_Jaxon_Hill_live.joblib"

import_results(result_zip)
load_live_package(live_model)
```

Prepare that namespace using `prepare_neural_data` and the shared
registration/exchange/live helpers first. The import deliberately rejects a different
dataset signature, label order, or row alignment. See `NEURAL_WORKFLOW.md` at the
repository root for the complete run sequence and class connections.
