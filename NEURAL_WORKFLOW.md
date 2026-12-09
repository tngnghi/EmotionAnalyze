# Jaxon's neural-network workspace

The default route trains the proposal's MLP on **Shawyan's exact saved features and
fitted preprocessing**. It does not fit TF-IDF, SVD, or scaling again. Shared labels,
registration, evaluation, result ZIPs, and dashboard formats remain compatible.
These commands do not commit or push anything.

## Run locally

From the project root:

```bash
python -m pip install -r requirements-neural.txt
python run_neural.py --mode DEMO --epochs 2
python run_neural.py --check-data-only
python run_neural.py
```

The requirements pin **scikit-learn 1.6.1**, which saved Shawyan's objects. Restart an
existing notebook kernel after installation. Incompatible estimator versions cause
an error rather than silent reuse.

The real default expects `../shawyan_preprocessing_handoff/`. To select another folder:

```bash
python run_neural.py --preprocessing-dir /path/to/shawyan_preprocessing_handoff
```

Missing or mismatched handoff files stop the run; they do not trigger a new fit.
The network uses 100 inputs, hidden layers of 128 and 64 units, dropout 0.2, and 28
outputs. Adam uses learning rate 0.001 and batch size 64, for at most 20 epochs with
patience 3. Scoring restores the best validation-loss checkpoint. The first epoch
prints a measured runtime estimate.

## What the handoff contains

| File | Contents |
|---|---|
| `train_reduced.npz` | Training `features` and comment `ids` |
| `validation_reduced.npz` | Validation `features` and comment `ids` |
| `test_reduced.npz` | Test `features` and comment `ids` |
| `preprocessing.joblib` | Fitted vectorizer, SVD, scaler, and label names |
| `handoff_metadata.json` | Data signature, labels, split sizes, feature settings |
| `run_config.json` | Matching configuration and dataset revision |

The NPZ files contain **no text or individual emotion targets**. The loader recovers
those from official GoEmotions data/cache, matches IDs within each split, and encodes
the targets in the fixed 28-label order. Dataset access or a local cache is still
needed for this recovery.

Shawyan's signature uses **whitespace-normalized text with case preserved**. The
saved TF-IDF vectorizer lowercases internally. Changing display-text case before
hashing would change the signature even if the numerical features stayed the same.

Before training, the loader checks finite float32 arrays with 100 columns, unique
IDs, split sizes, manifests, label order, and saved settings. It recomputes the data
signature, replays validation text through the saved objects, and checks that the
supplied features are reproduced. File hashes record the exact source handoff.
All supplied rows are retained; exclusions remain a shared group decision.

## Explicit alternatives that fit new features

These input routes are mutually exclusive with `--preprocessing-dir`.

```bash
python run_neural.py --official-data
python run_neural.py --data-dir /path/to/cleaned-data
```

`--official-data` deliberately fits the earlier shared pipeline on official data.
`--data-dir` instead expects `train.jsonl`, `validation.jsonl`, and `test.jsonl`:

```json
{"id":"abc123","text":"I am happy and excited","labels":[13,17]}
```

IDs/text must be nonempty strings. Labels are distinct integer class IDs 0-27 in
the official order, not a 28-bit vector. Optional `label_names.json` must match that
order. These routes use shared cleaning and fit TF-IDF/SVD/scaling; they do not
consume Shawyan's reduced arrays.

## Notebook and Colab

Open `notebooks/03_Neural_Model.ipynb` and run cells in order.

| Input route | Settings |
|---|---|
| Default fitted handoff | Set `TEAM_PREPROCESSING_DIR`; leave `TEAM_DATA_DIR=None` |
| Alternative official fit | Set both directories to `None` |
| Alternative JSONL fit | Set `TEAM_PREPROCESSING_DIR=None`; supply `TEAM_DATA_DIR` |
| Synthetic check | Set `RUN_MODE="DEMO"`; the real handoff is disabled automatically |

`TEAM_PREPROCESSING_DIR` and `TEAM_DATA_DIR` cannot be combined. `EPOCHS_OVERRIDE`
changes this run's limit; `FINAL_TEST` stays `False` during development. The shared
base configuration is not edited.

In fresh Colab, upload the notebook, set `SOURCE="zip"`, and supply
`EmotionAnalyze_Neural_Ready.zip`. The source bundle contains `EmotionAnalyze_Team/`
and its sibling `shawyan_preprocessing_handoff/` with all six original handoff files,
so the notebook's default path works after extraction. No GitHub push is required.
Save run outputs before disconnecting.

## Outputs and teammate handoffs

Each run creates a new output folder and a presentation-assets ZIP beside it.

| Recipient | Files |
|---|---|
| Gavin: reduced-feature LR comparison | `mlp_reduced_*.npz`: `X`, `Y`, IDs, labels, signature |
| ZakAbdu: evaluation | `results_*.zip`, threshold/per-label tables, errors, timings |
| Nghi: dashboard | Matching `*_live.joblib`, result ZIP, checkpoint, preprocessing |
| Report and slides | `mlp_run_summary.md`, loss PNG/HTML, history and metrics CSV |

`mlp_preprocessing_provenance.json` identifies the source files and confirms no refit.
`mlp_data_readiness.json` records validated counts, shapes, data identity, and whether
training completed. `mlp_handoff_check.json` is written after the result ZIP imports
into a fresh namespace and the saved text pipeline reproduces scores. The archive
includes those checks, figures, and summary. Load trusted teammate joblib files only.

Timings separate neural-only inference from text preprocessing plus inference.
Empty predicted label sets remain empty. DEMO output is synthetic verification,
not project findings. After the group fixes inputs and model settings:

```bash
python run_neural.py --final-test
```

Without that flag there are no test predictions, test metrics, or reduced test
exports. If the handoff changes, start a new run and verify its signature. Use
`--reduced-lr` for the control comparison in coordination with Gavin; his full
LR/SVM experiments remain separate.

## Verification and current results

```bash
python -B -m unittest discover -s tests -v
```

All **45 tests passed with no skips**. They cover input contracts, fitted-handoff
alignment and signature checks, no-refitting guarantees, callbacks,
ID alignment, duplicate-run protection, training, checkpoint/live reloads, and test gating.

The audited run using Shawyan's exact supplied arrays and preprocessing is:
`outputs/shawyan/20261209T023725758818_Jaxon_Hill/`.
It used **43,410 training, 5,426 validation, and 5,427 test comments**, retaining the
supplied split membership. The verified data signature is:
`0a5147358d527608aac6f2ac3608570cb37126afdff53119d29deb6dba9b4050`.

| Neural result | Value |
|---|---:|
| Selected epoch / recorded epochs | 17 / 20 |
| Fit, evaluation, checkpoint, and reload time on CPU | 10.02 seconds |
| Validation macro-F1 | 0.27226842142514673 |
| Validation micro-F1 | 0.47716488730723605 |
| Validation exact match | 0.33689642462218944 |
| Validation-selected global threshold | 0.2 |

The saved arrays, model weights, probabilities, and metrics were independently checked.
Fresh saved-model reload and the updated dashboard passed verification. `FINAL_TEST`
remained **False**: no held-out test performance was evaluated. Duplicate/overlap
audits retain all supplied rows pending the group's exclusion decision. No new
reduced-feature Logistic Regression control was trained in this handoff run.

The earlier independent-preprocessing run at
`outputs/real/20261208T212631605081_Jaxon_Hill/` is historical and superseded for
current reporting. Use the audited Shawyan-handoff run above and its saved summary.

## File responsibilities

| File | Responsibility |
|---|---|
| `notebooks/03_Neural_Model.ipynb` | Personal settings and interactive run order |
| `run_neural.py` | Command-line input flags |
| `src/neural_workflow.py` | Select the route and coordinate the run |
| `src/neural_preprocessing.py` | Verify/load the handoff and recover matching text/targets |
| `src/neural_model.py` | Train the MLP, save best weights, export neural results |
| `src/neural_handoff.py` | Produce report assets and verify saved reloads |
| `src/data.py`, `src/features.py` | Cleaning/feature fitting for the explicit alternative route |
| Shared registration/evaluation/export helpers | Consistent team results and dashboard integration |

## Class connection and assistance

`Wee4_2.pdf` covers MLPs (PDF page 12), numerical inputs (14), sigmoid/BCE (15/24),
and the forward/loss/backpropagation/update loop (27). The model uses
`BCEWithLogitsLoss` during training and sigmoid once for scoring. The model-selection
lecture (`week2_1_ML_slides.pdf`, page 15) motivates validation-based selection and
holding test data for final evaluation.

The code and helpers were drafted with OpenAI ChatGPT/Codex using the proposal,
lectures, and shared project. The team must review the implementation and interpret
real results before submission.

## Bird's-eye explanation

Shawyan already turned each comment into **100 numbers** and saved the tools that
made them. We verify which comments and labels those numbers belong to, train the
neural network, and plot how learning progressed. Then the evaluator gets predictions,
the dashboard gets a reloadable model, and the report writer gets figures and a factual
summary. New comments use the same saved tools before reaching the network. Final
test scoring stays off until the team is ready.
