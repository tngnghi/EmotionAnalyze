"""Run Jaxon's workspace in the same shared namespace as the team notebook."""

import importlib.util
import json
from pathlib import Path
import os
import sys


NEURAL_PROJECT_ROOT = Path(__file__).resolve().parents[1]
NEURAL_DEFAULT_AUTHOR = "Jaxon_Hill"
NEURAL_REAL_MODE = "GOEMOTIONS"
NEURAL_DEMO_MODE = "DEMO"
NEURAL_CORE_MODULES = ("numpy", "pandas", "scipy", "sklearn", "joblib")
NEURAL_TRAINING_MODULES = ("torch", "plotly", "ipywidgets", "matplotlib")


def execute_team_script(filename, namespace):
    """Match %run -i: every shared helper sees the same frames, labels, and results."""
    script_path = NEURAL_PROJECT_ROOT / "src" / filename
    code = compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec")
    exec(code, namespace)


def prepare_neural_data(namespace):
    """Use the supplied fitted handoff, or explicitly prepare a fresh dataset."""
    # Shared notebooks and the CLI choose their input source before starting a run.
    handoff_directory = namespace.get("TEAM_PREPROCESSING_DIR")
    if handoff_directory is None:
        execute_team_script("data.py", namespace)
        execute_team_script("features.py", namespace)
        return

    # A handoff replaces fitting; it cannot be mixed with a different set of JSONL rows.
    if namespace["MODE"] != NEURAL_REAL_MODE or namespace.get("TEAM_DATA_DIR") is not None:
        raise ValueError("Use the preprocessing handoff in GOEMOTIONS mode without TEAM_DATA_DIR.")
    from src.neural_preprocessing import load_preprocessing_handoff
    prepared = load_preprocessing_handoff(handoff_directory)
    supplied_configuration = prepared["FEATURE_CONFIG"]
    expected_configuration = {"ngram_range": list(namespace["NGRAM_RANGE"]),
                              "max_features": namespace["MAX_FEATURES"], "sublinear_tf": True,
                              "seed": namespace["SEED"], "svd_components_requested": namespace["SVD_COMPONENTS"]}
    if supplied_configuration != expected_configuration:
        raise ValueError("Run settings differ from Shawyan's fitted feature configuration.")
    namespace.update(prepared)


def save_data_readiness(namespace, model_trained=False):
    """Record validated inputs and whether neural training actually completed."""
    import pandas as pd

    # Validate the shared reduction with the same checks used by neural training.
    reduced = namespace["prepare_reduced"]()
    namespace["mlp_training_inputs"](reduced)
    frames, targets = namespace["frames"], namespace["Y"]
    split_names = ("train", "validation", "test")
    # Audit the lowercase view seen by TF-IDF without changing display text or its hash.
    normalized_text = {split: frames[split].text.map(lambda text: " ".join(text.split()).lower())
                       for split in split_names}

    # Record every retained row count and the duplicates still present after cleaning.
    audit_rows = []
    for split in split_names:
        frame = frames[split]
        audit_rows.append({"split": split, "rows": len(frame),
                           "duplicate_ids": int(frame.id.duplicated().sum()),
                           "duplicate_normalized_text_rows": int(normalized_text[split].duplicated().sum())})
    audit = pd.DataFrame(audit_rows)
    output_directory = namespace["OUT"]
    audit.to_csv(output_directory / "mlp_data_audit.csv", index=False)

    # Report overlap without making an independent exclusion decision for the group.
    overlap_rows = []
    for first, second in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        shared_texts = set(normalized_text[first]) & set(normalized_text[second])
        overlap_rows.append({"first": first, "second": second,
                             "distinct_shared_normalized_texts": len(shared_texts)})
    pd.DataFrame(overlap_rows).to_csv(output_directory / "mlp_split_overlap.csv", index=False)

    # Save the contract other contributors need to reproduce the exact same run.
    status = "inputs_validated_model_trained" if model_trained else "inputs_validated_model_not_trained"
    readiness = {"status": status, "mode": namespace["MODE"],
                 "data_signature": namespace["DATA_SIGNATURE"], "label_names": namespace["LABEL_NAMES"],
                 "split_counts": {split: len(frames[split]) for split in split_names},
                 "reduced_shapes": {split: list(reduced[split].shape) for split in split_names},
                 "target_shapes": {split: list(targets[split].shape) for split in split_names},
                 "feature_config": namespace["FEATURE_CONFIG"], "overlap": overlap_rows,
                 "duplicate_policy": "Retain supplied split membership and report duplicates; no automatic exclusions.",
                 "final_test_evaluated": bool(model_trained and namespace["FINAL_TEST"])}
    # Keep the supplied artifact hashes and feature-replay evidence beside the model.
    provenance = namespace.get("NEURAL_PREPROCESSING_PROVENANCE")
    if provenance is not None:
        readiness["preprocessing_handoff"] = provenance
        provenance_path = output_directory / "mlp_preprocessing_provenance.json"
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    readiness_path = output_directory / "mlp_data_readiness.json"
    readiness_path.write_text(json.dumps(readiness, indent=2), encoding="utf-8")
    print("Data readiness:", readiness_path)
    return readiness


def run_neural_workflow(mode=NEURAL_REAL_MODE, data_directory=None, epochs=None,
                        author=NEURAL_DEFAULT_AUTHOR, output_directory="outputs",
                        final_test=False, check_data_only=False, show_charts=False,
                        reduced_lr=False, preprocessing_directory=None):
    """Prepare inputs, train only requested neural work, and verify the final handoff."""
    # Reject incompatible input choices before creating a run directory.
    if preprocessing_directory is not None:
        if mode != NEURAL_REAL_MODE or data_directory is not None:
            raise ValueError("Use the preprocessing handoff in GOEMOTIONS mode without data_directory.")
        metadata_path = Path(preprocessing_directory) / "handoff_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing Shawyan handoff: {metadata_path}")

    # Fail before creating a run if this kernel lacks its necessary packages.
    required_modules = list(NEURAL_CORE_MODULES)
    if not check_data_only:
        required_modules.extend(NEURAL_TRAINING_MODULES)
    if mode == NEURAL_REAL_MODE and data_directory is None:
        required_modules.append("datasets")
    missing_modules = [name for name in required_modules if importlib.util.find_spec(name) is None]
    if missing_modules:
        missing_text = ", ".join(missing_modules)
        raise RuntimeError(f"Missing packages: {missing_text}. Install with: python -m pip install -r requirements-neural.txt")

    # Apply per-run choices without changing the configuration used by teammates.
    overrides = {"mode": mode}
    if epochs is not None:
        overrides["epochs"] = epochs
    namespace = {"__name__": "__main__", "AUTHOR": author,
                 "ARTIFACT_ROOT": str(output_directory), "RUN_CONFIG_OVERRIDES": overrides,
                 "TEAM_DATA_DIR": str(data_directory) if data_directory is not None else None,
                 "TEAM_PREPROCESSING_DIR": str(preprocessing_directory) if preprocessing_directory is not None else None,
                 "RUN_LR": False, "RUN_SVM": False, "RUN_MLP": not check_data_only,
                 "RUN_REDUCED_LR": bool(reduced_lr and not check_data_only),
                 "FINAL_TEST": bool(final_test and not check_data_only)}

    # Existing scripts use paths relative to the repository; restore the caller's folder.
    previous_directory = Path.cwd()
    project_path = str(NEURAL_PROJECT_ROOT)
    if project_path not in sys.path:
        sys.path.insert(0, project_path)
    os.chdir(NEURAL_PROJECT_ROOT)
    try:
        execute_team_script("shared_setup.py", namespace)
        prepare_neural_data(namespace)

        if check_data_only:
            # Defining the neural functions does not import Torch or train a model.
            namespace["RUN_MLP"] = False
            execute_team_script("neural_model.py", namespace)
            save_data_readiness(namespace)
            return namespace

        # Preserve the team's registration, comparison, and live-package interfaces.
        for filename in ("registration.py", "baseline.py", "plotting.py", "evaluation.py",
                         "exchange.py", "live_artifacts.py"):
            execute_team_script(filename, namespace)

        if not show_charts:
            # Write the same figures for headless runs without opening browser windows.
            def save_plot(key, figure):
                if namespace["MODE"] == NEURAL_DEMO_MODE:
                    figure.add_annotation(text="SYNTHETIC DEMO - NOT PROJECT RESULTS",
                                          xref="paper", yref="paper", x=0, y=1.15, showarrow=False)
                namespace["FIGURES"][key] = figure
                figure_path = namespace["OUT"] / (key + ".html")
                figure.write_html(str(figure_path), include_plotlyjs=True)
            namespace["show_plot"] = save_plot

        # Train, then save the exact audit and handoffs that accompany this model.
        execute_team_script("neural_model.py", namespace)
        save_data_readiness(namespace, model_trained=True)

        for filename in ("result_charts.py", "export_artifacts.py", "neural_handoff.py"):
            execute_team_script(filename, namespace)
        print("Neural run complete:", namespace["OUT"])
        return namespace
    finally:
        os.chdir(previous_directory)
