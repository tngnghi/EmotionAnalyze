"""Finish the neural run and verify its exported files in a fresh matching namespace."""

import shutil


NEURAL_RELOAD_EXAMPLES = 8
NEURAL_RELOAD_TOLERANCE = 1e-5
NEURAL_ERROR_EXAMPLE_LIMIT = 15
NEURAL_FIGURE_SIZE = (8, 4.5)
NEURAL_FIGURE_DPI = 200
NEURAL_HISTORY_FILENAME = "mlp_training_history.csv"
NEURAL_LOSS_PNG_FILENAME = "mlp_training_curves.png"
NEURAL_HANDOFF_CHECK_FILENAME = "mlp_handoff_check.json"


def complete_neural_handoff():
    # Identify this run's single neural model without changing shared result formats.
    neural_names = [name for name in RUNS if name.split("__", 1)[0].startswith("mlp_")]
    if len(neural_names) != 1:
        raise ValueError("Finish one neural model in each fresh run before exporting a handoff.")
    model_name = neural_names[0]
    model_result = RUNS[model_name]
    metadata = model_result["meta"]
    model_configuration = metadata["model_config"]

    # Make the validation threshold experiment available as a small standalone table.
    threshold_rows = metadata["threshold_validation"]
    threshold_table = pd.DataFrame(threshold_rows)
    threshold_table.to_csv(OUT / "mlp_validation_thresholds.csv", index=False)
    error_examples = errors(model_name, split="validation", limit=NEURAL_ERROR_EXAMPLE_LIMIT)
    error_examples.to_csv(OUT / "mlp_validation_error_examples.csv", index=False)

    # Time text-to-probability inference, including the same fitted preprocessing.
    validation_texts = frames["validation"].text.tolist()
    prediction_start = time.perf_counter()
    text_probabilities = LIVE[model_name](validation_texts)
    end_to_end_seconds = time.perf_counter() - prediction_start
    registered_probabilities = model_result["scores"]["validation"]
    np.testing.assert_allclose(text_probabilities, registered_probabilities,
                               atol=NEURAL_RELOAD_TOLERANCE, rtol=NEURAL_RELOAD_TOLERANCE)

    # Report both timing scopes rather than mixing preprocessing with model-only scores.
    prediction_rows = [
        {"scope": "neural_only", "seconds": model_configuration["validation_prediction_seconds"],
         "examples": len(validation_texts), "device": model_configuration["device"]},
        {"scope": "text_preprocessing_and_neural", "seconds": end_to_end_seconds,
         "examples": len(validation_texts), "device": model_configuration["device"]},
    ]
    pd.DataFrame(prediction_rows).to_csv(OUT / "mlp_prediction_timing.csv", index=False)

    # Produce a static, exportable loss figure for the report and presentation.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    training_history = pd.read_csv(OUT / NEURAL_HISTORY_FILENAME)
    figure, axis = plt.subplots(figsize=NEURAL_FIGURE_SIZE)
    axis.plot(training_history.epoch, training_history.train_loss, label="Training (dropout disabled)")
    axis.plot(training_history.epoch, training_history.validation_loss, label="Validation")
    axis.axvline(model_configuration["best_epoch"], linestyle="--", color="gray", label="Selected checkpoint")
    title_prefix = "SYNTHETIC DEMO: " if MODE == "DEMO" else "GoEmotions: "
    axis.set(title=title_prefix + "Neural-network learning progress", xlabel="Epoch", ylabel="Binary cross-entropy")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(OUT / NEURAL_LOSS_PNG_FILENAME, dpi=NEURAL_FIGURE_DPI)
    plt.close(figure)

    # Reload the result ZIP and matching live package into new result dictionaries.
    verification_namespace = globals().copy()
    verification_namespace.update({"RUNS": {}, "LIVE": {}, "HISTORIES": {}})
    for filename in ("registration.py", "exchange.py", "live_artifacts.py"):
        source_path = Path("src") / filename
        source_code = compile(source_path.read_text(encoding="utf-8"), str(source_path), "exec")
        exec(source_code, verification_namespace)
    result_archive = OUT / f"results_{RUN_ID}.zip"
    live_package = OUT / (model_name + "_live.joblib")
    verification_namespace["import_results"](result_archive)
    verification_namespace["load_live_package"](live_package)

    # Check raw text through the saved vectorizer, reducer, scaler, and network together.
    example_texts = validation_texts[:NEURAL_RELOAD_EXAMPLES]
    original_scores = LIVE[model_name](example_texts)
    restored_scores = verification_namespace["LIVE"][model_name](example_texts)
    np.testing.assert_allclose(original_scores, restored_scores,
                               atol=NEURAL_RELOAD_TOLERANCE, rtol=NEURAL_RELOAD_TOLERANCE)
    max_error = float(np.max(np.abs(original_scores - restored_scores)))

    # Save evidence of the actual round trip rather than assuming export succeeded.
    verification = {"result_zip_import": True, "live_package_reload": True,
                    "raw_text_probability_match": True, "verified_examples": len(example_texts),
                    "maximum_absolute_error": max_error, "mode": MODE,
                    "data_signature": DATA_SIGNATURE, "run_id": RUN_ID,
                    "final_test_evaluated": bool(FINAL_TEST)}
    check_path = OUT / NEURAL_HANDOFF_CHECK_FILENAME
    check_path.write_text(json.dumps(verification, indent=2), encoding="utf-8")

    # Write a factual summary that can be used when preparing the group report.
    validation_metrics = metadata["metrics"]["validation"]
    training_metrics = pd.read_csv(OUT / "mlp_training_metrics.csv")
    selected_training = training_metrics.loc[training_metrics.setting == "validation_selected"].iloc[0]
    result_status = "SYNTHETIC VERIFICATION ONLY" if MODE == "DEMO" else "Preliminary real-data run; cleaning decisions must match the group."
    summary = ["# Neural-network run", "", result_status, "",
               f"- Run: `{RUN_ID}`", f"- Data signature: `{DATA_SIGNATURE}`",
               f"- Best epoch: {model_configuration['best_epoch']}",
               f"- Selected global threshold: {metadata['threshold']}",
               f"- Training macro-F1: {selected_training['macro_f1']:.4f}",
               f"- Validation macro-F1: {validation_metrics['macro_f1']:.4f}",
               f"- Validation micro-F1: {validation_metrics['micro_f1']:.4f}",
               f"- Neural fit/evaluation/checkpoint time: {metadata['train_seconds']:.2f} seconds",
               f"- Validation end-to-end prediction time: {end_to_end_seconds:.2f} seconds",
               "- Supplied split membership is retained.",
               "- Review duplicate/overlap audit before treating results as final.",
               "", "## Files for teammates", "",
               "- Evaluation: result ZIP, threshold table, per-emotion tables, error examples, and timings.",
               "- Linear comparison: mlp_reduced_*.npz with X, Y, IDs, labels, and data signature.",
               "- Dashboard: matching *_live.joblib, result ZIP, preprocessing, and checkpoint.",
               "- Report/presentation: loss PNG/HTML, history CSV, metrics, and this summary."]
    provenance = globals().get("NEURAL_PREPROCESSING_PROVENANCE")
    if provenance is not None:
        summary.extend(["", "## Shared preprocessing", "",
                        "Shawyan's exact fitted TF-IDF/SVD/scaler and supplied reduced arrays were reused without refitting.",
                        "Missing text and labels were recovered by comment ID and the complete data signature was verified.",
                        f"Text cleaning: {provenance['text_cleaning']}.",
                        f"Validation feature replay maximum error: {provenance['validation_feature_max_absolute_error']}.",
                        "Artifact hashes and verification details are in mlp_preprocessing_provenance.json."])
    if FINAL_TEST:
        test_metrics = metadata["metrics"]["test"]
        summary.extend(["", "## Final-test results", "",
                        f"- Test macro-F1: {test_metrics['macro_f1']:.4f}",
                        f"- Test micro-F1: {test_metrics['micro_f1']:.4f}"])
    else:
        summary.extend(["", "Test performance was not evaluated; FINAL_TEST remained False."])
    (OUT / "mlp_run_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")

    # Rebuild the presentation archive so the new checks, figure, and summary are included.
    archive_path = shutil.make_archive(str(OUT) + "_presentation_assets", "zip", OUT)
    print("Verified neural handoff:", archive_path)
    return archive_path


if RUN_MLP:
    archive = complete_neural_handoff()
