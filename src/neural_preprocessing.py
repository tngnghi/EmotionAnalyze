"""Reuse Shawyan's fitted features and recover their verified GoEmotions labels."""

import hashlib
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning


HANDOFF_SPLITS = ("train", "validation", "test")
HANDOFF_FEATURE_COUNT = 100
HANDOFF_LABEL_COUNT = 28
HANDOFF_METADATA_FILENAME = "handoff_metadata.json"
HANDOFF_PREPROCESSING_FILENAME = "preprocessing.joblib"
HANDOFF_REPLAY_TOLERANCE = 1e-5
HANDOFF_DATASET = "google-research-datasets/go_emotions"
HANDOFF_CONFIGURATION = "simplified"
HANDOFF_LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral",
]


def load_preprocessing_handoff(directory, canonical_frames=None):
    """Return shared-namespace inputs without fitting any preprocessing objects.

    canonical_frames is an optional local source of id/text/labels DataFrames.
    Otherwise, recover those fields from the official dataset using the supplied IDs.
    """
    # Read the declared data identity before accepting any saved feature rows.
    handoff_directory = Path(directory).expanduser().resolve()
    metadata_path = handoff_directory / HANDOFF_METADATA_FILENAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    configuration_path = handoff_directory / "run_config.json"
    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
    label_names = metadata.get("label_names")
    if metadata.get("mode") != "GOEMOTIONS" or label_names != HANDOFF_LABEL_NAMES:
        raise ValueError("The preprocessing handoff must use real GoEmotions and its official label order.")

    # Both manifests must describe the same dataset and feature settings.
    feature_configuration = metadata["feature_config"]
    for key in ("mode", "data_signature", "label_names"):
        if configuration.get(key) != metadata[key]:
            raise ValueError(f"Handoff metadata/configuration disagree: {key}.")
    if configuration.get("features") != feature_configuration:
        raise ValueError("Handoff metadata/configuration disagree: features.")

    # Load numeric matrices safely; preserve the exact saved float32 values and order.
    reduced, identifiers = {}, {}
    source_files = [metadata_path, configuration_path]
    for split in HANDOFF_SPLITS:
        split_path = handoff_directory / f"{split}_reduced.npz"
        source_files.append(split_path)
        with np.load(split_path, allow_pickle=False) as saved:
            values = saved["features"].copy()
            row_ids = saved["ids"].copy()

        # Reject incomplete, nonfinite, or ambiguous rows before recovering targets.
        row_count = metadata["split_sizes"][split]
        valid_features = values.shape == (row_count, HANDOFF_FEATURE_COUNT)
        valid_features = valid_features and values.dtype == np.dtype("float32")
        if not valid_features or not np.isfinite(values).all():
            raise ValueError(f"{split}: expected finite float32 features with shape ({row_count}, 100).")
        valid_ids = row_ids.shape == (row_count,) and row_ids.dtype.kind == "U"
        if not valid_ids or row_count == 0 or len(set(row_ids)) != row_count:
            raise ValueError(f"{split}: expected unique string IDs aligned with features.")
        if any(not identifier.strip() for identifier in row_ids):
            raise ValueError(f"{split}: comment IDs must be nonempty.")
        reduced[split], identifiers[split] = values, row_ids.tolist()

    # Recover absent text and labels from the original dataset, never from model output.
    revision = configuration["dataset_revision"]
    if canonical_frames is None:
        from datasets import load_dataset
        dataset = load_dataset(HANDOFF_DATASET, HANDOFF_CONFIGURATION, revision=revision)
        actual_labels = dataset["train"].features["labels"].feature.names
        if list(actual_labels) != label_names:
            raise ValueError("Official dataset label order differs from the handoff.")
        canonical_frames = {split: dataset[split].to_pandas() for split in HANDOFF_SPLITS}

    # Align by ID rather than assuming that another person's row order is unchanged.
    frames, targets = {}, {}
    signature = hashlib.sha256()
    seen_ids = set()
    for split in HANDOFF_SPLITS:
        source_frame = canonical_frames[split]
        requested_ids = identifiers[split]
        source_ids = set(source_frame["id"])
        ids_are_known = set(requested_ids).issubset(source_ids)
        if not source_frame["id"].is_unique or not ids_are_known:
            raise ValueError(f"{split}: handoff IDs do not match the source dataset split.")
        if seen_ids.intersection(requested_ids):
            raise ValueError("Handoff comment IDs overlap across dataset splits.")
        seen_ids.update(requested_ids)

        # Shawyan's signature normalizes whitespace while preserving display-text case.
        indexed_frame = source_frame.set_index("id", drop=False)
        frame = indexed_frame.loc[requested_ids, ["id", "text", "labels"]].reset_index(drop=True)
        frame["text"] = frame["text"].map(lambda text: " ".join(text.split()))
        encoded = np.zeros((len(frame), HANDOFF_LABEL_COUNT), dtype=np.int64)
        for index, row in enumerate(frame.itertuples(index=False)):
            labels = [int(label) for label in row.labels]
            valid_labels = labels and all(0 <= label < HANDOFF_LABEL_COUNT for label in labels)
            if not row.text or not valid_labels or len(set(labels)) != len(labels):
                raise ValueError(f"{split}: invalid original comment or emotion labels.")
            encoded[index, labels] = 1
            record = [split, str(row.id), row.text, labels]
            signature.update(json.dumps(record, ensure_ascii=False).encode())
        frames[split], targets[split] = frame, encoded

    # The fingerprint verifies text, ordered labels, IDs, split membership, and row order.
    actual_signature = signature.hexdigest()
    if actual_signature != metadata["data_signature"]:
        raise ValueError("Recovered text/labels do not match Shawyan's data signature; do not train.")

    # Match the saving runtime rather than silently accepting incompatible sklearn objects.
    preprocessing_path = handoff_directory / HANDOFF_PREPROCESSING_FILENAME
    source_files.append(preprocessing_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            preprocessing = joblib.load(preprocessing_path)
        except InconsistentVersionWarning as error:
            raise RuntimeError("Install requirements-neural.txt and restart the kernel to match Shawyan's scikit-learn 1.6.1.") from error
    vectorizer = preprocessing["vectorizer"]
    svd, scaler = preprocessing["svd"], preprocessing["scaler"]
    if preprocessing["label_names"] != label_names:
        raise ValueError("Saved preprocessing label order differs from handoff metadata.")

    # Confirm that saved estimator settings agree with the declared feature experiment.
    actual_settings = {"ngram_range": list(vectorizer.ngram_range),
                       "max_features": vectorizer.max_features, "sublinear_tf": vectorizer.sublinear_tf,
                       "seed": svd.random_state, "svd_components_requested": svd.n_components}
    if actual_settings != feature_configuration or scaler.n_features_in_ != HANDOFF_FEATURE_COUNT:
        raise ValueError("Saved preprocessing settings differ from the handoff metadata.")

    # Replaying validation text must reproduce the supplied features without fitting.
    validation_texts = frames["validation"]["text"].tolist()
    word_features = vectorizer.transform(validation_texts)
    reduced_features = svd.transform(word_features)
    replay = scaler.transform(reduced_features).astype("float32")
    expected = reduced["validation"]
    matches = np.allclose(replay, expected, atol=HANDOFF_REPLAY_TOLERANCE, rtol=HANDOFF_REPLAY_TOLERANCE)
    if not matches:
        raise ValueError("Saved preprocessing cannot reproduce the supplied validation features.")

    # Record hashes of the original files so teammates can identify this exact handoff.
    file_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
    provenance = {"source": "shawyan_preprocessing_handoff", "directory": str(handoff_directory),
                  "data_signature": actual_signature, "sha256": file_hashes,
                  "preprocessing_refitted": False, "targets_recovered_by_id": True,
                  "text_cleaning": "whitespace normalization; case preserved; TF-IDF lowercases internally",
                  "validation_feature_max_absolute_error": float(np.max(np.abs(replay - expected)))}
    print("Using Shawyan's exact fitted preprocessing and saved reduced arrays.")
    print("Split sizes:", {split: len(frame) for split, frame in frames.items()})
    print("Verified data signature:", actual_signature)

    # Preserve the shared notebook interface while bypassing all preprocessing fits.
    return {"frames": frames, "Y": targets, "LABEL_NAMES": label_names,
            "DATA_SIGNATURE": actual_signature, "FEATURE_CONFIG": feature_configuration,
            "REDUCED": reduced, "prepare_reduced": lambda: reduced,
            "vectorizer": vectorizer, "svd": svd, "scaler": scaler,
            "NEURAL_PREPROCESSING_PROVENANCE": provenance}
