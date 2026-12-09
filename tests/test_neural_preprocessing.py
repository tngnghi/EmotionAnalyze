"""Verify fitted-feature handoffs using synthetic data and genuine sklearn objects.

Run from the repository root:
    .venv/bin/python -B -m unittest discover -s tests -p test_neural_preprocessing.py -v

The fixtures fit text preprocessing once; the loader must never refit it. No
neural model is trained, no data is downloaded, and no test predictions are made.
"""

import builtins
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src.neural_preprocessing import load_preprocessing_handoff
from src.neural_workflow import run_neural_workflow


LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral",
]
SPLITS = ("train", "validation", "test")
SPLIT_COUNTS = {"train": 140, "validation": 16, "test": 12}
FEATURE_CONFIGURATION = {
    "ngram_range": [1, 2], "max_features": 20000, "sublinear_tf": True,
    "seed": 450, "svd_components_requested": 100,
}


def make_frames():
    """Preserve mixed case, whitespace, multiple labels, and a leading-zero ID."""
    frames = {}
    for split, count in SPLIT_COUNTS.items():
        records = []
        for index in range(count):
            labels = [index % 28]
            if index % 4 == 0:
                labels.append((index + 7) % 28)
            emotion_text = " and ".join(LABEL_NAMES[label].title() for label in labels)
            identifier = "000001" if split == "train" and index == 0 else f"{split}_{index:06d}"
            text = f"  I FEEL {emotion_text}\n about marker_{split}_{index:04d} and TOPIC_{index % 11}.  "
            records.append({"id": identifier, "text": text, "labels": labels})
        frames[split] = pd.DataFrame(records)
    return frames


def frame_signature(frames):
    """Apply the documented fingerprint format to a synthetic source snapshot."""
    digest = hashlib.sha256()
    for split in SPLITS:
        for row in frames[split].to_dict("records"):
            record = [split, row["id"], " ".join(row["text"].split()), row["labels"]]
            digest.update(json.dumps(record, ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def write_fixture(directory, frames):
    """Create supplied arrays and fitted objects as a teammate would export them."""
    directory.mkdir(parents=True)
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2),
                                sublinear_tf=True, lowercase=True)
    training_words = vectorizer.fit_transform(frames["train"].text)
    svd = TruncatedSVD(n_components=100, random_state=450)
    training_reduced = svd.fit_transform(training_words)
    scaler = StandardScaler().fit(training_reduced)
    for split in SPLITS:
        if split == "train":
            reduced = training_reduced
        else:
            reduced = svd.transform(vectorizer.transform(frames[split].text))
        values = scaler.transform(reduced).astype(np.float32)
        np.savez_compressed(directory / f"{split}_reduced.npz", features=values,
                            ids=np.asarray(frames[split].id.tolist(), dtype=str))
    joblib.dump({"vectorizer": vectorizer, "svd": svd, "scaler": scaler,
                 "label_names": LABEL_NAMES.copy()}, directory / "preprocessing.joblib")
    metadata = {"mode": "GOEMOTIONS", "data_signature": frame_signature(frames),
                "label_names": LABEL_NAMES, "split_sizes": SPLIT_COUNTS,
                "feature_config": FEATURE_CONFIGURATION}
    configuration = {"mode": "GOEMOTIONS", "data_signature": metadata["data_signature"],
                     "label_names": LABEL_NAMES, "dataset_revision": "synthetic-fixture",
                     "features": FEATURE_CONFIGURATION, "final_test": False,
                     "author": "Synthetic_Input_Test"}
    (directory / "handoff_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (directory / "run_config.json").write_text(json.dumps(configuration), encoding="utf-8")


class PreprocessingHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.fixture_temporary.cleanup)
        cls.fixture_directory = Path(cls.fixture_temporary.name) / "source_handoff"
        cls.original_frames = make_frames()
        write_fixture(cls.fixture_directory, cls.original_frames)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.directory = self.base / "handoff"
        shutil.copytree(self.fixture_directory, self.directory)
        self.frames = {split: frame.copy(deep=True) for split, frame in self.original_frames.items()}
        for frame in self.frames.values():
            frame["labels"] = frame["labels"].map(list)

    def load(self, frames=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return load_preprocessing_handoff(self.directory, canonical_frames=self.frames if frames is None else frames)

    def update_npz(self, split, **changes):
        path = self.directory / f"{split}_reduced.npz"
        with np.load(path, allow_pickle=False) as archive:
            values = {name: archive[name].copy() for name in archive.files}
        values.update(changes)
        np.savez_compressed(path, **values)

    def update_json(self, filename, **changes):
        path = self.directory / filename
        values = json.loads(path.read_text(encoding="utf-8"))
        values.update(changes)
        path.write_text(json.dumps(values), encoding="utf-8")

    def prevent_refits_and_model_imports(self):
        """Fail on fitting or importing a neural model/download path during loading."""
        stack = contextlib.ExitStack()
        for estimator in (TfidfVectorizer, TruncatedSVD, StandardScaler):
            for method in ("fit", "fit_transform"):
                stack.enter_context(mock.patch.object(estimator, method,
                                    side_effect=AssertionError("Supplied preprocessing must not be refitted")))
        actual_import = builtins.__import__

        def import_local_inputs_only(name, *args, **kwargs):
            if name.split(".", 1)[0] in {"torch", "datasets", "plotly"}:
                raise AssertionError(f"Input validation must not import {name}")
            return actual_import(name, *args, **kwargs)

        stack.enter_context(mock.patch("builtins.__import__", side_effect=import_local_inputs_only))
        return stack

    def test_preserves_supplied_arrays_and_recovers_aligned_multilabel_targets_without_fitting(self):
        before_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in self.directory.iterdir()}
        with self.prevent_refits_and_model_imports():
            loaded = self.load()
            reduced = loaded["prepare_reduced"]()
        self.assertEqual(loaded["DATA_SIGNATURE"], frame_signature(self.frames))
        self.assertEqual(loaded["LABEL_NAMES"], LABEL_NAMES)
        self.assertEqual(loaded["FEATURE_CONFIG"], FEATURE_CONFIGURATION)
        for split in SPLITS:
            with np.load(self.directory / f"{split}_reduced.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(reduced[split], archive["features"])
                self.assertEqual(loaded["frames"][split].id.tolist(), archive["ids"].tolist())
            self.assertEqual(reduced[split].dtype, np.dtype("float32"))
            expected_targets = np.zeros((SPLIT_COUNTS[split], 28), dtype=np.int64)
            for row, labels in enumerate(self.frames[split].labels):
                expected_targets[row, labels] = 1
            np.testing.assert_array_equal(loaded["Y"][split], expected_targets)
        self.assertEqual(loaded["frames"]["train"].iloc[0].id, "000001")
        self.assertEqual(np.flatnonzero(loaded["Y"]["train"][0]).tolist(), [0, 7])
        provenance = loaded["NEURAL_PREPROCESSING_PROVENANCE"]
        self.assertFalse(provenance["preprocessing_refitted"])
        self.assertTrue(provenance["targets_recovered_by_id"])
        self.assertEqual(provenance["sha256"], before_hashes)
        self.assertEqual(before_hashes, {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in self.directory.iterdir()})
        self.assertNotIn("RUNS", loaded)
        self.assertNotIn("predictions", loaded)

    def test_source_row_order_does_not_change_supplied_feature_target_alignment(self):
        shuffled = {split: frame.sample(frac=1, random_state=17).reset_index(drop=True)
                    for split, frame in self.frames.items()}
        loaded = self.load(shuffled)
        for split in SPLITS:
            self.assertEqual(loaded["frames"][split].id.tolist(), self.frames[split].id.tolist())
            for row, labels in enumerate(self.frames[split].labels):
                np.testing.assert_array_equal(np.flatnonzero(loaded["Y"][split][row]), sorted(labels))

    def test_preserves_display_case_and_replays_validation_features_only(self):
        original_transform = TfidfVectorizer.transform
        transformed_texts = []

        def record_transform(vectorizer, texts):
            comments = list(texts)
            transformed_texts.extend(comments)
            return original_transform(vectorizer, comments)

        with mock.patch.object(TfidfVectorizer, "transform", autospec=True, side_effect=record_transform):
            loaded = self.load()
        expected = [" ".join(text.split()) for text in self.frames["validation"].text]
        self.assertEqual(transformed_texts, expected)
        self.assertEqual(loaded["frames"]["validation"].text.tolist(), expected)
        self.assertIn("I FEEL Admiration", loaded["frames"]["validation"].iloc[0].text)
        self.assertTrue(loaded["vectorizer"].lowercase)
        self.assertLessEqual(loaded["NEURAL_PREPROCESSING_PROVENANCE"]["validation_feature_max_absolute_error"], 1e-5)

    def test_changed_case_or_labels_cannot_reuse_the_original_data_signature(self):
        for changed_field in ("case", "labels"):
            with self.subTest(field=changed_field):
                changed = {split: frame.copy(deep=True) for split, frame in self.frames.items()}
                if changed_field == "case":
                    changed["train"]["text"] = changed["train"].text.str.lower()
                else:
                    changed["train"].at[0, "labels"] = [27]
                with self.assertRaisesRegex(ValueError, "data signature"):
                    self.load(changed)

    def test_rejects_unknown_duplicate_blank_or_nonstring_feature_ids(self):
        path = self.directory / "validation_reduced.npz"
        with np.load(path, allow_pickle=False) as archive:
            original = archive["ids"].copy()
        for problem in ("unknown", "duplicate", "blank", "numeric"):
            with self.subTest(problem=problem):
                ids = original.copy()
                if problem == "unknown":
                    ids[0] = "missing_id"
                elif problem == "duplicate":
                    ids[0] = ids[1]
                elif problem == "blank":
                    ids[0] = " "
                else:
                    ids = np.arange(len(ids))
                self.update_npz("validation", ids=ids)
                with self.assertRaises(ValueError):
                    self.load()

    def test_rejects_reordered_handoff_rows_with_a_stale_signature(self):
        with np.load(self.directory / "validation_reduced.npz", allow_pickle=False) as archive:
            features, ids = archive["features"].copy(), archive["ids"].copy()
        order = np.arange(len(ids))[::-1]
        self.update_npz("validation", features=features[order], ids=ids[order])
        with self.assertRaisesRegex(ValueError, "data signature"):
            self.load()

    def test_rejects_nonfinite_wrong_width_or_nonfloat32_features(self):
        with np.load(self.directory / "train_reduced.npz", allow_pickle=False) as archive:
            original = archive["features"].copy()
        for problem in ("nan", "inf", "width", "dtype"):
            with self.subTest(problem=problem):
                values = original.copy()
                if problem in ("nan", "inf"):
                    values[0, 0] = np.nan if problem == "nan" else np.inf
                elif problem == "width":
                    values = values[:, :-1]
                else:
                    values = values.astype(np.float64)
                self.update_npz("train", features=values)
                with self.assertRaisesRegex(ValueError, "finite float32 features"):
                    self.load()

    def test_rejects_validation_feature_rows_swapped_independently_of_ids(self):
        with np.load(self.directory / "validation_reduced.npz", allow_pickle=False) as archive:
            values = archive["features"].copy()
        self.assertFalse(np.array_equal(values[0], values[1]))
        values[[0, 1]] = values[[1, 0]]
        self.update_npz("validation", features=values)
        with self.assertRaisesRegex(ValueError, "reproduce.*validation features"):
            self.load()

    def test_rejects_wrong_official_mapping_or_disagreeing_manifests(self):
        original_meta = (self.directory / "handoff_metadata.json").read_text()
        original_config = (self.directory / "run_config.json").read_text()
        for problem in ("label_order", "signature", "features"):
            with self.subTest(problem=problem):
                (self.directory / "handoff_metadata.json").write_text(original_meta)
                (self.directory / "run_config.json").write_text(original_config)
                if problem == "label_order":
                    reordered = LABEL_NAMES[::-1]
                    self.update_json("handoff_metadata.json", label_names=reordered)
                    self.update_json("run_config.json", label_names=reordered)
                elif problem == "signature":
                    self.update_json("run_config.json", data_signature="0" * 64)
                else:
                    self.update_json("run_config.json", features={**FEATURE_CONFIGURATION, "seed": 451})
                with self.assertRaises(ValueError):
                    self.load()

    def test_rejects_saved_estimator_settings_or_labels_that_disagree_with_metadata(self):
        path = self.directory / "preprocessing.joblib"
        original = path.read_bytes()
        for problem in ("labels", "svd_seed", "scaler_width"):
            with self.subTest(problem=problem):
                path.write_bytes(original)
                objects = joblib.load(path)
                if problem == "labels":
                    objects["label_names"] = LABEL_NAMES[::-1]
                elif problem == "svd_seed":
                    objects["svd"].random_state = 451
                else:
                    objects["scaler"].n_features_in_ = 99
                joblib.dump(objects, path)
                with self.assertRaisesRegex(ValueError, "(label order|settings differ)"):
                    self.load()

    def test_rejects_duplicate_canonical_ids_and_cross_split_id_reuse(self):
        duplicated = {split: frame.copy(deep=True) for split, frame in self.frames.items()}
        duplicated["train"] = pd.concat([duplicated["train"], duplicated["train"].iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "source dataset split"):
            self.load(duplicated)

        # A supplied row cannot claim the same source comment in two partitions.
        overlap = {split: frame.copy(deep=True) for split, frame in self.frames.items()}
        train_id = overlap["train"].iloc[0].id
        overlap["test"].at[0, "id"] = train_id
        ids = overlap["test"].id.to_numpy(dtype=str)
        self.update_npz("test", ids=ids)
        with self.assertRaisesRegex(ValueError, "overlap across"):
            self.load(overlap)

    def test_reports_an_incompatible_saved_sklearn_version_before_replaying_features(self):
        version_error = InconsistentVersionWarning(estimator_name="TfidfVectorizer",
                             current_sklearn_version="1.6.1", original_sklearn_version="0.0")
        with mock.patch("src.neural_preprocessing.joblib.load", side_effect=version_error):
            with self.assertRaisesRegex(RuntimeError, "restart the kernel"):
                self.load()

    @unittest.skipUnless(importlib.util.find_spec("datasets") is not None, "Workflow checks require datasets installed")
    def test_data_only_workflow_exports_provenance_without_refitting_or_model_results(self):
        def local_handoff(directory):
            return load_preprocessing_handoff(directory, canonical_frames=self.frames)

        previous_directory = Path.cwd()
        with self.prevent_refits_and_model_imports():
            with mock.patch("src.neural_preprocessing.load_preprocessing_handoff", side_effect=local_handoff):
                with contextlib.redirect_stdout(io.StringIO()):
                    namespace = run_neural_workflow(mode="GOEMOTIONS", preprocessing_directory=self.directory,
                                  output_directory=self.base / "outputs", check_data_only=True, final_test=True)
        self.assertEqual(Path.cwd(), previous_directory)
        readiness = json.loads((namespace["OUT"] / "mlp_data_readiness.json").read_text())
        self.assertEqual(readiness["status"], "inputs_validated_model_not_trained")
        self.assertEqual(readiness["data_signature"], frame_signature(self.frames))
        self.assertEqual(readiness["split_counts"], SPLIT_COUNTS)
        self.assertFalse(readiness["final_test_evaluated"])
        self.assertFalse(readiness["preprocessing_handoff"]["preprocessing_refitted"])
        self.assertTrue((namespace["OUT"] / "mlp_preprocessing_provenance.json").exists())
        self.assertEqual(namespace["RUNS"], {})
        self.assertFalse(namespace["FINAL_TEST"])
        self.assertEqual(list(namespace["OUT"].glob("*.pt")), [])
        self.assertEqual(list(namespace["OUT"].glob("*test*.npz")), [])
        self.assertEqual(list(namespace["OUT"].glob("results_*.zip")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
