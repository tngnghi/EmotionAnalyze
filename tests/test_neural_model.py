"""Check the neural workspace without downloading data or changing shared files.

Run from the repository root:
    python -m unittest discover -s tests -p test_neural_model.py -v

NumPy, pandas, and scikit-learn are required. The real training and checkpoint
tests are skipped when PyTorch is not installed; no fake PyTorch is used.
All generated artifacts live in temporary directories.
"""

import contextlib
import importlib.util
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler


# Keep the test dimensions and data independent of the source's constants.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = PROJECT_ROOT / "src" / "neural_model.py"
RANDOM_SEED = 450
LABEL_COUNT = 28
FEATURE_COUNT = 100
TRAIN_COUNT = 140
VALIDATION_COUNT = 32
TEST_COUNT = 24
TRAINING_EPOCHS = 2
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None

LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral",
]


def make_synthetic_inputs():
    """Create labeled arrays and ordered frames; these are not research results."""
    random_generator = np.random.default_rng(RANDOM_SEED)
    counts = {"train": TRAIN_COUNT, "validation": VALIDATION_COUNT, "test": TEST_COUNT}
    features, targets, frames = {}, {}, {}
    for split, count in counts.items():
        # Every row has one label, and selected rows have a second emotion.
        row_numbers = np.arange(count)
        first_labels = row_numbers % LABEL_COUNT
        labels = np.zeros((count, LABEL_COUNT), dtype=np.float32)
        labels[row_numbers, first_labels] = 1
        mixed_rows = row_numbers[row_numbers % 4 == 0]
        labels[mixed_rows, (first_labels[mixed_rows] + 5) % LABEL_COUNT] = 1

        # A small numerical signal lets the real trainer exercise valid gradients.
        values = random_generator.normal(0, 0.1, size=(count, FEATURE_COUNT))
        values = values.astype(np.float32)
        values[:, :LABEL_COUNT] += labels
        features[split] = values
        targets[split] = labels

        # Distinct tokens provide enough training vocabulary for real SVD100 tests.
        rows = []
        for row_number in row_numbers:
            indices = np.flatnonzero(labels[row_number]).tolist()
            emotion_text = " and ".join(LABEL_NAMES[index] for index in indices)
            identifier = f"synthetic_{split}_{row_number:04d}"
            text = f"I feel {emotion_text} about marker_{identifier} and topic_{row_number % 11}."
            rows.append({"id": identifier, "text": text, "labels": indices})
        frames[split] = pd.DataFrame(rows)
    return features, targets, frames


def execute_source(namespace, filename=SOURCE_PATH):
    """Execute a notebook-oriented script in a prepared, isolated namespace."""
    source = Path(filename).read_text(encoding="utf-8")
    code = compile(source, str(filename), "exec")
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code, namespace)
    return namespace


def make_namespace(output_directory):
    """Load definitions with both experiment blocks disabled and no Torch import."""
    features, targets, frames = make_synthetic_inputs()
    namespace = {
        "__name__": "neural_workspace_under_test",
        "__file__": str(SOURCE_PATH),
        "np": np, "pd": pd, "time": time, "f1_score": f1_score,
        "RUN_MLP": False, "RUN_REDUCED_LR": False, "FINAL_TEST": False,
        "MODE": "DEMO", "SEED": RANDOM_SEED, "EPOCHS": TRAINING_EPOCHS,
        "LABEL_NAMES": LABEL_NAMES.copy(), "Y": targets, "frames": frames,
        "OUT": Path(output_directory), "RUNS": {}, "LIVE": {}, "HISTORIES": {},
        "RUN_ID": "synthetic_neural_unit_test", "AUTHOR": "neural_test",
        "DATA_SIGNATURE": "synthetic-neural-tests-only",
        "NGRAM_RANGE": (1, 2), "MAX_FEATURES": 20_000,
        "SVD_COMPONENTS": FEATURE_COUNT,
    }
    execute_source(namespace)
    return namespace, features


class NeuralInputTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.namespace, self.features = make_namespace(self.temporary_directory.name)
        self.validate = self.namespace["mlp_training_inputs"]

    def test_valid_inputs_keep_order_and_convert_to_float32(self):
        # Validation should change representation, not values or example ordering.
        original = self.features["train"].copy()
        self.features["train"] = original.astype(np.float64)
        inputs, targets = self.validate(self.features)
        self.assertEqual(inputs["train"].dtype, np.dtype("float32"))
        self.assertEqual(targets["train"].dtype, np.dtype("float32"))
        np.testing.assert_array_equal(inputs["train"], original)
        np.testing.assert_array_equal(targets["train"], self.namespace["Y"]["train"])

    def test_validation_needs_no_test_features_or_labels(self):
        # Training setup must not accidentally inspect the held-out test arrays.
        del self.features["test"]
        del self.namespace["Y"]["test"]
        inputs, targets = self.validate(self.features)
        self.assertEqual(set(inputs), {"train", "validation"})
        self.assertEqual(set(targets), {"train", "validation"})

    def test_rejects_wrong_or_duplicate_label_columns(self):
        for names in [LABEL_NAMES[:-1], [LABEL_NAMES[0]] * LABEL_COUNT]:
            with self.subTest(names=names):
                self.namespace["LABEL_NAMES"] = names
                with self.assertRaisesRegex(ValueError, "label order"):
                    self.validate(self.features)

    def test_rejects_empty_or_nonmatrix_features(self):
        invalid_features = [np.zeros(FEATURE_COUNT), np.zeros((0, FEATURE_COUNT)),
                            np.zeros((TRAIN_COUNT, 0))]
        for values in invalid_features:
            with self.subTest(shape=values.shape):
                self.features["train"] = values
                with self.assertRaisesRegex(ValueError, "nonempty reduced features"):
                    self.validate(self.features)

    def test_rejects_target_shape_mismatch(self):
        invalid_targets = [np.zeros((TRAIN_COUNT - 1, LABEL_COUNT)),
                           np.zeros((TRAIN_COUNT, LABEL_COUNT - 1))]
        for targets in invalid_targets:
            with self.subTest(shape=targets.shape):
                self.namespace["Y"]["train"] = targets
                with self.assertRaisesRegex(ValueError, "targets must have shape"):
                    self.validate(self.features)

    def test_rejects_nonfinite_features_and_nonbinary_targets(self):
        original_features = self.features["train"].copy()
        original_targets = self.namespace["Y"]["train"].copy()
        for invalid_value in [np.nan, np.inf, -np.inf]:
            with self.subTest(feature_value=invalid_value):
                self.features["train"] = original_features.copy()
                self.features["train"][0, 0] = invalid_value
                with self.assertRaisesRegex(ValueError, "finite.*binary"):
                    self.validate(self.features)

        # Reset features before checking label corruption independently.
        self.features["train"] = original_features
        for invalid_value in [np.nan, 0.5, -1, 2]:
            with self.subTest(target_value=invalid_value):
                self.namespace["Y"]["train"] = original_targets.copy()
                self.namespace["Y"]["train"][0, 0] = invalid_value
                with self.assertRaisesRegex(ValueError, "finite.*binary"):
                    self.validate(self.features)

    def test_rejects_comments_without_any_true_label(self):
        self.namespace["Y"]["validation"][0] = 0
        with self.assertRaisesRegex(ValueError, "at least one label"):
            self.validate(self.features)

    def test_rejects_mismatched_feature_widths(self):
        self.features["validation"] = self.features["validation"][:, :-1]
        with self.assertRaisesRegex(ValueError, "same reduced features"):
            self.validate(self.features)

    def test_real_data_requires_the_proposed_100_features(self):
        self.namespace["MODE"] = "GOEMOTIONS"
        smaller_features = {split: values[:, :-1] for split, values in self.features.items()}
        with self.assertRaisesRegex(ValueError, "100 SVD features"):
            self.validate(smaller_features)

        # Synthetic demonstrations can still use the shared reduced width.
        self.namespace["MODE"] = "DEMO"
        inputs, _ = self.validate(smaller_features)
        self.assertEqual(inputs["train"].shape[1], FEATURE_COUNT - 1)


class NeuralPredictionTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.namespace, _ = make_namespace(self.temporary_directory.name)

        # Use genuine sklearn transformations, fitted only on these training comments.
        training_texts = ["joy and excitement today", "anger and annoyance today",
                          "gratitude for kind help", "fear about a difficult test",
                          "love and caring for family", "sadness after a surprise"]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        sparse_features = self.vectorizer.fit_transform(training_texts)
        self.reducer = TruncatedSVD(n_components=3, random_state=RANDOM_SEED)
        reduced_features = self.reducer.fit_transform(sparse_features)
        self.scaler = StandardScaler().fit(reduced_features)
        self.seen_inputs = []

        # This NumPy callback tests handoff plumbing; actual Torch tests are below.
        def record_scores(values):
            self.seen_inputs.append(values.copy())
            first_feature = values[:, :1]
            probabilities = 1 / (1 + np.exp(-first_feature))
            return np.repeat(probabilities, LABEL_COUNT, axis=1)

        factory = self.namespace["make_mlp_predictor"]
        self.predict = factory(self.vectorizer, self.reducer, self.scaler, record_scores)

    def test_single_comment_is_one_row_and_whitespace_is_normalized(self):
        comment = "  joy\n and\t excitement today  "
        scores = self.predict(comment)
        self.assertEqual(scores.shape, (1, LABEL_COUNT))
        cleaned = ["joy and excitement today"]
        sparse_features = self.vectorizer.transform(cleaned)
        reduced_features = self.reducer.transform(sparse_features)
        expected = self.scaler.transform(reduced_features).astype(np.float32)
        np.testing.assert_allclose(self.seen_inputs[0], expected)
        self.assertEqual(self.seen_inputs[0].dtype, np.dtype("float32"))

    def test_batch_and_duplicate_comments_keep_their_order(self):
        comments = ["anger and annoyance today", "joy and excitement today",
                    "anger and annoyance today"]
        batch_scores = self.predict(comments)
        individual_scores = np.concatenate([self.predict(comment) for comment in comments])
        np.testing.assert_allclose(batch_scores, individual_scores, atol=1e-6)
        np.testing.assert_array_equal(batch_scores[0], batch_scores[2])

    def test_callback_keeps_the_preprocessors_captured_for_its_model(self):
        comments = ["joy and excitement today", "gratitude for kind help"]
        original_scores = self.predict(comments)

        # A later notebook run may replace globals without changing this callback.
        for name in ["vectorizer", "svd", "scaler", "mlp_score"]:
            self.namespace[name] = object()
        repeated_scores = self.predict(comments)
        np.testing.assert_array_equal(repeated_scores, original_scores)

    def test_empty_batch_returns_no_rows_without_scoring(self):
        scores = self.predict([])
        self.assertEqual(scores.shape, (0, LABEL_COUNT))
        self.assertEqual(scores.dtype, np.dtype("float32"))
        self.assertEqual(self.seen_inputs, [])

    def test_blank_or_nonstring_comments_are_rejected(self):
        for comments in ["   ", [""], ["\t\n"], [None], [123]]:
            with self.subTest(comments=comments):
                with self.assertRaisesRegex(ValueError, "nonempty comment strings"):
                    self.predict(comments)


class NeuralRunGuardTests(unittest.TestCase):
    def test_duplicate_mlp_stops_before_preprocessing_or_training(self):
        with tempfile.TemporaryDirectory() as output_directory:
            namespace, _ = make_namespace(output_directory)
            prepare_reduced = mock.Mock(side_effect=AssertionError("Must not start fitting"))
            namespace.update({"RUN_MLP": True,
                              "RUNS": {"mlp_2gram__previous_run": {}},
                              "prepare_reduced": prepare_reduced})
            with self.assertRaisesRegex(ValueError, "NEW run"):
                execute_source(namespace)
            prepare_reduced.assert_not_called()
            self.assertEqual(list(Path(output_directory).iterdir()), [])


class TrackedReducedFeatures(dict):
    """Record which precomputed splits the experiment actually requests."""
    def __init__(self, values):
        super().__init__(values)
        self.requested_splits = []

    def __getitem__(self, split):
        self.requested_splits.append(split)
        return super().__getitem__(split)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed; real training tests skipped")
class NeuralTorchTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.previous_thread_count = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, self.previous_thread_count)
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.namespace, self.features = make_namespace(self.temporary_directory.name)

    def test_real_two_epoch_training_and_saved_checkpoint_contract(self):
        # Train the actual PyTorch implementation on 100 inputs and 28 targets.
        trainer = self.namespace["train_team_mlp"]
        with contextlib.redirect_stdout(io.StringIO()):
            score, history = trainer(self.features)
        self.assertEqual([row["epoch"] for row in history], [1, 2])
        for row in history:
            losses = [row["train_loss"], row["validation_loss"], row["optimization_loss"]]
            self.assertTrue(np.isfinite(losses).all())
            self.assertGreaterEqual(row["epoch_seconds"], 0)

        # Probabilities and score metadata must support the shared evaluator.
        validation_scores = score(self.features["validation"])
        self.assertEqual(validation_scores.shape, (VALIDATION_COUNT, LABEL_COUNT))
        self.assertEqual(validation_scores.dtype, np.dtype("float32"))
        self.assertTrue(np.isfinite(validation_scores).all())
        self.assertTrue(((validation_scores >= 0) & (validation_scores <= 1)).all())
        self.assertEqual(score.training_info["input_dim"], FEATURE_COUNT)
        self.assertEqual(score.training_info["batch_size"], 64)
        self.assertEqual(score.training_info["patience"], 3)
        json.dumps(score.training_info)

        # Reload the public checkpoint with the unchanged dashboard architecture.
        checkpoint_path = Path(self.temporary_directory.name) / "mlp_checkpoint.pt"
        checkpoint = self.torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["input_dim"], FEATURE_COUNT)
        self.assertEqual(checkpoint["label_names"], LABEL_NAMES)
        best_epoch = min(history, key=lambda row: row["validation_loss"])["epoch"]
        self.assertEqual(checkpoint["best_epoch"], best_epoch)
        for value in checkpoint["state_dict"].values():
            self.assertEqual(value.device.type, "cpu")

        nn = self.torch.nn
        restored = nn.Sequential(nn.Linear(FEATURE_COUNT, 128), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, LABEL_COUNT))
        restored.load_state_dict(checkpoint["state_dict"])
        restored.eval()
        validation_tensor = self.torch.from_numpy(self.features["validation"])
        with self.torch.no_grad():
            restored_scores = self.torch.sigmoid(restored(validation_tensor)).numpy()
        np.testing.assert_allclose(validation_scores, restored_scores, atol=1e-5, rtol=1e-5)

        # Scoring must preserve arbitrary row order and support a valid empty batch.
        row_order = [3, 0, 3, 1]
        reordered_scores = score(self.features["validation"][row_order])
        np.testing.assert_allclose(reordered_scores, validation_scores[row_order], atol=1e-5)
        self.assertEqual(score(np.empty((0, FEATURE_COUNT))).shape, (0, LABEL_COUNT))
        with self.assertRaisesRegex(ValueError, "finite reduced features"):
            score(np.zeros((1, FEATURE_COUNT - 1)))

    def test_training_rejects_epochs_outside_the_proposal(self):
        trainer = self.namespace["train_team_mlp"]
        for invalid_epochs in [0, 21, True, 1.5]:
            with self.subTest(epochs=invalid_epochs):
                self.namespace["EPOCHS"] = invalid_epochs
                with self.assertRaisesRegex(ValueError, "integer from 1 to 20"):
                    trainer(self.features)

    def run_registered_experiment(self, final_test):
        # Use the genuine shared feature and registration code with synthetic text.
        execute_source(self.namespace, PROJECT_ROOT / "src" / "features.py")
        reduced_features = self.namespace["prepare_reduced"]()
        tracked_features = TrackedReducedFeatures(reduced_features)
        self.namespace["prepare_reduced"] = lambda: tracked_features
        execute_source(self.namespace, PROJECT_ROOT / "src" / "registration.py")
        self.namespace.update({"RUN_MLP": True, "FINAL_TEST": final_test})
        execute_source(self.namespace)
        experiment_name = "mlp_2gram__" + self.namespace["RUN_ID"]
        return self.namespace["RUNS"][experiment_name], tracked_features, experiment_name

    def test_development_run_gates_test_scores_and_exports(self):
        result, tracked_features, experiment_name = self.run_registered_experiment(False)
        self.assertEqual(set(result["scores"]), {"validation"})
        self.assertNotIn("test", tracked_features.requested_splits)
        output_directory = Path(self.temporary_directory.name)
        self.assertFalse((output_directory / "mlp_reduced_test.npz").exists())
        self.assertTrue((output_directory / "mlp_training_metrics.csv").exists())
        self.assertEqual(len(self.namespace["HISTORIES"][experiment_name]), TRAINING_EPOCHS)

        # Handoff arrays keep matching IDs, targets, and the full emotion order.
        with np.load(output_directory / "mlp_reduced_train.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["X"], dict.__getitem__(tracked_features, "train"))
            np.testing.assert_array_equal(archive["Y"], self.namespace["Y"]["train"])
            self.assertEqual(archive["ids"].tolist(), self.namespace["frames"]["train"].id.tolist())
            self.assertEqual(archive["label_names"].tolist(), LABEL_NAMES)

        # Exercise the team's real live-package exporter and loader, not a fake model.
        comments = self.namespace["frames"]["validation"].text.iloc[:3].tolist()
        original_scores = self.namespace["LIVE"][experiment_name](comments)
        execute_source(self.namespace, PROJECT_ROOT / "src" / "live_artifacts.py")
        with contextlib.redirect_stdout(io.StringIO()):
            self.namespace["save_live_packages"]()
            live_path = output_directory / (experiment_name + "_live.joblib")
            self.namespace["load_live_package"](live_path)
        reloaded_scores = self.namespace["LIVE"][experiment_name](comments)
        np.testing.assert_allclose(reloaded_scores, original_scores, atol=1e-5, rtol=1e-5)

    def test_final_run_includes_test_scores_and_aligned_exports(self):
        result, tracked_features, _ = self.run_registered_experiment(True)
        self.assertEqual(set(result["scores"]), {"validation", "test"})
        self.assertIn("test", tracked_features.requested_splits)
        self.assertEqual(result["scores"]["test"].shape, (TEST_COUNT, LABEL_COUNT))

        output_directory = Path(self.temporary_directory.name)
        with np.load(output_directory / "mlp_reduced_test.npz", allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["X"], dict.__getitem__(tracked_features, "test"))
            np.testing.assert_array_equal(archive["Y"], self.namespace["Y"]["test"])
            self.assertEqual(archive["ids"].tolist(), self.namespace["frames"]["test"].id.tolist())


if __name__ == "__main__":
    unittest.main(verbosity=2)
