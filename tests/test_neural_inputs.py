"""Validate teammate JSONL inputs and the real, untrained readiness workflow.

Run from the repository root with NumPy, pandas, and scikit-learn installed:
    python -m unittest discover -s tests -p test_neural_inputs.py -v

All fixtures are synthetic and all generated files use temporary directories.
These checks never download data, import PyTorch, or claim model-training results.
"""

import builtins
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from src.neural_inputs import load_team_frames
from src.neural_workflow import run_neural_workflow


LABEL_NAMES = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral",
]
SPLITS = ("train", "validation", "test")


def write_jsonl_splits(directory, frames=None, include_label_names=True):
    """Write portable input files without relying on pandas' type inference."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if frames is None:
        frames = {
            "train": [{"id": "000001", "text": "NA", "labels": [17, 13]}],
            "validation": [{"id": "000002", "text": "  Not\t happy\n today  ", "labels": [25]}],
            "test": [{"id": "000003", "text": "A neutral example", "labels": [27]}],
        }
    for split, rows in frames.items():
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (directory / f"{split}.jsonl").write_text(content, encoding="utf-8")
    if include_label_names:
        (directory / "label_names.json").write_text(json.dumps(LABEL_NAMES), encoding="utf-8")


def enough_text_for_svd():
    """Provide 100 real SVD components without pretending this is GoEmotions."""
    frames = {}
    for split, count in (("train", 140), ("validation", 32), ("test", 24)):
        rows = []
        for index in range(count):
            label = index % len(LABEL_NAMES)
            labels = [label]
            if index % 4 == 0:
                labels.append((label + 1) % len(LABEL_NAMES))
            identifier = f"{split}_{index:06d}"
            text = f"  I   express {LABEL_NAMES[label]} about marker_{identifier} and topic_{index % 11}.  "
            rows.append({"id": identifier, "text": text, "labels": labels})
        frames[split] = rows
    return frames


class TeamJsonlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        write_jsonl_splits(self.directory)

    def replace_training_labels(self, labels):
        row = {"id": "000001", "text": "An input example", "labels": labels}
        (self.directory / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    def test_preserves_string_ids_literal_na_and_multilabel_order(self):
        frames = load_team_frames(self.directory, LABEL_NAMES)
        self.assertEqual(set(frames), set(SPLITS))
        self.assertEqual(frames["train"].iloc[0].id, "000001")
        self.assertEqual(frames["train"].iloc[0].text, "NA")
        self.assertEqual(frames["train"].iloc[0].labels, [17, 13])
        self.assertEqual(frames["test"].iloc[0].labels, [27])
        # The adapter preserves original text; shared data.py owns normalization.
        self.assertEqual(frames["validation"].iloc[0].text, "  Not\t happy\n today  ")

    def test_optional_mapping_uses_the_documented_shared_order(self):
        (self.directory / "label_names.json").unlink()
        frames = load_team_frames(self.directory, LABEL_NAMES)
        self.assertEqual(frames["train"].iloc[0].labels, [17, 13])

    def test_rejects_unknown_labels_floats_bools_and_repeated_indices(self):
        invalid_values = ([28], [-1], ["joy"], ["17"], [17.0], [True], [False], [17, 17])
        for labels in invalid_values:
            with self.subTest(labels=labels):
                self.replace_training_labels(labels)
                with self.assertRaisesRegex(ValueError, "distinct integer label IDs 0-27"):
                    load_team_frames(self.directory, LABEL_NAMES)

    def test_rejects_empty_missing_or_nonlist_label_values(self):
        for labels in ([], None, 17, "[17]"):
            with self.subTest(labels=labels):
                self.replace_training_labels(labels)
                with self.assertRaisesRegex(ValueError, "nonempty list"):
                    load_team_frames(self.directory, LABEL_NAMES)

    def test_rejects_missing_split(self):
        (self.directory / "validation.jsonl").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "validation.jsonl"):
            load_team_frames(self.directory, LABEL_NAMES)

    def test_rejects_reordered_mapping_even_with_the_same_label_set(self):
        reordered = LABEL_NAMES.copy()
        reordered[13], reordered[17] = reordered[17], reordered[13]
        (self.directory / "label_names.json").write_text(json.dumps(reordered), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "official label order"):
            load_team_frames(self.directory, LABEL_NAMES)

    def test_rejects_empty_split_or_malformed_json(self):
        split_path = self.directory / "train.jsonl"
        for content, message in (("\n  \n", "no examples"), ("{broken}\n", "invalid JSON")):
            with self.subTest(content=content):
                split_path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_team_frames(self.directory, LABEL_NAMES)

    def test_rejects_missing_fields_and_invalid_id_or_text(self):
        invalid_records = [
            {"id": "example", "text": "A comment"},
            {"id": 123, "text": "A comment", "labels": [17]},
            {"id": "   ", "text": "A comment", "labels": [17]},
            {"id": "example", "text": None, "labels": [17]},
            {"id": "example", "text": "\n\t", "labels": [17]},
        ]
        for record in invalid_records:
            with self.subTest(record=record):
                (self.directory / "train.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_team_frames(self.directory, LABEL_NAMES)


class NeuralReadinessWorkflowTests(unittest.TestCase):
    def run_readiness(self, **kwargs):
        # This is the real sklearn/data workflow. Block optional training/chart/data
        # downloads so an accidental dependency or model run fails immediately.
        actual_import = builtins.__import__

        def import_without_training(name, *args, **keyword_args):
            if name.split(".", 1)[0] in {"torch", "plotly", "datasets"}:
                raise AssertionError(f"Data-only readiness must not import {name}")
            return actual_import(name, *args, **keyword_args)

        previous_directory = Path.cwd()
        with mock.patch("builtins.__import__", side_effect=import_without_training):
            with contextlib.redirect_stdout(io.StringIO()):
                namespace = run_neural_workflow(check_data_only=True, **kwargs)
        self.assertEqual(Path.cwd(), previous_directory)
        return namespace

    def assert_untrained_readiness(self, namespace, mode, counts):
        output = namespace["OUT"]
        readiness = json.loads((output / "mlp_data_readiness.json").read_text(encoding="utf-8"))
        self.assertEqual(readiness["status"], "inputs_validated_model_not_trained")
        self.assertEqual(readiness["mode"], mode)
        self.assertEqual(readiness["split_counts"], counts)
        self.assertEqual(readiness["label_names"], LABEL_NAMES)
        self.assertFalse(readiness["final_test_evaluated"])
        self.assertEqual(readiness["data_signature"], namespace["DATA_SIGNATURE"])
        self.assertEqual(len(readiness["data_signature"]), 64)
        for split, count in counts.items():
            self.assertEqual(readiness["reduced_shapes"][split], [count, 100])
            self.assertEqual(readiness["target_shapes"][split], [count, 28])
            values = namespace["REDUCED"][split]
            self.assertEqual(values.dtype, np.dtype("float32"))
            self.assertTrue(np.isfinite(values).all())
        self.assertTrue((output / "mlp_data_audit.csv").is_file())
        self.assertTrue((output / "mlp_split_overlap.csv").is_file())
        self.assertEqual(namespace["RUNS"], {})
        self.assertEqual(namespace["LIVE"], {})
        self.assertEqual(namespace["HISTORIES"], {})
        self.assertFalse(namespace["RUN_MLP"])
        self.assertFalse(namespace["FINAL_TEST"])
        self.assertFalse((output / "mlp_checkpoint.pt").exists())
        self.assertFalse((output / "mlp_reduced_test.npz").exists())
        self.assertEqual(list(output.glob("*.pt")), [])
        self.assertEqual(list(output.glob("*.joblib")), [])
        self.assertEqual(list(output.glob("results_*.zip")), [])

    def test_demo_prepares_real_svd100_without_training_or_test_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = self.run_readiness(mode="DEMO", output_directory=directory, final_test=True)
            self.assert_untrained_readiness(namespace, "DEMO", {"train": 336, "validation": 84, "test": 84})
            # The SVD100 demo fixture must not amplify numerical-null directions.
            # Real-data training uses the same scaler without synthetic modifications.
            validation_features = namespace["prepare_reduced"]()["validation"]
            self.assertLess(float(np.max(np.abs(validation_features))), 100.0)

    def test_local_jsonl_runs_shared_cleaning_and_svd100_without_huggingface(self):
        # GOEMOTIONS identifies the pipeline contract here; these explicit synthetic
        # fixtures provide no evidence about real-data predictive performance.
        frames = enough_text_for_svd()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            inputs = base / "data"
            write_jsonl_splits(inputs, frames)
            namespace = self.run_readiness(mode="GOEMOTIONS", data_directory=inputs,
                                           output_directory=base / "outputs")
            self.assert_untrained_readiness(namespace, "GOEMOTIONS", {"train": 140, "validation": 32, "test": 24})
            for split, original_rows in frames.items():
                self.assertEqual(namespace["frames"][split].id.tolist(), [row["id"] for row in original_rows])
            expected_text = " ".join(frames["train"][0]["text"].split()).lower()
            self.assertEqual(namespace["frames"]["train"].iloc[0].text, expected_text)
            self.assertEqual(np.flatnonzero(namespace["Y"]["train"][0]).tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
