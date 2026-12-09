"""Exercise fail-fast setup and, when dependencies exist, the complete saved handoff."""

import importlib.util
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.neural_workflow import NEURAL_PROJECT_ROOT, execute_team_script, run_neural_workflow


FULL_RUN_MODULES = ("numpy", "pandas", "scipy", "sklearn", "joblib",
                    "torch", "plotly", "ipywidgets", "matplotlib")
HAS_FULL_RUNTIME = all(importlib.util.find_spec(name) is not None for name in FULL_RUN_MODULES)


class NeuralWorkflowTests(unittest.TestCase):
    def test_existing_reduced_lr_control_does_not_need_the_linear_workspace(self):
        namespace = {"__name__": "__main__", "AUTHOR": "Control_Test",
                     "RUN_CONFIG_OVERRIDES": {"mode": "DEMO"},
                     "RUN_LR": False, "RUN_SVM": False, "RUN_MLP": False,
                     "RUN_REDUCED_LR": True, "FINAL_TEST": False}
        previous_directory = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                namespace["ARTIFACT_ROOT"] = directory
                os.chdir(NEURAL_PROJECT_ROOT)
                for filename in ("shared_setup.py", "data.py", "features.py", "registration.py", "neural_model.py"):
                    execute_team_script(filename, namespace)
                runs = namespace["RUNS"]
                self.assertEqual(len(runs), 1)
                result = next(iter(runs.values()))
                self.assertEqual(result["scores"]["validation"].shape, (84, 28))
                self.assertNotIn("test", result["scores"])
                self.assertFalse((namespace["OUT"] / "mlp_checkpoint.pt").exists())
        finally:
            os.chdir(previous_directory)

    def test_missing_torch_fails_before_creating_run_outputs(self):
        real_find_spec = importlib.util.find_spec

        def find_without_torch(name, *arguments, **keywords):
            if name == "torch":
                return None
            return real_find_spec(name, *arguments, **keywords)

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "must_not_be_created"
            with patch("src.neural_workflow.importlib.util.find_spec", side_effect=find_without_torch):
                with self.assertRaisesRegex(RuntimeError, "torch"):
                    run_neural_workflow(mode="DEMO", output_directory=output_path)
            self.assertFalse(output_path.exists())

    @unittest.skipUnless(HAS_FULL_RUNTIME, "Full PyTorch/plotting runtime is unavailable")
    def test_two_epoch_demo_produces_verified_portable_handoff(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = run_neural_workflow(mode="DEMO", epochs=2, author="Neural_Test",
                                            output_directory=directory, final_test=False)
            output = namespace["OUT"]
            verification = json.loads((output / "mlp_handoff_check.json").read_text())
            self.assertTrue(verification["result_zip_import"])
            self.assertTrue(verification["live_package_reload"])
            self.assertTrue(verification["raw_text_probability_match"])
            self.assertFalse(verification["final_test_evaluated"])

            for filename in ["mlp_training_curves.png", "mlp_validation_thresholds.csv",
                             "mlp_prediction_timing.csv", "mlp_run_summary.md"]:
                self.assertTrue((output / filename).is_file(), filename)
            self.assertTrue(Path(namespace["archive"]).is_file())
            self.assertFalse((output / "mlp_reduced_test.npz").exists())


if __name__ == "__main__":
    unittest.main()
