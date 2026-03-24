from __future__ import annotations

import unittest
from unittest.mock import patch

from respml.config.loader import load_experiment_config
from respml.runtime.defaults import register_default_components
from respml.workflow.graph import execute_workflow


class MultiModelWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_default_components()

    def test_multi_model_train_and_evaluate(self) -> None:
        config = load_experiment_config("configs/multi_model_example.yaml")
        state = execute_workflow(config)

        self.assertIn("multi_model_training", state)
        self.assertIn("multi_model_evaluation", state)

        trained = state["multi_model_training"]
        self.assertGreaterEqual(len(trained), 6)

        eval_block = state["multi_model_evaluation"]
        self.assertIn("per_model_metrics", eval_block)
        self.assertIn("ensemble", eval_block)
        self.assertEqual(eval_block["ensemble"]["mode"], "weighted_voting")

    def test_continue_on_error_preserves_partial_results(self) -> None:
        config = load_experiment_config("configs/multi_model_example.yaml")
        nodes = config.workflow.nodes
        for node in nodes:
            if node.node_type == "multi_model_train":
                node.params["models"].append(
                    {
                        "model_id": "bad_model",
                        "model_source": "custom",
                        "model_ref": "bad",
                        "model_adapter": "does_not_exist",
                    }
                )
                node.params["continue_on_error"] = True

        state = execute_workflow(config)
        self.assertIn("multi_model_errors", state)
        self.assertIn("bad_model", state["multi_model_errors"])
        self.assertGreaterEqual(len(state.get("multi_model_training", {})), 6)

    def test_single_model_transformers_backend_path(self) -> None:
        config = load_experiment_config("configs/multi_model_example.yaml")
        nodes = config.workflow.nodes
        for node in nodes:
            if node.node_type != "multi_model_train":
                continue
            for model_def in node.params.get("models", []):
                if model_def.get("model_id") == "hf_audio_small":
                    model_def.setdefault("model_params", {})["backend_mode"] = "transformers"
                elif str(model_def.get("model_source", "")).strip().lower() == "huggingface":
                    model_def.setdefault("model_params", {})["backend_mode"] = "heuristic"

        classifier_calls: list[dict[str, object]] = []

        def fake_pipeline_loader(task: str, model_ref: str, model_path: str | None):
            self.assertEqual(task, "audio-classification")
            self.assertEqual(model_ref, "openai/whisper-small")
            self.assertEqual(model_path, "/tmp/mock-model")

            def _classifier(model_input):
                classifier_calls.append({"task": task, "input": model_input})
                return [{"label": "positive", "score": 0.91}, {"label": "negative", "score": 0.09}]

            return _classifier

        with patch("respml.adapters.respiratory_models._download_hf_model", return_value="/tmp/mock-model"):
            with patch(
                "respml.adapters.respiratory_models._load_transformers_pipeline",
                side_effect=fake_pipeline_loader,
            ):
                state = execute_workflow(config)

        self.assertTrue(classifier_calls)
        self.assertIn("multi_model_evaluation", state)
        self.assertIn("hf_audio_small", state["multi_model_evaluation"]["per_model_metrics"])
        self.assertNotIn("hf_audio_small", state.get("multi_model_errors", {}))


if __name__ == "__main__":
    unittest.main()
