from __future__ import annotations

import unittest

from respml.config.schema import (
    DataConfig,
    DatasetAcquisitionConfig,
    EvaluationConfig,
    ExperimentConfig,
    LoggingConfig,
    ModelConfig,
    PreprocessingConfig,
    RunConfig,
    TrainingConfig,
    WorkflowConfig,
    WorkflowNodeConfig,
)
from respml.runtime.defaults import register_default_components
from respml.workflow.graph import execute_workflow


class EvaluationAndSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_default_components()

    def test_evaluate_node_outputs_metrics_and_safety(self) -> None:
        config = ExperimentConfig(
            run=RunConfig(
                run_id="eval-run",
                seed=13,
                task_type="respiratory_classification",
                modality="tabular",
            ),
            data=DataConfig(
                source_type="local",
                source_params={},
                dataset_adapter="resp_tab_adapter",
                available_fields=["age", "spo2", "rr"],
                split_ratio={"train": 0.7, "val": 0.15, "test": 0.15},
            ),
            acquisition=DatasetAcquisitionConfig(provider="local", source_ref="", target_dir="artifacts/datasets/test"),
            model=ModelConfig(
                model_source="custom",
                model_ref="local",
                model_adapter="custom_model_adapter",
                model_params={"required_input_fields": ["spo2", "rr"]},
            ),
            preprocessing=PreprocessingConfig(optional_preprocessors=["tabular_zscore"]),
            training=TrainingConfig(engine="pytorch", epochs=2, batch_size=2),
            evaluation=EvaluationConfig(enabled=True, threshold=0.5),
            workflow=WorkflowConfig(
                mode="linear",
                nodes=[
                    WorkflowNodeConfig(id="validate", node_type="validate", params={}),
                    WorkflowNodeConfig(id="train", node_type="train", params={"epochs": 2}),
                    WorkflowNodeConfig(
                        id="evaluate",
                        node_type="evaluate",
                        params={"split": "test", "evaluator": "classification_basic"},
                    ),
                ],
            ),
            logging=LoggingConfig(),
        )

        state = execute_workflow(config)
        self.assertIn("evaluation", state)
        self.assertIn("metrics", state["evaluation"])
        self.assertIn("safety", state["evaluation"])
        self.assertIn("accuracy", state["evaluation"]["metrics"])

    def test_evaluate_node_respects_disabled_flag(self) -> None:
        config = ExperimentConfig(
            run=RunConfig(
                run_id="eval-off-run",
                seed=8,
                task_type="respiratory_classification",
                modality="audio",
            ),
            data=DataConfig(
                source_type="local",
                source_params={},
                dataset_adapter="resp_audio_adapter",
                available_fields=["signal", "amplitude"],
                split_ratio={"train": 0.7, "val": 0.15, "test": 0.15},
            ),
            acquisition=DatasetAcquisitionConfig(provider="local", source_ref="", target_dir="artifacts/datasets/test2"),
            model=ModelConfig(
                model_source="huggingface",
                model_ref="openai/whisper-small",
                model_adapter="hf_audio_adapter",
                model_params={},
            ),
            preprocessing=PreprocessingConfig(optional_preprocessors=[]),
            training=TrainingConfig(engine="pytorch", epochs=1, batch_size=2),
            evaluation=EvaluationConfig(enabled=False, threshold=0.5),
            workflow=WorkflowConfig(
                mode="linear",
                nodes=[
                    WorkflowNodeConfig(id="train", node_type="train", params={"epochs": 1}),
                    WorkflowNodeConfig(id="evaluate", node_type="evaluate", params={"split": "test"}),
                ],
            ),
            logging=LoggingConfig(),
        )

        state = execute_workflow(config)
        self.assertEqual(state.get("evaluation"), {"enabled": False})


if __name__ == "__main__":
    unittest.main()
