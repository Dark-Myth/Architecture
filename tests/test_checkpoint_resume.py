from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from respml.checkpoint.store import load_checkpoint, save_checkpoint
from respml.config.schema import (
    CheckpointConfig,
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


class CheckpointResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_default_components()

    def test_checkpoint_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            payload = {"value": 1, "nested": {"ok": True}}
            path = save_checkpoint(tmp, "run-a", payload, "run-a.json")
            data = load_checkpoint(path)

            self.assertEqual(data["run_id"], "run-a")
            self.assertEqual(data["payload"], payload)

    def test_resume_then_train_creates_new_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seed_path = save_checkpoint(
                tmp,
                "seed-run",
                {
                    "training": {"epochs": 1, "loss": 0.3},
                    "preprocessing": {"chain": ["passthrough"]},
                },
                "seed-run.checkpoint.json",
            )

            output_dir = Path(tmp) / "new"
            cfg = ExperimentConfig(
                run=RunConfig(
                    run_id="resume-run",
                    seed=2,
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
                acquisition=DatasetAcquisitionConfig(provider="local", source_ref="", target_dir=str(output_dir)),
                model=ModelConfig(
                    model_source="custom",
                    model_ref="local",
                    model_adapter="custom_model_adapter",
                    model_params={"required_input_fields": ["spo2", "rr"]},
                ),
                preprocessing=PreprocessingConfig(optional_preprocessors=["tabular_zscore"]),
                training=TrainingConfig(engine="pytorch", epochs=2, batch_size=2),
                evaluation=EvaluationConfig(enabled=True, threshold=0.5),
                checkpoint=CheckpointConfig(
                    enabled=True,
                    target_dir=str(output_dir),
                    file_name="resume-run.checkpoint.json",
                    resume_from=str(seed_path),
                ),
                workflow=WorkflowConfig(
                    mode="linear",
                    nodes=[
                        WorkflowNodeConfig(id="resume", node_type="resume", params={}),
                        WorkflowNodeConfig(id="train", node_type="train", params={"epochs": 2}),
                        WorkflowNodeConfig(id="evaluate", node_type="evaluate", params={"split": "test"}),
                    ],
                ),
                logging=LoggingConfig(),
            )

            state = execute_workflow(cfg)
            self.assertIn("resume", state)
            self.assertTrue(state["resume"]["enabled"])
            self.assertEqual(state["resume"]["path"], str(seed_path))

            self.assertIn("checkpoint", state)
            checkpoint_path = state["checkpoint"]["path"]
            self.assertTrue(Path(checkpoint_path).exists())

            loaded = load_checkpoint(checkpoint_path)
            self.assertEqual(loaded["run_id"], "resume-run")
            self.assertIn("training", loaded["payload"])


if __name__ == "__main__":
    unittest.main()
