from __future__ import annotations

import unittest

from respml.adapters.custom_model import UserDefinedModelAdapter
from respml.config.schema import (
    DataConfig,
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
from respml.workflow.graph import execute_workflow, validate_component_compatibility


class EngineAndCustomAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_default_components()

    def test_user_defined_model_adapter_imports_delegate(self) -> None:
        adapter = UserDefinedModelAdapter(
            {
                "model_class_path": "tests.user_model_fixture:FixtureUserModel",
                "model_init": {"gain": 1.2},
            }
        )
        self.assertEqual(adapter.required_preprocessors(), ["tabular_zscore"])
        self.assertEqual(adapter.required_input_fields(), {"spo2", "rr"})

    def test_workflow_train_node_uses_engine(self) -> None:
        config = ExperimentConfig(
            run=RunConfig(
                run_id="engine-run",
                seed=42,
                task_type="respiratory_risk",
                modality="tabular",
            ),
            data=DataConfig(
                source_type="local_csv",
                source_params={"path": "data/fake.csv"},
                dataset_adapter="resp_tab_adapter",
                available_fields=["spo2", "rr", "age"],
                split_ratio={"train": 0.7, "val": 0.15, "test": 0.15},
            ),
            model=ModelConfig(
                model_source="custom",
                model_ref="local",
                model_adapter="user_defined_model_adapter",
                model_params={
                    "model_class_path": "tests.user_model_fixture:FixtureUserModel",
                    "model_init": {"gain": 1.0},
                },
            ),
            preprocessing=PreprocessingConfig(optional_preprocessors=[]),
            training=TrainingConfig(engine="pytorch", epochs=2, batch_size=2),
            workflow=WorkflowConfig(
                mode="linear",
                nodes=[
                    WorkflowNodeConfig(id="validate", node_type="validate", params={}),
                    WorkflowNodeConfig(id="train", node_type="train", params={"epochs": 2}),
                ],
            ),
            logging=LoggingConfig(),
        )

        validate_component_compatibility(config)
        state = execute_workflow(config)

        self.assertIn("training", state)
        self.assertEqual(state["training"]["engine"], "pytorch")
        self.assertEqual(state["training"]["epochs"], 2)
        self.assertIn("history", state["training"])
        self.assertEqual(len(state["training"]["history"]), 2)


if __name__ == "__main__":
    unittest.main()
