from __future__ import annotations

import unittest

from respml.config.schema import (
    DataConfig,
    ExperimentConfig,
    LoggingConfig,
    ModelConfig,
    PreprocessingConfig,
    RunConfig,
    TrainingConfig,
    WorkflowConfig,
)
from respml.core.errors import ContractMismatchError
from respml.runtime.defaults import register_default_components
from respml.workflow.graph import validate_component_compatibility


class ModelContractValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_default_components()

    def _base_config(self) -> ExperimentConfig:
        return ExperimentConfig(
            run=RunConfig(
                run_id="contract-ok",
                seed=42,
                task_type="respiratory_classification",
                modality="audio",
            ),
            data=DataConfig(
                source_type="local_csv",
                source_params={"path": "data/fake.csv"},
                dataset_adapter="resp_audio_adapter",
                available_fields=["signal", "amplitude", "label"],
                split_ratio={"train": 0.7, "val": 0.15, "test": 0.15},
            ),
            model=ModelConfig(
                model_source="huggingface",
                model_ref="openai/whisper-small",
                model_adapter="hf_audio_adapter",
                model_params={"num_labels": 3},
            ),
            preprocessing=PreprocessingConfig(optional_preprocessors=["noise_reduction"]),
            training=TrainingConfig(),
            workflow=WorkflowConfig(),
            logging=LoggingConfig(),
        )

    def test_hf_audio_contract_valid(self) -> None:
        cfg = self._base_config()
        validate_component_compatibility(cfg)

    def test_hf_audio_contract_missing_data_fields(self) -> None:
        cfg = self._base_config()
        cfg.data.available_fields = ["signal"]
        with self.assertRaises(ContractMismatchError) as ctx:
            validate_component_compatibility(cfg)
        self.assertIn("missing data fields", str(ctx.exception))

    def test_custom_model_required_fields(self) -> None:
        cfg = self._base_config()
        cfg.model.model_source = "custom"
        cfg.model.model_adapter = "custom_model_adapter"
        cfg.model.model_params = {
            "required_input_fields": ["spo2", "rr"],
            "required_preprocessors": ["tabular_zscore"],
        }
        cfg.run.modality = "tabular"
        cfg.data.available_fields = ["spo2", "rr", "age"]
        cfg.preprocessing.optional_preprocessors = []

        validate_component_compatibility(cfg)


if __name__ == "__main__":
    unittest.main()
