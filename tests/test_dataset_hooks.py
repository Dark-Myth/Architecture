from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from respml.config.schema import (
    DataConfig,
    DatasetAcquisitionConfig,
    ExperimentConfig,
    LoggingConfig,
    ModelConfig,
    PreprocessingConfig,
    RunConfig,
    TrainingConfig,
    WorkflowConfig,
)
from respml.core.interfaces import DatasetHook
from respml.core.registry import dataset_hook_registry
from respml.data.manager import DatasetManager
from respml.runtime.defaults import register_default_components


class OverrideSourceRefHook(DatasetHook):
    def __init__(self, params: dict | None = None) -> None:
        del params

    @property
    def hook_name(self) -> str:
        return "override_source"

    def run(self, payload: dict[str, str]) -> dict[str, str]:
        payload = dict(payload)
        payload["source_ref"] = payload.get("options", {}).get("override_source_ref", payload["source_ref"])
        return payload


class DatasetHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_default_components()
        dataset_hook_registry.register("override_source", OverrideSourceRefHook, overwrite=True)

    def test_pre_download_hook_overrides_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source_a = Path(tmp) / "source_a"
            source_b = Path(tmp) / "source_b"
            source_a.mkdir()
            source_b.mkdir()
            (source_a / "a.txt").write_text("a", encoding="utf-8")
            (source_b / "b.txt").write_text("b", encoding="utf-8")

            target = Path(tmp) / "target"

            config = ExperimentConfig(
                run=RunConfig(
                    run_id="hook-run",
                    seed=3,
                    task_type="resp",
                    modality="audio",
                ),
                data=DataConfig(
                    source_type="local",
                    source_params={},
                    dataset_adapter="resp_audio_adapter",
                    available_fields=["signal", "amplitude"],
                    split_ratio={"train": 0.7, "val": 0.15, "test": 0.15},
                ),
                acquisition=DatasetAcquisitionConfig(
                    provider="local",
                    source_ref=str(source_a),
                    target_dir=str(target),
                    required_files=["b.txt"],
                    hooks={"pre_download": ["override_source"]},
                    options={"copy": True, "override_source_ref": str(source_b)},
                ),
                model=ModelConfig(
                    model_source="custom",
                    model_ref="local",
                    model_adapter="custom_model_adapter",
                    model_params={},
                ),
                preprocessing=PreprocessingConfig(),
                training=TrainingConfig(),
                workflow=WorkflowConfig(),
                logging=LoggingConfig(),
            )

            result = DatasetManager().download_from_config(config)
            self.assertIn("b.txt", result["downloaded_files"])
            self.assertTrue((target / "b.txt").exists())


if __name__ == "__main__":
    unittest.main()
