from __future__ import annotations

import hashlib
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
from respml.data.downloaders.local import LocalDatasetDownloader
from respml.data.manager import DatasetManager
from respml.data.verify import Sha256DatasetVerifier
from respml.runtime.defaults import register_default_components


class DatasetDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_default_components()

    def test_local_downloader_copies_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source_dir = Path(tmp) / "source"
            source_dir.mkdir()
            (source_dir / "a.txt").write_text("alpha", encoding="utf-8")
            (source_dir / "nested").mkdir()
            (source_dir / "nested" / "b.txt").write_text("beta", encoding="utf-8")

            target_dir = Path(tmp) / "target"
            downloader = LocalDatasetDownloader(params={})
            files = downloader.download(str(source_dir), str(target_dir), {"copy": True})

            self.assertEqual(files, ["a.txt", "nested/b.txt"])
            self.assertTrue((target_dir / "a.txt").exists())
            self.assertTrue((target_dir / "nested" / "b.txt").exists())

    def test_sha256_verifier_detects_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target_dir = Path(tmp)
            data_file = target_dir / "data.txt"
            data_file.write_text("payload", encoding="utf-8")

            verifier = Sha256DatasetVerifier(params={})
            bad_hash = "00" * 32
            result = verifier.verify(
                str(target_dir),
                required_files=["data.txt"],
                expected_hashes={"data.txt": bad_hash},
            )

            self.assertFalse(result["ok"])
            self.assertIn("data.txt", result["hash_mismatches"])

    def test_dataset_manager_local_download_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source_dir = Path(tmp) / "source"
            source_dir.mkdir()
            content = "resp"
            src_file = source_dir / "recording.txt"
            src_file.write_text(content, encoding="utf-8")
            expected = hashlib.sha256(content.encode("utf-8")).hexdigest()

            target_dir = Path(tmp) / "cache"
            config = ExperimentConfig(
                run=RunConfig(
                    run_id="dataset-run",
                    seed=42,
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
                acquisition=DatasetAcquisitionConfig(
                    provider="local",
                    source_ref=str(source_dir),
                    target_dir=str(target_dir),
                    expected_hashes={"recording.txt": expected},
                    required_files=["recording.txt"],
                    hooks={"pre_download": ["noop"], "post_download": []},
                    options={"copy": True},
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
            self.assertEqual(result["provider"], "local")
            self.assertTrue((target_dir / "recording.txt").exists())
            self.assertTrue(Path(result["manifest_path"]).exists())


if __name__ == "__main__":
    unittest.main()
