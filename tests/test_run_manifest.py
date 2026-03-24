from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from respml.observability.manifest import build_run_manifest, write_run_manifest


class RunManifestTests(unittest.TestCase):
    def test_build_and_write_run_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "datasets"
            dataset_dir.mkdir(parents=True, exist_ok=True)
            dataset_manifest = dataset_dir / "dataset_manifest.json"
            dataset_manifest.write_text("{}", encoding="utf-8")

            config = {
                "run": {"run_id": "r1", "task_type": "resp", "modality": "audio"},
                "model": {
                    "model_source": "huggingface",
                    "model_ref": "openai/whisper-small",
                    "model_adapter": "hf_audio_adapter",
                },
                "acquisition": {
                    "provider": "local",
                    "dataset_id": "icbhi_2017",
                    "source_ref": "",
                    "target_dir": str(dataset_dir),
                },
            }
            state = {
                "preprocessing": {"chain": ["audio_feature_extractor"]},
                "training": {"loss": 0.1},
                "evaluation": {"metrics": {"accuracy": 1.0}},
                "checkpoint": {"path": "artifacts/checkpoints/r1.json"},
                "events": [{"node": "train", "status": "trained"}],
            }

            manifest = build_run_manifest(config, state)
            self.assertEqual(manifest["run"]["run_id"], "r1")
            self.assertEqual(manifest["acquisition"]["dataset_manifest_path"], str(dataset_manifest))

            out_path = write_run_manifest(tmp, "r1", manifest)
            self.assertTrue(Path(out_path).exists())

            loaded = json.loads(Path(out_path).read_text(encoding="utf-8"))
            self.assertEqual(loaded["run"]["run_id"], "r1")


if __name__ == "__main__":
    unittest.main()
