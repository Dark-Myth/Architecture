from __future__ import annotations

import unittest
from unittest.mock import patch

from respml.adapters.respiratory_models import (
    CustomMultimodalFusionAdapter,
    CustomRespAudioCnnAdapter,
    CustomTabularRiskAdapter,
    HFRespAudioSmallAdapter,
)
from respml.core.contracts import Batch, Sample
from respml.core.errors import ContractMismatchError


class RespiratoryAdapterTests(unittest.TestCase):
    def test_hf_adapter_heuristic_mode_skips_download(self) -> None:
        adapter = HFRespAudioSmallAdapter({"model_ref": "openai/whisper-small", "backend_mode": "heuristic"})
        meta = adapter.contract_metadata()
        self.assertIn("hf_loaded", meta)
        self.assertFalse(meta["hf_loaded"])
        self.assertEqual(meta["backend_mode"], "heuristic")

    def test_hf_adapter_invalid_backend_mode_fails(self) -> None:
        with self.assertRaises(ContractMismatchError):
            HFRespAudioSmallAdapter({"model_ref": "openai/whisper-small", "backend_mode": "invalid_mode"})

    def test_hf_adapter_snapshot_mode_marks_loaded(self) -> None:
        with patch("respml.adapters.respiratory_models._download_hf_model", return_value="/tmp/mock-model"):
            adapter = HFRespAudioSmallAdapter({"model_ref": "openai/whisper-small", "backend_mode": "snapshot"})

        meta = adapter.contract_metadata()
        self.assertTrue(meta["hf_loaded"])
        self.assertEqual(meta["hf_model_path"], "/tmp/mock-model")

    def test_custom_tabular_predict_emits_score(self) -> None:
        adapter = CustomTabularRiskAdapter({})
        preds = adapter.predict(
            Batch(items=[Sample(id="s1", features={"age": 67, "spo2": 88, "rr": 27}, label=1)], modality="tabular"),
            context=None,  # type: ignore[arg-type]
        )
        self.assertEqual(len(preds), 1)
        self.assertIn("score", preds[0].outputs)

    def test_custom_audio_and_fusion_predict(self) -> None:
        audio = CustomRespAudioCnnAdapter({})
        fusion = CustomMultimodalFusionAdapter({})

        sample = Sample(
            id="x1",
            features={"signal_mean": 0.35, "signal_len": 2000, "amplitude": 1.2, "age": 60, "spo2": 90, "rr": 24},
            label=1,
        )

        audio_pred = audio.predict(Batch(items=[sample], modality="audio"), context=None)  # type: ignore[arg-type]
        fusion_pred = fusion.predict(Batch(items=[sample], modality="multimodal"), context=None)  # type: ignore[arg-type]

        self.assertIn("score", audio_pred[0].outputs)
        self.assertIn("score", fusion_pred[0].outputs)


if __name__ == "__main__":
    unittest.main()
