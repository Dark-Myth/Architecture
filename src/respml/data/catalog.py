from __future__ import annotations

from typing import Any, Mapping

from respml.core.errors import ContractMismatchError
from respml.core.interfaces import DatasetResolver


class BuiltinDatasetCatalog(DatasetResolver):
    """Small built-in catalog for starter respiratory dataset workflows."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        del params
        self._entries: dict[str, dict[str, Any]] = {
            "icbhi_2017": {
                "dataset_id": "icbhi_2017",
                "provider": "local",
                "source_ref": "",
                "required_files": ["README.txt"],
                "description": "ICBHI 2017 respiratory sound challenge dataset (local/manual placement).",
                "modality": "audio",
            },
            "respiratory_audio_hf_template": {
                "dataset_id": "respiratory_audio_hf_template",
                "provider": "huggingface",
                "source_ref": "your-org/respiratory-audio-dataset",
                "required_files": [],
                "description": "Template for HF-hosted respiratory audio dataset mirrors.",
                "modality": "audio",
            },
            "respiratory_audio_mock": {
                "dataset_id": "respiratory_audio_mock",
                "provider": "huggingface_respiratory",
                "source_ref": "mock",
                "required_files": [],
                "description": "Local mock respiratory audio dataset for offline testing.",
                "modality": "audio",
            },
            "respiratory_multimodal_mock": {
                "dataset_id": "respiratory_multimodal_mock",
                "provider": "huggingface_respiratory",
                "source_ref": "mock_multimodal",
                "required_files": [],
                "description": "Local mock multimodal respiratory dataset with audio + clinical features.",
                "modality": "multimodal",
            },
        }

    def list_datasets(self) -> list[Mapping[str, Any]]:
        return [self._entries[key] for key in sorted(self._entries)]

    def resolve(self, dataset_id: str, context: Mapping[str, Any]) -> Mapping[str, Any]:
        del context
        key = dataset_id.strip().lower()
        entry = self._entries.get(key)
        if entry is None:
            options = ", ".join(sorted(self._entries))
            raise ContractMismatchError(f"Unknown dataset_id '{dataset_id}'. Available: {options}")
        return dict(entry)
