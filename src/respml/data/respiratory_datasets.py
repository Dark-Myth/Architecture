"""Respiratory disease dataset providers for real public datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from respml.core.errors import ContractMismatchError
from respml.core.contracts import Sample
from respml.data.downloaders.base import BaseDatasetDownloader


class HuggingFaceRespiratoryDownloader(BaseDatasetDownloader):
    """Download respiratory disease datasets from Hugging Face hub."""

    @property
    def provider_name(self) -> str:
        return "huggingface_respiratory"

    def download(self, source_ref: str, target_dir: str, options: Mapping[str, Any] | None = None) -> list[str]:
        """
        Download respiratory dataset from HF.
        source_ref format: 'org/dataset-name' or 'org/dataset-name@revision' or 'mock' for synthetic data
        Common options: use_auth_token (bool), split (str like 'train'), create_mock (bool), num_samples (int)
        """
        opts = dict(options or {})
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)

        # Handle mock datasets
        if str(source_ref).strip().lower().startswith("mock"):
            num_samples = int(opts.get("num_samples", 20))
            return create_mock_respiratory_dataset(target_dir, num_samples=num_samples)

        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ContractMismatchError(
                "HF respiratory datasets require 'datasets' library. Install: pip install datasets"
            ) from exc

        if not source_ref:
            raise ContractMismatchError("source_ref required (format: org/dataset-name)")

        dataset_id = str(source_ref).strip()
        token = opts.get("use_auth_token", None)

        try:
            dataset = load_dataset(dataset_id, token=token, trust_remote_code=True)
        except Exception as exc:
            raise ContractMismatchError(f"Failed to load dataset '{dataset_id}': {exc}") from exc

        manifest_path = target / "dataset_manifest.json"
        splits_meta = {}
        files_written = []

        for split_name, split_data in dataset.items():
            split_path = target / f"{split_name}.jsonl"
            rows_written = 0

            with open(split_path, "w", encoding="utf-8") as f:
                for example in split_data:
                    f.write(json.dumps(dict(example)) + "\n")
                    rows_written += 1

            splits_meta[split_name] = {"rows": rows_written, "file": split_path.name}
            files_written.append(split_path.name)

        manifest_path.write_text(json.dumps(splits_meta, indent=2))
        files_written.append("dataset_manifest.json")

        return sorted(files_written)


def load_respiratory_samples_from_hf(
    dataset_dir: str,
    split: str = "train",
    max_samples: int | None = None,
) -> list[Sample]:
    """
    Load Sample objects from a downloaded HF respiratory dataset.

    Assumes jsonl format with standard ML fields (audio, text, label, etc).
    Maps HF fields to respiratory Sample contract dynamically.
    """
    dataset_path = Path(dataset_dir)
    split_file = dataset_path / f"{split}.jsonl"

    if not split_file.exists():
        raise FileNotFoundError(f"Dataset split file not found: {split_file}")

    samples: list[Sample] = []
    count = 0

    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            if max_samples and count >= max_samples:
                break

            row = json.loads(line.strip())
            if not row:
                continue

            sample_id = str(row.get("id", row.get("sample_id", f"sample_{count}")))
            label = row.get("label", 0)

            features: dict[str, Any] = {}
            features["text"] = str(row.get("text", row.get("transcript", "")))
            features["audio_array"] = row.get("audio", {}).get("array", [])
            features["sampling_rate"] = row.get("audio", {}).get("sampling_rate", 16000)

            for key in ["age", "spo2", "rr", "gender", "diagnosis"]:
                if key in row:
                    features[key] = row[key]

            audible_fields = {k: v for k, v in features.items() if v}
            if not audible_fields:
                continue

            samples.append(
                Sample(
                    id=sample_id,
                    features=audible_fields,
                    label=int(label),
                    metadata=row.get("metadata", {}),
                )
            )
            count += 1

    return samples


def create_mock_respiratory_dataset(
    output_dir: str,
    num_samples: int = 20,
) -> list[str]:
    """
    Create a realistic mock respiratory dataset locally for offline testing.
    
    Generates synthetic samples with clinical + audio features mimicking
    ICBHI or similar respiratory sound datasets.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": [],
        "val": [],
        "test": [],
    }

    total = 0
    for split_name, split_samples in [
        ("train", int(num_samples * 0.6)),
        ("val", int(num_samples * 0.2)),
        ("test", int(num_samples * 0.2)),
    ]:
        for i in range(split_samples):
            sample_id = f"{split_name}_{i:04d}"
            is_positive = i % 3 == 0

            sample_dict = {
                "id": sample_id,
                "label": 1 if is_positive else 0,
                "audio": {
                    "array": [
                        (0.3 + 0.3 * (1 if is_positive else 0)) * ((-1) ** j)
                        for j in range(16000)
                    ],
                    "sampling_rate": 16000,
                },
                "text": f"Respiratory audio sample {'with disease' if is_positive else 'normal'} #{i}",
                "age": 35 + (i % 50),
                "spo2": 88 if is_positive else 95,
                "rr": 24 if is_positive else 18,
                "gender": "M" if i % 2 == 0 else "F",
                "diagnosis": "pneumonia" if is_positive else "normal",
            }
            splits[split_name].append(sample_dict)
            total += 1

    files_written = []
    for split_name, samples in splits.items():
        split_file = output_path / f"{split_name}.jsonl"
        with open(split_file, "w", encoding="utf-8") as f:
            for sample in samples:
                f.write(json.dumps(sample) + "\n")
        files_written.append(split_file.name)

    manifest = {"splits": {k: {"rows": len(v), "file": f"{k}.jsonl"} for k, v in splits.items()}}
    manifest_path = output_path / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    files_written.append("dataset_manifest.json")

    return sorted(files_written)
