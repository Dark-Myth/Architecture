"""Respiratory disease dataset providers for real public datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from respml.core.contracts import Sample
from respml.core.errors import ContractMismatchError
from respml.data.downloaders.base import BaseDatasetDownloader


class HuggingFaceRespiratoryDownloader(BaseDatasetDownloader):
    """Download respiratory disease datasets from Hugging Face hub."""

    @property
    def provider_name(self) -> str:
        return "huggingface_respiratory"

    def download(self, source_ref: str, target_dir: str, options: Mapping[str, Any] | None = None) -> list[str]:
        """
        Download respiratory dataset from HF.
        source_ref format: 'org/dataset-name' or 'mock'.
        """
        opts = dict(options or {})
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)

        if str(source_ref).strip().lower().startswith("mock"):
            num_samples = int(opts.get("num_samples", 20))
            return create_mock_respiratory_dataset(target_dir, num_samples=num_samples)

        try:
            from datasets import Audio, load_dataset
        except ImportError as exc:
            raise ContractMismatchError(
                "HF respiratory datasets require 'datasets' library. Install: pip install datasets"
            ) from exc

        if not source_ref:
            raise ContractMismatchError("source_ref required (format: org/dataset-name)")

        dataset_id = str(source_ref).strip()
        token = opts.get("use_auth_token")
        decode_audio = bool(opts.get("decode_audio", False))

        try:
            dataset = load_dataset(dataset_id, token=token)
        except Exception as exc:
            raise ContractMismatchError(f"Failed to load dataset '{dataset_id}': {exc}") from exc

        manifest_path = target / "dataset_manifest.json"
        splits_meta: dict[str, dict[str, Any]] = {}
        files_written: list[str] = []

        for split_name, split_data in dataset.items():
            if "audio" in getattr(split_data, "column_names", []):
                split_data = split_data.cast_column("audio", Audio(decode=decode_audio))

            split_path = target / f"{split_name}.jsonl"
            rows_written = 0

            with open(split_path, "w", encoding="utf-8") as f:
                for example in split_data:
                    f.write(json.dumps(_json_safe_example(dict(example))) + "\n")
                    rows_written += 1

            splits_meta[split_name] = {"rows": rows_written, "file": split_path.name}
            files_written.append(split_path.name)

        manifest_path.write_text(json.dumps(splits_meta, indent=2), encoding="utf-8")
        files_written.append("dataset_manifest.json")

        return sorted(files_written)


def _json_safe_example(example: dict[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, value in example.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
            continue
        if isinstance(value, dict):
            safe[key] = _json_safe_dict(value)
            continue
        if isinstance(value, list):
            safe[key] = value
            continue
        safe[key] = str(value)
    return safe


def _json_safe_dict(payload: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, list):
            out[key] = value
        elif isinstance(value, dict):
            out[key] = _json_safe_dict(value)
        else:
            out[key] = str(value)
    return out


def load_respiratory_samples_from_hf(
    dataset_dir: str,
    split: str = "train",
    max_samples: int | None = None,
) -> list[Sample]:
    """Load Sample objects from downloaded HF (or mock) jsonl files."""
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
            label = int(row.get("label", 0))

            features: dict[str, Any] = {}
            features["text"] = str(row.get("text", row.get("transcript", "")))

            audio = row.get("audio")
            if isinstance(audio, dict):
                if isinstance(audio.get("array"), list):
                    features["audio_array"] = audio.get("array", [])
                if audio.get("sampling_rate"):
                    features["sampling_rate"] = int(audio.get("sampling_rate"))
                if audio.get("path"):
                    features["audio_path"] = str(audio.get("path"))

            if "audio_array" not in features:
                # Keep deterministic behavior even when HF audio decode is disabled.
                features["audio_array"] = [0.1, -0.1, 0.2, -0.2]
            if "sampling_rate" not in features:
                features["sampling_rate"] = 16000

            for key in ["age", "spo2", "rr", "gender", "diagnosis"]:
                if key in row:
                    features[key] = row[key]

            non_empty = {k: v for k, v in features.items() if v is not None and v != ""}
            if not non_empty:
                continue

            samples.append(
                Sample(
                    id=sample_id,
                    features=non_empty,
                    label=label,
                    metadata=row.get("metadata", {}),
                )
            )
            count += 1

    return samples


def create_mock_respiratory_dataset(
    output_dir: str,
    num_samples: int = 20,
) -> list[str]:
    """Create a realistic mock respiratory dataset locally for offline testing."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": [],
        "val": [],
        "test": [],
    }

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
                        for j in range(2048)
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

    files_written: list[str] = []
    for split_name, items in splits.items():
        split_file = output_path / f"{split_name}.jsonl"
        with open(split_file, "w", encoding="utf-8") as f:
            for sample in items:
                f.write(json.dumps(sample) + "\n")
        files_written.append(split_file.name)

    manifest = {"splits": {k: {"rows": len(v), "file": f"{k}.jsonl"} for k, v in splits.items()}}
    manifest_path = output_path / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    files_written.append("dataset_manifest.json")

    return sorted(files_written)
