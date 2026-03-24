from __future__ import annotations

from pathlib import Path
from typing import Any

from respml.config.schema import ExperimentConfig
from respml.core.errors import ContractMismatchError
from respml.core.registry import (
    dataset_downloader_registry,
    dataset_resolver_registry,
    dataset_verifier_registry,
)
from respml.data.hooks import run_hook_chain
from respml.data.manifest import build_dataset_manifest, write_dataset_manifest


class DatasetManager:
    """Coordinates dataset resolution, download, verification, and manifest generation."""

    def list_datasets(self, resolver_name: str = "builtin") -> list[dict[str, Any]]:
        resolver = dataset_resolver_registry.create(resolver_name, params={})
        return [dict(entry) for entry in resolver.list_datasets()]

    def download_from_config(self, config: ExperimentConfig) -> dict[str, Any]:
        acquisition = config.acquisition.model_dump()

        if acquisition.get("dataset_id"):
            resolver = dataset_resolver_registry.create("builtin", params={})
            resolved = dict(resolver.resolve(acquisition["dataset_id"], context={}))
            acquisition = _merge_resolved_defaults(acquisition, resolved)

        provider = str(acquisition.get("provider", "")).strip().lower()
        if not provider:
            raise ContractMismatchError("Dataset acquisition provider is required")

        source_ref = str(acquisition.get("source_ref", "")).strip()
        target_dir = str(acquisition.get("target_dir", "")).strip()
        if not target_dir:
            raise ContractMismatchError("Dataset acquisition target_dir is required")

        hook_map = dict(acquisition.get("hooks", {}))
        payload = {
            "provider": provider,
            "source_ref": source_ref,
            "target_dir": target_dir,
            "dataset_id": acquisition.get("dataset_id"),
            "options": dict(acquisition.get("options", {})),
        }
        payload = run_hook_chain("pre_download", hook_map.get("pre_download", []), payload)

        downloader = dataset_downloader_registry.create(payload["provider"], params={})
        files = downloader.download(
            source_ref=payload["source_ref"],
            target_dir=payload["target_dir"],
            options=payload.get("options", {}),
        )

        payload["downloaded_files"] = files
        payload = run_hook_chain("post_download", hook_map.get("post_download", []), payload)

        verifier = dataset_verifier_registry.create("sha256", params={})
        verification = dict(
            verifier.verify(
                target_dir=payload["target_dir"],
                required_files=list(acquisition.get("required_files", [])),
                expected_hashes=dict(acquisition.get("expected_hashes", {})),
            )
        )

        if not verification.get("ok", False):
            raise ContractMismatchError(
                "Dataset verification failed: "
                f"missing={verification.get('missing_files', [])}, "
                f"hash_mismatches={verification.get('hash_mismatches', {})}"
            )

        manifest = build_dataset_manifest(
            dataset_id=payload.get("dataset_id"),
            provider=payload["provider"],
            source_ref=payload["source_ref"],
            target_dir=payload["target_dir"],
            downloaded_files=list(payload.get("downloaded_files", [])),
            verification=verification,
            options=dict(payload.get("options", {})),
        )
        manifest_path = write_dataset_manifest(payload["target_dir"], manifest)

        return {
            "provider": payload["provider"],
            "source_ref": payload["source_ref"],
            "target_dir": payload["target_dir"],
            "downloaded_files": sorted(payload.get("downloaded_files", [])),
            "verification": verification,
            "manifest_path": manifest_path,
        }

    def verify_from_config(self, config: ExperimentConfig) -> dict[str, Any]:
        acquisition = config.acquisition
        target_dir = acquisition.target_dir

        verifier = dataset_verifier_registry.create("sha256", params={})
        return dict(
            verifier.verify(
                target_dir=target_dir,
                required_files=list(acquisition.required_files),
                expected_hashes=dict(acquisition.expected_hashes),
            )
        )


def _merge_resolved_defaults(acquisition: dict[str, Any], resolved: dict[str, Any]) -> dict[str, Any]:
    merged = dict(resolved)
    merged.update({k: v for k, v in acquisition.items() if v not in (None, "", [], {})})

    if "required_files" in acquisition and acquisition["required_files"]:
        merged["required_files"] = list(acquisition["required_files"])
    if "expected_hashes" in acquisition and acquisition["expected_hashes"]:
        merged["expected_hashes"] = dict(acquisition["expected_hashes"])

    if merged.get("provider") == "local" and not merged.get("source_ref"):
        # Local provider can target a pre-populated cache directory directly.
        Path(str(merged.get("target_dir", ""))).mkdir(parents=True, exist_ok=True)
    return merged
