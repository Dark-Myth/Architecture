from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from respml.core.errors import ContractMismatchError
from respml.data.downloaders.base import BaseDatasetDownloader


class HuggingFaceDatasetDownloader(BaseDatasetDownloader):
    @property
    def provider_name(self) -> str:
        return "huggingface"

    def download(self, source_ref: str, target_dir: str, options: Mapping[str, Any] | None = None) -> list[str]:
        if not source_ref:
            raise ContractMismatchError("Hugging Face provider requires source_ref as dataset repo id")

        opts = dict(options or {})
        revision = opts.get("revision")
        token_env = str(opts.get("token_env", "HF_TOKEN"))
        token = os.getenv(token_env)

        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ContractMismatchError(
                "huggingface_hub is required for provider='huggingface'. Install with: pip install huggingface_hub"
            ) from exc

        local_dir = Path(target_dir)
        local_dir.mkdir(parents=True, exist_ok=True)

        snapshot_download(
            repo_id=source_ref,
            repo_type="dataset",
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            revision=revision,
            token=token,
        )

        files: list[str] = []
        for path in local_dir.rglob("*"):
            if path.is_file():
                files.append(path.relative_to(local_dir).as_posix())
        return sorted(files)
