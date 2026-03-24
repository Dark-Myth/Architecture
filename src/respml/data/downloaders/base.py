from __future__ import annotations

from typing import Any, Mapping

from respml.core.interfaces import DatasetDownloader


class BaseDatasetDownloader(DatasetDownloader):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    @property
    def provider_name(self) -> str:
        return "base"

    def download(self, source_ref: str, target_dir: str, options: Mapping[str, Any] | None = None) -> list[str]:
        raise NotImplementedError
