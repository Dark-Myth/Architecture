from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Mapping

from respml.core.errors import ContractMismatchError
from respml.data.downloaders.base import BaseDatasetDownloader


class LocalDatasetDownloader(BaseDatasetDownloader):
    @property
    def provider_name(self) -> str:
        return "local"

    def download(self, source_ref: str, target_dir: str, options: Mapping[str, Any] | None = None) -> list[str]:
        opts = dict(options or {})
        copy_mode = bool(opts.get("copy", True))

        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)

        if not source_ref:
            return _list_relative_files(target)

        source = Path(source_ref)
        if not source.exists():
            raise ContractMismatchError(f"Local dataset source not found: {source_ref}")

        if source.is_file():
            out_path = target / source.name
            if copy_mode:
                shutil.copy2(source, out_path)
            return [source.name]

        if source.resolve() == target.resolve():
            return _list_relative_files(target)

        if copy_mode:
            shutil.copytree(source, target, dirs_exist_ok=True)

        return _list_relative_files(target)


def _list_relative_files(root: Path) -> list[str]:
    files: list[str] = []
    for path in root.rglob("*"):
        if path.is_file():
            files.append(path.relative_to(root).as_posix())
    return sorted(files)
