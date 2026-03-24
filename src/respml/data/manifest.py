from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_dataset_manifest(
    dataset_id: str | None,
    provider: str,
    source_ref: str,
    target_dir: str,
    downloaded_files: list[str],
    verification: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "provider": provider,
        "source_ref": source_ref,
        "target_dir": target_dir,
        "downloaded_files": sorted(downloaded_files),
        "verification": verification,
        "options": options or {},
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def write_dataset_manifest(target_dir: str, manifest: dict[str, Any]) -> str:
    out_path = Path(target_dir) / "dataset_manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return str(out_path)
