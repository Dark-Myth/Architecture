from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def save_checkpoint(target_dir: str, run_id: str, payload: dict[str, Any], file_name: str | None = None) -> str:
    """Persist checkpoint payload with atomic replace semantics."""
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    name = file_name or f"{run_id}.checkpoint.json"
    checkpoint_path = out_dir / name
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")

    envelope = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
    }

    tmp_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    tmp_path.replace(checkpoint_path)
    return str(checkpoint_path)


def load_checkpoint(path: str) -> dict[str, Any]:
    checkpoint_path = Path(path)
    data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "payload" not in data:
        raise ValueError(f"Invalid checkpoint format: {path}")
    return data
