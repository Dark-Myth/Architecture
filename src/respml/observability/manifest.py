from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_run_manifest(config: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    run_cfg = dict(config.get("run", {}))
    model_cfg = dict(config.get("model", {}))
    acquisition_cfg = dict(config.get("acquisition", {}))

    dataset_manifest_path = _find_dataset_manifest_path(acquisition_cfg)

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run": {
            "run_id": run_cfg.get("run_id"),
            "task_type": run_cfg.get("task_type"),
            "modality": run_cfg.get("modality"),
        },
        "model": {
            "model_source": model_cfg.get("model_source"),
            "model_ref": model_cfg.get("model_ref"),
            "model_adapter": model_cfg.get("model_adapter"),
        },
        "acquisition": {
            "provider": acquisition_cfg.get("provider"),
            "dataset_id": acquisition_cfg.get("dataset_id"),
            "source_ref": acquisition_cfg.get("source_ref"),
            "target_dir": acquisition_cfg.get("target_dir"),
            "dataset_manifest_path": dataset_manifest_path,
        },
        "preprocessing": dict(state.get("preprocessing", {})),
        "training": dict(state.get("training", {})),
        "evaluation": dict(state.get("evaluation", {})),
        "multi_model_training": dict(state.get("multi_model_training", {})),
        "multi_model_evaluation": dict(state.get("multi_model_evaluation", {})),
        "multi_model_errors": dict(state.get("multi_model_errors", {})),
        "multi_model_checkpoints": dict(state.get("multi_model_checkpoints", {})),
        "checkpoint": dict(state.get("checkpoint", {})),
        "events": list(state.get("events", [])),
    }


def write_run_manifest(base_dir: str, run_id: str, manifest: dict[str, Any]) -> str:
    out_dir = Path(base_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return str(out_path)


def _find_dataset_manifest_path(acquisition_cfg: dict[str, Any]) -> str | None:
    target_dir = acquisition_cfg.get("target_dir")
    if not isinstance(target_dir, str) or not target_dir.strip():
        return None
    candidate = Path(target_dir) / "dataset_manifest.json"
    if candidate.exists():
        return str(candidate)
    return None
