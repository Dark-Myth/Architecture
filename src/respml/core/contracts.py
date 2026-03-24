from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(slots=True)
class Sample:
    """Canonical sample representation exchanged between workflow nodes."""

    id: str
    features: Mapping[str, Any]
    label: Any | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Batch:
    """Batch contract used by model adapters and training engines."""

    items: list[Sample]
    modality: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Prediction:
    """Prediction output normalized across model sources."""

    sample_id: str
    outputs: Mapping[str, Any]
    confidence: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RunContext:
    """Run-scoped context available to all components."""

    run_id: str
    seed: int
    task_type: str
    modality: str
    extras: Mapping[str, Any] = field(default_factory=dict)
