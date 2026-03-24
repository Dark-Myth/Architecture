from __future__ import annotations

from typing import Any

from respml.core.interfaces import DatasetHook
from respml.core.registry import dataset_hook_registry


class NoOpDatasetHook(DatasetHook):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        del params

    @property
    def hook_name(self) -> str:
        return "noop"

    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        return dict(payload)


def run_hook_chain(stage: str, hook_names: list[str], payload: dict[str, Any]) -> dict[str, Any]:
    current = dict(payload)
    for hook_name in hook_names:
        hook = dataset_hook_registry.create(hook_name, params={"stage": stage})
        current = dict(hook.run(current))
    return current
