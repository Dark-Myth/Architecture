from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from respml.core.errors import RegistryError

T = TypeVar("T")


class ComponentRegistry:
    """Simple named factory registry used for pluggable components."""

    def __init__(self, component_group: str) -> None:
        self._group = component_group
        self._factories: dict[str, Callable[..., Any]] = {}

    def register(self, name: str, factory: Callable[..., Any], *, overwrite: bool = False) -> None:
        key = name.strip().lower()
        if not key:
            raise RegistryError(f"[{self._group}] empty component name is not allowed")
        if key in self._factories and not overwrite:
            raise RegistryError(f"[{self._group}] component '{name}' already registered")
        self._factories[key] = factory

    def create(self, name: str, **kwargs: Any) -> Any:
        key = name.strip().lower()
        factory = self._factories.get(key)
        if factory is None:
            available = ", ".join(sorted(self._factories)) or "<none>"
            raise RegistryError(
                f"[{self._group}] component '{name}' was not found. Available: {available}"
            )
        return factory(**kwargs)

    def exists(self, name: str) -> bool:
        return name.strip().lower() in self._factories

    def names(self) -> list[str]:
        return sorted(self._factories)


dataset_registry = ComponentRegistry("dataset")
dataset_resolver_registry = ComponentRegistry("dataset_resolver")
dataset_downloader_registry = ComponentRegistry("dataset_downloader")
dataset_verifier_registry = ComponentRegistry("dataset_verifier")
dataset_hook_registry = ComponentRegistry("dataset_hook")
preprocessor_registry = ComponentRegistry("preprocessor")
model_registry = ComponentRegistry("model")
training_engine_registry = ComponentRegistry("training_engine")
evaluator_registry = ComponentRegistry("evaluator")
workflow_node_registry = ComponentRegistry("workflow_node")
