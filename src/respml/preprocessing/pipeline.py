from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from respml.core.contracts import RunContext, Sample
from respml.core.errors import ContractMismatchError
from respml.core.interfaces import FeaturePreprocessor
from respml.core.registry import preprocessor_registry
from respml.preprocessing.state import dump_preprocessor_states, load_preprocessor_states

LOGGER = logging.getLogger("respml.preprocessing")


@dataclass(slots=True)
class PreprocessingPipeline:
    preprocessors: list[FeaturePreprocessor]

    @classmethod
    def build(
        cls,
        mandatory: list[str],
        optional: list[str],
        preprocessor_params: dict[str, dict[str, Any]] | None = None,
    ) -> "PreprocessingPipeline":
        params = preprocessor_params or {}
        ordered = _merge_preprocessor_names(mandatory, optional)
        instances: list[FeaturePreprocessor] = []
        for name in ordered:
            if not preprocessor_registry.exists(name):
                raise ContractMismatchError(f"Preprocessor '{name}' is not registered")
            instance = preprocessor_registry.create(name, params=params.get(name, {}))
            instances.append(instance)
        return cls(preprocessors=instances)

    def describe(self) -> list[str]:
        return [p.name for p in self.preprocessors]

    def snapshot_state(self) -> dict[str, dict[str, Any]]:
        return dump_preprocessor_states(self.preprocessors)

    def restore_state(self, state_by_name: dict[str, dict[str, Any]]) -> None:
        load_preprocessor_states(self.preprocessors, state_by_name)

    def apply_to_splits(
        self,
        splits: dict[str, list[Sample]],
        context: RunContext,
    ) -> dict[str, list[Sample]]:
        train = splits.get("train", [])
        for preprocessor in self.preprocessors:
            if preprocessor.requires_fit:
                preprocessor.fit(train, context)
                LOGGER.info(
                    "preprocessor fitted",
                    extra={
                        "run_id": context.run_id,
                        "component": "preprocessing",
                        "event": "fit.done",
                        "preprocessor": preprocessor.name,
                    },
                )

        output: dict[str, list[Sample]] = {}
        for split_name, split_samples in splits.items():
            current = split_samples
            for preprocessor in self.preprocessors:
                current = preprocessor.transform(current, context)
            output[split_name] = current
            LOGGER.info(
                "split transformed",
                extra={
                    "run_id": context.run_id,
                    "component": "preprocessing",
                    "event": "transform.done",
                    "split": split_name,
                    "preprocessors": self.describe(),
                },
            )
        return output


def _merge_preprocessor_names(mandatory: list[str], optional: list[str]) -> list[str]:
    ordered: list[str] = []
    for name in mandatory + optional:
        normalized = name.strip().lower()
        if normalized and normalized not in ordered:
            ordered.append(normalized)
    return ordered
