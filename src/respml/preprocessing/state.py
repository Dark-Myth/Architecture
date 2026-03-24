from __future__ import annotations

from typing import Any

from respml.core.interfaces import FeaturePreprocessor


def dump_preprocessor_states(preprocessors: list[FeaturePreprocessor]) -> dict[str, dict[str, Any]]:
    """Serialize preprocessor state keyed by preprocessor name."""
    output: dict[str, dict[str, Any]] = {}
    for preprocessor in preprocessors:
        output[preprocessor.name] = dict(preprocessor.get_state())
    return output


def load_preprocessor_states(
    preprocessors: list[FeaturePreprocessor],
    state_by_name: dict[str, dict[str, Any]],
) -> None:
    """Restore state for known preprocessors and ignore unknown keys."""
    for preprocessor in preprocessors:
        state = state_by_name.get(preprocessor.name)
        if state is not None:
            preprocessor.load_state(state)
