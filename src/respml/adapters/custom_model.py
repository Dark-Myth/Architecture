from __future__ import annotations

from importlib import import_module
from typing import Any, Mapping

from respml.core.contracts import Batch, Prediction, RunContext
from respml.core.errors import ContractMismatchError
from respml.core.interfaces import ModelAdapter


class UserDefinedModelAdapter(ModelAdapter):
    """Adapter that allows importing user model logic through config.

    Expected config keys in params:
    - model_class_path: "module.submodule:ClassName" (optional)
    - model_init: dict of constructor kwargs (optional)
    - required_preprocessors: list[str] (optional)
    - required_input_fields: list[str] (optional)
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}
        self._required_preprocessors = [
            str(name).strip().lower()
            for name in self.params.get("required_preprocessors", ["passthrough"])
            if str(name).strip()
        ]
        self._required_input_fields = {
            str(name).strip()
            for name in self.params.get("required_input_fields", [])
            if str(name).strip()
        }
        self._supported_modalities = {
            str(name).strip().lower()
            for name in self.params.get("supported_modalities", ["tabular", "image", "audio"])
            if str(name).strip()
        }

        self._delegate = None
        model_class_path = self.params.get("model_class_path")
        if model_class_path:
            delegate_cls = _import_symbol(str(model_class_path))
            init_kwargs = dict(self.params.get("model_init", {}))
            self._delegate = delegate_cls(**init_kwargs)

    @property
    def name(self) -> str:
        return str(self.params.get("name", "user_defined_model"))

    @property
    def supported_modalities(self) -> set[str]:
        return set(self._supported_modalities)

    def required_preprocessors(self) -> list[str]:
        if self._delegate is not None and hasattr(self._delegate, "required_preprocessors"):
            value = self._delegate.required_preprocessors()
            return [str(v).strip().lower() for v in value if str(v).strip()]
        return list(self._required_preprocessors)

    def required_input_fields(self) -> set[str]:
        if self._delegate is not None and hasattr(self._delegate, "required_input_fields"):
            value = self._delegate.required_input_fields()
            return {str(v).strip() for v in value if str(v).strip()}
        return set(self._required_input_fields)

    def contract_metadata(self) -> Mapping[str, Any]:
        return {"adapter": "custom_user_defined"}

    def train_step(self, batch: Batch, context: RunContext) -> Mapping[str, float]:
        if self._delegate is not None and hasattr(self._delegate, "train_step"):
            return self._delegate.train_step(batch, context)

        positives = sum(1 for item in batch.items if item.label == 1)
        total = max(1, len(batch.items))
        pseudo_loss = 1.0 - (positives / total)
        return {"loss": float(pseudo_loss)}

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        if self._delegate is not None and hasattr(self._delegate, "predict"):
            return self._delegate.predict(batch, context)

        predictions: list[Prediction] = []
        for item in batch.items:
            score = _score_from_features(item.features)
            label = 1 if score >= 0.5 else 0
            predictions.append(
                Prediction(
                    sample_id=item.id,
                    outputs={"label": label, "score": score},
                    confidence=score,
                    metadata={"source": "fallback_custom_adapter"},
                )
            )
        return predictions


def _import_symbol(path: str) -> Any:
    if ":" not in path:
        raise ContractMismatchError(
            "model_class_path must use the format 'module.submodule:ClassName'"
        )
    module_name, symbol_name = path.split(":", maxsplit=1)
    module = import_module(module_name)
    if not hasattr(module, symbol_name):
        raise ContractMismatchError(
            f"Model class '{symbol_name}' not found in module '{module_name}'"
        )
    return getattr(module, symbol_name)


def _score_from_features(features: Mapping[str, Any]) -> float:
    spo2 = float(features.get("spo2", 95))
    rr = float(features.get("rr", 18))
    # A placeholder scoring function for template behavior.
    score = (max(0.0, 95.0 - spo2) / 20.0) + (max(0.0, rr - 16.0) / 20.0)
    return max(0.0, min(1.0, score / 2.0))
