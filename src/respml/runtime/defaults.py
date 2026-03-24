from __future__ import annotations

import logging
from typing import Any

from respml.core.contracts import Batch, Prediction, RunContext, Sample
from respml.core.interfaces import ModelAdapter, WorkflowNode
from respml.core.registry import (
    model_registry,
    preprocessor_registry,
    training_engine_registry,
    workflow_node_registry,
)
from respml.adapters.custom_model import UserDefinedModelAdapter
from respml.engines.pytorch.trainer import PytorchTrainingEngine
from respml.preprocessing.builtins import (
    AmplitudeNormalizationAliasPreprocessor,
    AudioAmplitudeNormalizationPreprocessor,
    AudioFeatureExtractorPreprocessor,
    ImageResizeMetadataPreprocessor,
    NoiseReductionPreprocessor,
    PassThroughPreprocessor,
    TabularZScorePreprocessor,
)
from respml.preprocessing.pipeline import PreprocessingPipeline

LOGGER = logging.getLogger("respml.workflow")


class BaseModelAdapter(ModelAdapter):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    @property
    def name(self) -> str:
        return str(self.params.get("name", self.__class__.__name__.lower()))

    @property
    def supported_modalities(self) -> set[str]:
        return {"tabular", "image", "audio"}

    def train_step(self, batch: Batch, context: RunContext) -> dict[str, float]:
        del batch, context
        return {"loss": 0.1}

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        del context
        predictions: list[Prediction] = []
        for item in batch.items:
            predictions.append(Prediction(sample_id=item.id, outputs={"label": 0}, confidence=0.5))
        return predictions


class HFAudioModelAdapter(BaseModelAdapter):
    @property
    def supported_modalities(self) -> set[str]:
        return {"audio"}

    def required_preprocessors(self) -> list[str]:
        return ["audio_feature_extractor", "audio_amplitude_norm"]

    def required_input_fields(self) -> set[str]:
        return {"signal", "amplitude"}

    def contract_metadata(self) -> dict[str, Any]:
        return {"hf_processor": "feature_extractor", "task": "audio_classification"}


class HFImageModelAdapter(BaseModelAdapter):
    @property
    def supported_modalities(self) -> set[str]:
        return {"image"}

    def required_preprocessors(self) -> list[str]:
        return ["image_resize"]

    def required_input_fields(self) -> set[str]:
        return {"image"}

    def contract_metadata(self) -> dict[str, Any]:
        return {"hf_processor": "image_processor", "task": "image_classification"}


class CustomModelAdapter(BaseModelAdapter):
    def required_preprocessors(self) -> list[str]:
        configured = self.params.get("required_preprocessors", ["passthrough"])
        return [str(name).strip().lower() for name in configured if str(name).strip()]

    def required_input_fields(self) -> set[str]:
        configured = self.params.get("required_input_fields", [])
        return {str(name).strip() for name in configured if str(name).strip()}


def _build_model(model_cfg: dict[str, Any]) -> ModelAdapter:
    return model_registry.create(
        model_cfg.get("model_adapter", "custom_model_adapter"),
        params={
            **model_cfg.get("model_params", {}),
            "model_ref": model_cfg.get("model_ref"),
        },
    )


class ValidateNode(WorkflowNode):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    @property
    def node_type(self) -> str:
        return "validate"

    def execute(self, state: dict[str, Any], context: RunContext) -> dict[str, Any]:
        state.setdefault("events", []).append(
            {
                "node": self.node_type,
                "status": "ok",
                "task_type": context.task_type,
                "modality": context.modality,
            }
        )
        LOGGER.info(
            "validation completed",
            extra={"run_id": context.run_id, "component": "workflow", "event": "validate.done"},
        )
        return state


class TrainNode(WorkflowNode):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    @property
    def node_type(self) -> str:
        return "train"

    def execute(self, state: dict[str, Any], context: RunContext) -> dict[str, Any]:
        config = state.get("config", {})
        model_cfg = config.get("model", {})
        preprocess_cfg = config.get("preprocessing", {})
        training_cfg = config.get("training", {})

        model = _build_model(model_cfg)

        splits = _mock_splits_for_modality(context.modality)
        pipeline = PreprocessingPipeline.build(
            mandatory=model.required_preprocessors(),
            optional=list(preprocess_cfg.get("optional_preprocessors", [])),
            preprocessor_params=dict(preprocess_cfg.get("preprocessor_params", {})),
        )
        transformed = pipeline.apply_to_splits(splits=splits, context=context)

        engine = training_engine_registry.create(
            training_cfg.get("engine", "pytorch"),
            params={
                "epochs": int(self.params.get("epochs", training_cfg.get("epochs", 1))),
                "batch_size": int(training_cfg.get("batch_size", 8)),
                "shuffle": True,
            },
        )
        train_result = engine.train(
            model=model,
            splits=transformed,
            preprocessors=pipeline.preprocessors,
            context=context,
        )

        state["preprocessing"] = {
            "chain": pipeline.describe(),
            "split_sizes": {name: len(items) for name, items in transformed.items()},
            "state": pipeline.snapshot_state(),
        }
        state["training"] = train_result
        state.setdefault("events", []).append(
            {
                "node": self.node_type,
                "status": "trained",
                "epochs": self.params.get("epochs", 1),
                "model_ref": context.extras.get("model_ref"),
                "preprocessors": pipeline.describe(),
                "engine": train_result.get("engine"),
            }
        )
        LOGGER.info(
            "training completed",
            extra={"run_id": context.run_id, "component": "workflow", "event": "train.completed"},
        )
        return state


class ExportNode(WorkflowNode):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    @property
    def node_type(self) -> str:
        return "export"

    def execute(self, state: dict[str, Any], context: RunContext) -> dict[str, Any]:
        destination = self.params.get("destination", "artifacts/model")
        state.setdefault("events", []).append(
            {
                "node": self.node_type,
                "status": "simulated",
                "destination": destination,
            }
        )
        LOGGER.info(
            "export simulated",
            extra={"run_id": context.run_id, "component": "workflow", "event": "export.simulated"},
        )
        return state


def _mock_splits_for_modality(modality: str) -> dict[str, list[Sample]]:
    if modality == "audio":
        train = [
            Sample(id="a1", features={"signal": [0.1, 0.3, 0.2], "amplitude": 0.9}, label=0),
            Sample(id="a2", features={"signal": [0.4, 0.5, 0.2], "amplitude": 1.2}, label=1),
        ]
        val = [Sample(id="a3", features={"signal": [0.2, 0.2, 0.1], "amplitude": 0.8}, label=0)]
        test = [Sample(id="a4", features={"signal": [0.6, 0.1, 0.4], "amplitude": 1.1}, label=1)]
        return {"train": train, "val": val, "test": test}

    if modality == "image":
        train = [
            Sample(id="i1", features={"pixel_mean": 0.4}, label=0, metadata={"width": 512, "height": 512}),
            Sample(id="i2", features={"pixel_mean": 0.6}, label=1, metadata={"width": 640, "height": 480}),
        ]
        val = [Sample(id="i3", features={"pixel_mean": 0.5}, label=0, metadata={"width": 224, "height": 224})]
        test = [Sample(id="i4", features={"pixel_mean": 0.7}, label=1, metadata={"width": 1024, "height": 768})]
        return {"train": train, "val": val, "test": test}

    train = [
        Sample(id="t1", features={"age": 49, "spo2": 93, "rr": 21}, label=0),
        Sample(id="t2", features={"age": 67, "spo2": 89, "rr": 27}, label=1),
    ]
    val = [Sample(id="t3", features={"age": 58, "spo2": 92, "rr": 23}, label=0)]
    test = [Sample(id="t4", features={"age": 71, "spo2": 87, "rr": 29}, label=1)]
    return {"train": train, "val": val, "test": test}


def register_default_components() -> None:
    model_registry.register("hf_audio_adapter", HFAudioModelAdapter, overwrite=True)
    model_registry.register("hf_image_adapter", HFImageModelAdapter, overwrite=True)
    model_registry.register("custom_model_adapter", CustomModelAdapter, overwrite=True)
    model_registry.register("user_defined_model_adapter", UserDefinedModelAdapter, overwrite=True)

    training_engine_registry.register("pytorch", PytorchTrainingEngine, overwrite=True)

    preprocessor_registry.register("passthrough", PassThroughPreprocessor, overwrite=True)
    preprocessor_registry.register("audio_feature_extractor", AudioFeatureExtractorPreprocessor, overwrite=True)
    preprocessor_registry.register("audio_amplitude_norm", AudioAmplitudeNormalizationPreprocessor, overwrite=True)
    preprocessor_registry.register(
        "amplitude_normalization", AmplitudeNormalizationAliasPreprocessor, overwrite=True
    )
    preprocessor_registry.register("image_resize", ImageResizeMetadataPreprocessor, overwrite=True)
    preprocessor_registry.register("tabular_zscore", TabularZScorePreprocessor, overwrite=True)
    preprocessor_registry.register("noise_reduction", NoiseReductionPreprocessor, overwrite=True)

    workflow_node_registry.register("validate", ValidateNode, overwrite=True)
    workflow_node_registry.register("train", TrainNode, overwrite=True)
    workflow_node_registry.register("export", ExportNode, overwrite=True)
