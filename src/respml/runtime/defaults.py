from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from typing import Any

from respml.core.contracts import Batch, Prediction, RunContext, Sample
from respml.core.interfaces import ModelAdapter, WorkflowNode
from respml.core.registry import (
    dataset_downloader_registry,
    dataset_hook_registry,
    dataset_resolver_registry,
    dataset_verifier_registry,
    evaluator_registry,
    model_registry,
    preprocessor_registry,
    training_engine_registry,
    workflow_node_registry,
)
from respml.adapters.custom_model import UserDefinedModelAdapter
from respml.adapters.respiratory_models import (
    CustomMultimodalFusionAdapter,
    CustomRespAudioCnnAdapter,
    CustomTabularRiskAdapter,
    HFRespAudioBaseAdapter,
    HFRespAudioSmallAdapter,
    HFVitRespImageAdapter,
)
from respml.checkpoint.store import load_checkpoint, save_checkpoint
from respml.data.catalog import BuiltinDatasetCatalog
from respml.data.downloaders.hf import HuggingFaceDatasetDownloader
from respml.data.downloaders.local import LocalDatasetDownloader
from respml.data.respiratory_datasets import HuggingFaceRespiratoryDownloader
from respml.data.hooks import NoOpDatasetHook
from respml.data.verify import Sha256DatasetVerifier
from respml.engines.pytorch.trainer import PytorchTrainingEngine
from respml.evaluation.metrics import BasicClassificationEvaluator
from respml.evaluation.safety_checks import run_safety_checks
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


def _merge_model_cfg(base_model_cfg: dict[str, Any], model_def: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base_model_cfg)
    merged.update({
        "model_source": model_def.get("model_source", merged.get("model_source")),
        "model_ref": model_def.get("model_ref", merged.get("model_ref")),
        "model_adapter": model_def.get("model_adapter", merged.get("model_adapter")),
    })
    model_params = dict(merged.get("model_params", {}))
    model_params.update(dict(model_def.get("model_params", {})))
    merged["model_params"] = model_params
    return merged


def _train_single_model(
    model_id: str,
    model_cfg: dict[str, Any],
    preprocess_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    context: RunContext,
) -> dict[str, Any]:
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
            "epochs": int(training_cfg.get("epochs", 1)),
            "batch_size": int(training_cfg.get("batch_size", 8)),
            "shuffle": True,
        },
    )
    training = engine.train(
        model=model,
        splits=transformed,
        preprocessors=pipeline.preprocessors,
        context=context,
    )
    return {
        "model_id": model_id,
        "model": {
            "model_source": model_cfg.get("model_source"),
            "model_ref": model_cfg.get("model_ref"),
            "model_adapter": model_cfg.get("model_adapter"),
        },
        "preprocessing": {
            "chain": pipeline.describe(),
            "split_sizes": {name: len(items) for name, items in transformed.items()},
            "state": pipeline.snapshot_state(),
        },
        "splits": transformed,
        "training": dict(training),
        "status": "trained",
    }


def _weighted_vote(predictions_by_model: dict[str, list[Prediction]], weights: dict[str, float]) -> dict[str, Any]:
    combined: dict[str, dict[str, float]] = {}
    for model_id, predictions in predictions_by_model.items():
        weight = float(weights.get(model_id, 1.0))
        for pred in predictions:
            sample = combined.setdefault(pred.sample_id, {"sum": 0.0, "w": 0.0})
            score = pred.outputs.get("score")
            if score is None:
                score = 1.0 if pred.outputs.get("label", 0) == 1 else 0.0
            sample["sum"] += weight * float(score)
            sample["w"] += weight

    labels: dict[str, int] = {}
    scores: dict[str, float] = {}
    for sample_id, values in combined.items():
        denom = values["w"] if values["w"] else 1.0
        score = values["sum"] / denom
        scores[sample_id] = score
        labels[sample_id] = 1 if score >= 0.5 else 0
    return {"labels": labels, "scores": scores}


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
        checkpoint_cfg = config.get("checkpoint", {})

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
        state["_transformed_splits"] = transformed
        state["training"] = train_result

        if bool(checkpoint_cfg.get("enabled", True)):
            checkpoint_payload = {
                "config": config,
                "preprocessing": state.get("preprocessing", {}),
                "training": state.get("training", {}),
                "evaluation": state.get("evaluation", {}),
                "resumed_from": state.get("resume", {}).get("path"),
            }
            checkpoint_path = save_checkpoint(
                target_dir=str(checkpoint_cfg.get("target_dir", "artifacts/checkpoints")),
                run_id=context.run_id,
                payload=checkpoint_payload,
                file_name=checkpoint_cfg.get("file_name"),
            )
            state["checkpoint"] = {
                "enabled": True,
                "path": checkpoint_path,
            }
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


class MultiModelTrainNode(WorkflowNode):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    @property
    def node_type(self) -> str:
        return "multi_model_train"

    def execute(self, state: dict[str, Any], context: RunContext) -> dict[str, Any]:
        config = state.get("config", {})
        base_model_cfg = dict(config.get("model", {}))
        base_preprocess_cfg = dict(config.get("preprocessing", {}))
        training_cfg = dict(config.get("training", {}))
        checkpoint_cfg = dict(config.get("checkpoint", {}))

        model_defs = list(self.params.get("models", []))
        if not model_defs:
            model_defs = [{
                "model_id": "default_model",
                "model_source": base_model_cfg.get("model_source"),
                "model_ref": base_model_cfg.get("model_ref"),
                "model_adapter": base_model_cfg.get("model_adapter"),
                "model_params": base_model_cfg.get("model_params", {}),
            }]

        worker_cap = max(1, int(self.params.get("worker_cap", 2)))
        continue_on_error = bool(self.params.get("continue_on_error", True))
        run_parallel = bool(self.params.get("parallel", True))

        results: dict[str, Any] = {}
        model_splits: dict[str, dict[str, list[Sample]]] = {}
        errors: dict[str, str] = {}

        def execute_one(model_def: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            model_id = str(model_def.get("model_id") or model_def.get("model_adapter") or "model")
            model_cfg = _merge_model_cfg(base_model_cfg, model_def)

            preprocess_cfg = {
                "optional_preprocessors": list(
                    model_def.get("optional_preprocessors", base_preprocess_cfg.get("optional_preprocessors", []))
                ),
                "preprocessor_params": {
                    **dict(base_preprocess_cfg.get("preprocessor_params", {})),
                    **dict(model_def.get("preprocessor_params", {})),
                },
            }

            train_override = dict(training_cfg)
            train_override.update(dict(model_def.get("training_params", {})))
            result = _train_single_model(model_id, model_cfg, preprocess_cfg, train_override, context)
            return model_id, result

        if run_parallel and len(model_defs) > 1:
            with ThreadPoolExecutor(max_workers=worker_cap) as executor:
                futures = {executor.submit(execute_one, model_def): model_def for model_def in model_defs}
                for future in as_completed(futures):
                    model_def = futures[future]
                    model_id = str(model_def.get("model_id") or model_def.get("model_adapter") or "model")
                    try:
                        res_id, payload = future.result()
                        model_splits[res_id] = dict(payload.pop("splits", {}))
                        results[res_id] = payload
                    except Exception as exc:
                        errors[model_id] = str(exc)
                        if not continue_on_error:
                            raise
        else:
            for model_def in model_defs:
                model_id = str(model_def.get("model_id") or model_def.get("model_adapter") or "model")
                try:
                    res_id, payload = execute_one(model_def)
                    model_splits[res_id] = dict(payload.pop("splits", {}))
                    results[res_id] = payload
                except Exception as exc:
                    errors[model_id] = str(exc)
                    if not continue_on_error:
                        raise

        ordered_ids = [str(model.get("model_id") or model.get("model_adapter") or "model") for model in model_defs]
        state["multi_model_training"] = {k: results[k] for k in ordered_ids if k in results}
        state["_multi_model_splits"] = model_splits
        state["multi_model_errors"] = errors
        state["_multi_model_defs"] = model_defs

        if bool(checkpoint_cfg.get("enabled", True)):
            checkpoint_dir = str(checkpoint_cfg.get("target_dir", "artifacts/checkpoints"))
            model_checkpoints: dict[str, str] = {}
            for model_id, payload in state["multi_model_training"].items():
                file_name = f"{context.run_id}.{model_id}.checkpoint.json"
                model_checkpoints[model_id] = save_checkpoint(
                    target_dir=checkpoint_dir,
                    run_id=context.run_id,
                    payload=payload,
                    file_name=file_name,
                )
            state["multi_model_checkpoints"] = model_checkpoints

        state.setdefault("events", []).append(
            {
                "node": self.node_type,
                "status": "completed" if not errors else "partial",
                "trained_models": sorted(state["multi_model_training"].keys()),
                "failed_models": sorted(errors.keys()),
                "worker_cap": worker_cap,
            }
        )
        return state


class MultiModelEvaluateNode(WorkflowNode):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    @property
    def node_type(self) -> str:
        return "multi_model_evaluate"

    def execute(self, state: dict[str, Any], context: RunContext) -> dict[str, Any]:
        config = state.get("config", {})
        eval_cfg = dict(config.get("evaluation", {}))
        if not bool(eval_cfg.get("enabled", True)):
            state["multi_model_evaluation"] = {"enabled": False}
            return state

        split = str(self.params.get("split", "test")).strip().lower()
        evaluator_name = str(self.params.get("evaluator", "classification_basic"))
        metric_weight_key = str(self.params.get("weight_metric", "val_accuracy"))

        per_model_metrics: dict[str, Any] = {}
        predictions_by_model: dict[str, list[Prediction]] = {}
        weights: dict[str, float] = {}

        trained = dict(state.get("multi_model_training", {}))
        model_splits = dict(state.get("_multi_model_splits", {}))
        for model_id, payload in trained.items():
            model_info = dict(payload.get("model", {}))
            model_cfg = {
                "model_source": model_info.get("model_source"),
                "model_ref": model_info.get("model_ref"),
                "model_adapter": model_info.get("model_adapter"),
                "model_params": {},
            }
            model = _build_model(model_cfg)
            splits = dict(model_splits.get(model_id, {}))
            if not splits:
                splits = dict(payload.get("splits", {}))
            samples = list(splits.get(split, []))

            evaluator = evaluator_registry.create(
                evaluator_name,
                params={"threshold": float(eval_cfg.get("threshold", 0.5))},
            )
            metrics = evaluator.evaluate(model=model, samples=samples, context=context)
            per_model_metrics[model_id] = metrics

            predictions = model.predict(Batch(items=samples, modality=context.modality), context)
            predictions_by_model[model_id] = predictions

            training_metrics = dict(payload.get("training", {}))
            weights[model_id] = float(training_metrics.get(metric_weight_key, 1.0))

        ensemble = _weighted_vote(predictions_by_model, weights)
        reference_samples = []
        if trained:
            first_model_id = next(iter(trained.keys()))
            first_splits = dict(model_splits.get(first_model_id, {}))
            reference_samples = list(first_splits.get(split, []))

        correct = 0
        total = 0
        for sample in reference_samples:
            if sample.label is None:
                continue
            if sample.id in ensemble["labels"]:
                total += 1
                if int(sample.label) == int(ensemble["labels"][sample.id]):
                    correct += 1
        ensemble_accuracy = (correct / total) if total else 0.0

        state["multi_model_evaluation"] = {
            "split": split,
            "weights": weights,
            "per_model_metrics": per_model_metrics,
            "ensemble": {
                "mode": "weighted_voting",
                "metric_weight_key": metric_weight_key,
                "accuracy": ensemble_accuracy,
                "predictions": ensemble["labels"],
                "scores": ensemble["scores"],
            },
        }
        state.setdefault("events", []).append(
            {
                "node": self.node_type,
                "status": "evaluated",
                "split": split,
                "model_count": len(per_model_metrics),
            }
        )
        return state


class ResumeNode(WorkflowNode):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    @property
    def node_type(self) -> str:
        return "resume"

    def execute(self, state: dict[str, Any], context: RunContext) -> dict[str, Any]:
        config = state.get("config", {})
        checkpoint_cfg = config.get("checkpoint", {})

        path = str(self.params.get("path") or checkpoint_cfg.get("resume_from") or "").strip()
        if not path:
            state["resume"] = {"enabled": False}
            return state

        checkpoint = load_checkpoint(path)
        payload = dict(checkpoint.get("payload", {}))
        state["resume"] = {
            "enabled": True,
            "path": path,
            "run_id": checkpoint.get("run_id"),
        }
        state["resume_payload"] = payload

        previous_preprocessing = payload.get("preprocessing", {})
        previous_training = payload.get("training", {})
        if previous_preprocessing:
            state["preprocessing_previous"] = previous_preprocessing
        if previous_training:
            state["training_previous"] = previous_training

        state.setdefault("events", []).append(
            {
                "node": self.node_type,
                "status": "loaded",
                "path": path,
                "source_run_id": checkpoint.get("run_id"),
            }
        )
        LOGGER.info(
            "checkpoint resumed",
            extra={"run_id": context.run_id, "component": "workflow", "event": "resume.loaded"},
        )
        return state


class EvaluateNode(WorkflowNode):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    @property
    def node_type(self) -> str:
        return "evaluate"

    def execute(self, state: dict[str, Any], context: RunContext) -> dict[str, Any]:
        config = state.get("config", {})
        model_cfg = config.get("model", {})
        eval_cfg = config.get("evaluation", {})

        if not bool(eval_cfg.get("enabled", True)):
            state["evaluation"] = {"enabled": False}
            return state

        model = _build_model(model_cfg)
        splits = state.get("_transformed_splits") or _mock_splits_for_modality(context.modality)
        target_split = str(self.params.get("split", "test")).strip().lower()
        samples = list(splits.get(target_split, []))

        evaluator = evaluator_registry.create(
            str(self.params.get("evaluator", "classification_basic")),
            params={"threshold": float(eval_cfg.get("threshold", 0.5))},
        )
        metrics = evaluator.evaluate(model=model, samples=samples, context=context)
        safety = run_safety_checks(splits)

        state["evaluation"] = {
            "split": target_split,
            "metrics": metrics,
            "safety": safety,
        }
        state.setdefault("events", []).append(
            {
                "node": self.node_type,
                "status": "evaluated",
                "split": target_split,
                "metric_keys": sorted(metrics),
            }
        )
        LOGGER.info(
            "evaluation completed",
            extra={"run_id": context.run_id, "component": "workflow", "event": "evaluate.completed"},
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

    if modality == "multimodal":
        train = [
            Sample(
                id="m1",
                features={
                    "signal": [0.10, 0.24, 0.31, 0.18],
                    "amplitude": 0.95,
                    "sampling_rate": 16000,
                    "age": 49,
                    "spo2": 93,
                    "rr": 21,
                    "image": [[0.2, 0.3], [0.4, 0.5]],
                },
                label=0,
            ),
            Sample(
                id="m2",
                features={
                    "signal": [0.40, 0.52, 0.22, 0.36],
                    "amplitude": 1.20,
                    "sampling_rate": 16000,
                    "age": 67,
                    "spo2": 89,
                    "rr": 27,
                    "image": [[0.6, 0.7], [0.8, 0.9]],
                },
                label=1,
            ),
        ]
        val = [
            Sample(
                id="m3",
                features={
                    "signal": [0.22, 0.19, 0.14, 0.17],
                    "amplitude": 0.85,
                    "sampling_rate": 16000,
                    "age": 58,
                    "spo2": 92,
                    "rr": 23,
                    "image": [[0.3, 0.4], [0.5, 0.6]],
                },
                label=0,
            )
        ]
        test = [
            Sample(
                id="m4",
                features={
                    "signal": [0.61, 0.11, 0.43, 0.37],
                    "amplitude": 1.10,
                    "sampling_rate": 16000,
                    "age": 71,
                    "spo2": 87,
                    "rr": 29,
                    "image": [[0.7, 0.8], [0.9, 1.0]],
                },
                label=1,
            )
        ]
        return {"train": train, "val": val, "test": test}

    train = [
        Sample(id="t1", features={"age": 49, "spo2": 93, "rr": 21}, label=0),
        Sample(id="t2", features={"age": 67, "spo2": 89, "rr": 27}, label=1),
    ]
    val = [Sample(id="t3", features={"age": 58, "spo2": 92, "rr": 23}, label=0)]
    test = [Sample(id="t4", features={"age": 71, "spo2": 87, "rr": 29}, label=1)]
    return {"train": train, "val": val, "test": test}


def register_default_components() -> None:
    dataset_resolver_registry.register("builtin", BuiltinDatasetCatalog, overwrite=True)
    dataset_downloader_registry.register("local", LocalDatasetDownloader, overwrite=True)
    dataset_downloader_registry.register("huggingface", HuggingFaceDatasetDownloader, overwrite=True)
    dataset_downloader_registry.register("huggingface_respiratory", HuggingFaceRespiratoryDownloader, overwrite=True)
    dataset_verifier_registry.register("sha256", Sha256DatasetVerifier, overwrite=True)
    dataset_hook_registry.register("noop", NoOpDatasetHook, overwrite=True)

    evaluator_registry.register("classification_basic", BasicClassificationEvaluator, overwrite=True)

    model_registry.register("hf_audio_adapter", HFAudioModelAdapter, overwrite=True)
    model_registry.register("hf_image_adapter", HFImageModelAdapter, overwrite=True)
    model_registry.register("custom_model_adapter", CustomModelAdapter, overwrite=True)
    model_registry.register("user_defined_model_adapter", UserDefinedModelAdapter, overwrite=True)
    model_registry.register("hf_resp_audio_small", HFRespAudioSmallAdapter, overwrite=True)
    model_registry.register("hf_resp_audio_base", HFRespAudioBaseAdapter, overwrite=True)
    model_registry.register("hf_resp_vit_image", HFVitRespImageAdapter, overwrite=True)
    model_registry.register("custom_tabular_risk", CustomTabularRiskAdapter, overwrite=True)
    model_registry.register("custom_audio_cnn", CustomRespAudioCnnAdapter, overwrite=True)
    model_registry.register("custom_multimodal_fusion", CustomMultimodalFusionAdapter, overwrite=True)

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
    workflow_node_registry.register("resume", ResumeNode, overwrite=True)
    workflow_node_registry.register("train", TrainNode, overwrite=True)
    workflow_node_registry.register("multi_model_train", MultiModelTrainNode, overwrite=True)
    workflow_node_registry.register("evaluate", EvaluateNode, overwrite=True)
    workflow_node_registry.register("multi_model_evaluate", MultiModelEvaluateNode, overwrite=True)
    workflow_node_registry.register("export", ExportNode, overwrite=True)
