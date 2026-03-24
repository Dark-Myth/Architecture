from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from respml.core.contracts import Batch, Prediction, RunContext
from respml.core.errors import ContractMismatchError
from respml.core.interfaces import ModelAdapter


class _HeuristicModelAdapter(ModelAdapter):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}
        self.backend_mode = str(self.params.get("backend_mode", "heuristic")).strip().lower()
        self.model_ref = str(self.params.get("model_ref", "")).strip()
        self.model_path: str | None = None
        self._hf_loaded = False
        self._hf_backend_error: str | None = None

    @property
    def name(self) -> str:
        return str(self.params.get("name", self.__class__.__name__.lower()))

    @property
    def supported_modalities(self) -> set[str]:
        return {"tabular", "audio", "image", "multimodal"}

    def required_preprocessors(self) -> list[str]:
        return ["passthrough"]

    def required_input_fields(self) -> set[str]:
        return set()

    def contract_metadata(self) -> Mapping[str, Any]:
        return {}

    def train_step(self, batch: Batch, context: RunContext) -> Mapping[str, float]:
        del context
        positives = sum(1 for item in batch.items if item.label == 1)
        total = max(1, len(batch.items))
        loss = 1.0 - (positives / total)
        return {"loss": float(loss)}

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        del context
        return self._heuristic_predict(batch)

    def _heuristic_predict(self, batch: Batch) -> list[Prediction]:
        outputs: list[Prediction] = []
        for item in batch.items:
            score = _risk_score(item.features)
            label = 1 if score >= 0.5 else 0
            outputs.append(
                Prediction(
                    sample_id=item.id,
                    outputs={"label": label, "score": score},
                    confidence=score,
                )
            )
        return outputs

    def _validate_hf_mode(self) -> None:
        allowed = {"heuristic", "snapshot", "transformers"}
        if self.backend_mode not in allowed:
            raise ContractMismatchError(
                f"Unsupported backend_mode '{self.backend_mode}'. Expected one of: {sorted(allowed)}"
            )

    def _record_backend_error(self, exc: Exception) -> None:
        self._hf_backend_error = str(exc)


class HFRespAudioSmallAdapter(_HeuristicModelAdapter):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params=params)
        self._initialize_hf_assets()

    def required_preprocessors(self) -> list[str]:
        return ["audio_feature_extractor", "audio_amplitude_norm"]

    def required_input_fields(self) -> set[str]:
        return {"signal", "amplitude"}

    def contract_metadata(self) -> Mapping[str, Any]:
        return {
            "hf_processor": "feature_extractor",
            "hf_family": "whisper_small",
            "backend_mode": self.backend_mode,
            "hf_loaded": self._hf_loaded,
            "hf_model_path": self.model_path,
            "hf_backend_error": self._hf_backend_error,
        }

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        if self.backend_mode != "transformers":
            return self._heuristic_predict(batch)
        return _predict_with_hf_audio(
            batch=batch,
            model_ref=self.model_ref,
            model_path=self.model_path,
            fallback=self._heuristic_predict,
            on_error=self._record_backend_error,
        )

    def _initialize_hf_assets(self) -> None:
        self._validate_hf_mode()
        if self.backend_mode == "heuristic":
            return
        if not self.model_ref:
            raise ContractMismatchError("HFRespAudioSmallAdapter requires model_ref for non-heuristic backend")
        self.model_path = _download_hf_model(
            model_ref=self.model_ref,
            revision=self.params.get("revision"),
            token_env=str(self.params.get("token_env", "HF_TOKEN")),
            cache_dir=self.params.get("hf_cache_dir"),
        )
        self._hf_loaded = True


class HFRespAudioBaseAdapter(_HeuristicModelAdapter):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params=params)
        self._initialize_hf_assets()

    def required_preprocessors(self) -> list[str]:
        return ["audio_feature_extractor", "audio_amplitude_norm"]

    def required_input_fields(self) -> set[str]:
        return {"signal", "amplitude"}

    def contract_metadata(self) -> Mapping[str, Any]:
        return {
            "hf_processor": "feature_extractor",
            "hf_family": "whisper_base",
            "backend_mode": self.backend_mode,
            "hf_loaded": self._hf_loaded,
            "hf_model_path": self.model_path,
            "hf_backend_error": self._hf_backend_error,
        }

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        if self.backend_mode != "transformers":
            return self._heuristic_predict(batch)
        return _predict_with_hf_audio(
            batch=batch,
            model_ref=self.model_ref,
            model_path=self.model_path,
            fallback=self._heuristic_predict,
            on_error=self._record_backend_error,
        )

    def _initialize_hf_assets(self) -> None:
        self._validate_hf_mode()
        if self.backend_mode == "heuristic":
            return
        if not self.model_ref:
            raise ContractMismatchError("HFRespAudioBaseAdapter requires model_ref for non-heuristic backend")
        self.model_path = _download_hf_model(
            model_ref=self.model_ref,
            revision=self.params.get("revision"),
            token_env=str(self.params.get("token_env", "HF_TOKEN")),
            cache_dir=self.params.get("hf_cache_dir"),
        )
        self._hf_loaded = True


class HFVitRespImageAdapter(_HeuristicModelAdapter):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params=params)
        self._initialize_hf_assets()

    def required_preprocessors(self) -> list[str]:
        return ["image_resize"]

    def required_input_fields(self) -> set[str]:
        return {"image"}

    def contract_metadata(self) -> Mapping[str, Any]:
        return {
            "hf_processor": "image_processor",
            "hf_family": "vit_base",
            "backend_mode": self.backend_mode,
            "hf_loaded": self._hf_loaded,
            "hf_model_path": self.model_path,
            "hf_backend_error": self._hf_backend_error,
        }

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        if self.backend_mode != "transformers":
            return self._heuristic_predict(batch)
        return _predict_with_hf_image(
            batch=batch,
            model_ref=self.model_ref,
            model_path=self.model_path,
            fallback=self._heuristic_predict,
            on_error=self._record_backend_error,
        )

    def _initialize_hf_assets(self) -> None:
        self._validate_hf_mode()
        if self.backend_mode == "heuristic":
            return
        if not self.model_ref:
            raise ContractMismatchError("HFVitRespImageAdapter requires model_ref for non-heuristic backend")
        self.model_path = _download_hf_model(
            model_ref=self.model_ref,
            revision=self.params.get("revision"),
            token_env=str(self.params.get("token_env", "HF_TOKEN")),
            cache_dir=self.params.get("hf_cache_dir"),
        )
        self._hf_loaded = True


class CustomTabularRiskAdapter(_HeuristicModelAdapter):
    def required_preprocessors(self) -> list[str]:
        return ["tabular_zscore"]

    def required_input_fields(self) -> set[str]:
        return {"age", "spo2", "rr"}

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        del context
        results: list[Prediction] = []
        for item in batch.items:
            age = float(item.features.get("age", 50.0))
            spo2 = float(item.features.get("spo2", 95.0))
            rr = float(item.features.get("rr", 18.0))

            # Paper-inspired clinical risk heuristic: lower SpO2 and higher RR increase risk.
            score = 0.0
            score += max(0.0, age - 45.0) / 80.0
            score += max(0.0, 94.0 - spo2) / 12.0
            score += max(0.0, rr - 18.0) / 16.0
            score = max(0.0, min(1.0, score))

            results.append(
                Prediction(
                    sample_id=item.id,
                    outputs={"label": 1 if score >= 0.5 else 0, "score": score},
                    confidence=score,
                    metadata={"algorithm": "paper_tabular_risk_heuristic"},
                )
            )
        return results


class CustomRespAudioCnnAdapter(_HeuristicModelAdapter):
    def required_preprocessors(self) -> list[str]:
        return ["audio_feature_extractor", "audio_amplitude_norm"]

    def required_input_fields(self) -> set[str]:
        return {"signal", "amplitude"}

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        del context
        results: list[Prediction] = []
        for item in batch.items:
            signal_len = float(item.features.get("signal_len", 0.0))
            signal_mean = float(item.features.get("signal_mean", 0.2))
            amplitude = float(item.features.get("amplitude", 1.0))

            # CNN-inspired surrogate score from extracted temporal stats.
            score = 0.0
            score += max(0.0, signal_mean - 0.2) * 1.6
            score += max(0.0, amplitude - 1.0) * 0.6
            score += max(0.0, min(1.0, signal_len / 5000.0)) * 0.2
            score = max(0.0, min(1.0, score))

            results.append(
                Prediction(
                    sample_id=item.id,
                    outputs={"label": 1 if score >= 0.5 else 0, "score": score},
                    confidence=score,
                    metadata={"algorithm": "paper_audio_cnn_surrogate"},
                )
            )
        return results


class CustomMultimodalFusionAdapter(_HeuristicModelAdapter):
    def required_preprocessors(self) -> list[str]:
        return ["audio_feature_extractor", "audio_amplitude_norm", "tabular_zscore"]

    def required_input_fields(self) -> set[str]:
        return {"signal", "amplitude", "age", "spo2", "rr"}

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        del context
        results: list[Prediction] = []
        for item in batch.items:
            age = float(item.features.get("age", 50.0))
            spo2 = float(item.features.get("spo2", 95.0))
            rr = float(item.features.get("rr", 18.0))
            audio_mean = float(item.features.get("signal_mean", 0.2))
            amplitude = float(item.features.get("amplitude", 1.0))

            clinical = max(0.0, min(1.0, (max(0.0, 94.0 - spo2) / 12.0) + (max(0.0, rr - 18.0) / 16.0)))
            demographic = max(0.0, min(1.0, max(0.0, age - 45.0) / 80.0))
            audio = max(0.0, min(1.0, (max(0.0, audio_mean - 0.2) * 1.5) + (max(0.0, amplitude - 1.0) * 0.5)))

            # Late-fusion weighted score.
            score = (0.45 * clinical) + (0.20 * demographic) + (0.35 * audio)
            score = max(0.0, min(1.0, score))

            results.append(
                Prediction(
                    sample_id=item.id,
                    outputs={"label": 1 if score >= 0.5 else 0, "score": score},
                    confidence=score,
                    metadata={"algorithm": "paper_multimodal_late_fusion"},
                )
            )
        return results


def _risk_score(features: Mapping[str, Any]) -> float:
    spo2 = float(features.get("spo2", 94))
    rr = float(features.get("rr", 20))
    amplitude = float(features.get("amplitude", 1.0))
    signal_mean = float(features.get("signal_mean", 0.2))

    score = 0.0
    score += max(0.0, 94.0 - spo2) / 20.0
    score += max(0.0, rr - 18.0) / 20.0
    score += max(0.0, amplitude - 1.0) / 4.0
    score += max(0.0, signal_mean - 0.2)

    return max(0.0, min(1.0, score / 2.0))


def _download_hf_model(
    model_ref: str,
    revision: str | None = None,
    token_env: str = "HF_TOKEN",
    cache_dir: str | None = None,
) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ContractMismatchError(
            "huggingface_hub is required for non-heuristic HF backend. Install with: pip install huggingface_hub"
        ) from exc

    token = os.getenv(token_env)
    path = snapshot_download(
        repo_id=model_ref,
        repo_type="model",
        revision=revision,
        token=token,
        cache_dir=cache_dir,
    )
    return str(path)


def _predict_with_hf_audio(
    batch: Batch,
    model_ref: str,
    model_path: str | None,
    fallback: Any,
    on_error: Any,
) -> list[Prediction]:
    try:
        classifier = _load_transformers_pipeline(
            task="audio-classification",
            model_ref=model_ref,
            model_path=model_path,
        )
        outputs: list[Prediction] = []
        for item in batch.items:
            model_input = _audio_input_from_features(item.features)
            if model_input is None:
                raise ValueError("Audio sample missing audio_path or signal")
            raw = classifier(model_input)
            score = _extract_positive_score(raw)
            outputs.append(
                Prediction(
                    sample_id=item.id,
                    outputs={"label": 1 if score >= 0.5 else 0, "score": score},
                    confidence=score,
                    metadata={"backend": "transformers_audio"},
                )
            )
        return outputs
    except Exception as exc:
        on_error(exc)
        outputs = fallback(batch)
        return [
            Prediction(
                sample_id=pred.sample_id,
                outputs=pred.outputs,
                confidence=pred.confidence,
                metadata={**dict(pred.metadata), "backend": "heuristic_fallback"},
            )
            for pred in outputs
        ]


def _predict_with_hf_image(
    batch: Batch,
    model_ref: str,
    model_path: str | None,
    fallback: Any,
    on_error: Any,
) -> list[Prediction]:
    try:
        classifier = _load_transformers_pipeline(
            task="image-classification",
            model_ref=model_ref,
            model_path=model_path,
        )
        outputs: list[Prediction] = []
        for item in batch.items:
            model_input = _image_input_from_features(item.features)
            if model_input is None:
                raise ValueError("Image sample missing image_path or image")
            raw = classifier(model_input)
            score = _extract_positive_score(raw)
            outputs.append(
                Prediction(
                    sample_id=item.id,
                    outputs={"label": 1 if score >= 0.5 else 0, "score": score},
                    confidence=score,
                    metadata={"backend": "transformers_image"},
                )
            )
        return outputs
    except Exception as exc:
        on_error(exc)
        outputs = fallback(batch)
        return [
            Prediction(
                sample_id=pred.sample_id,
                outputs=pred.outputs,
                confidence=pred.confidence,
                metadata={**dict(pred.metadata), "backend": "heuristic_fallback"},
            )
            for pred in outputs
        ]


def _load_transformers_pipeline(task: str, model_ref: str, model_path: str | None) -> Any:
    try:
        from transformers import pipeline  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ContractMismatchError(
            "transformers backend requires transformers. Install with: pip install transformers"
        ) from exc

    model_id = model_path or model_ref
    if not model_id:
        raise ContractMismatchError("transformers backend requires model_ref")
    return pipeline(task=task, model=model_id)


def _audio_input_from_features(features: Mapping[str, Any]) -> Any | None:
    audio_path = features.get("audio_path")
    if isinstance(audio_path, str) and audio_path.strip() and Path(audio_path).exists():
        return audio_path

    signal = features.get("signal")
    if isinstance(signal, (list, tuple)) and signal:
        sampling_rate = int(features.get("sampling_rate", 16000))
        try:
            import numpy as np  # type: ignore[import-not-found]
            return {"array": np.asarray(signal, dtype="float32"), "sampling_rate": sampling_rate}
        except ImportError:
            # Keep a plain list fallback so mocked/local pipeline tests can still execute.
            return {"array": [float(x) for x in signal], "sampling_rate": sampling_rate}

    return None


def _image_input_from_features(features: Mapping[str, Any]) -> Any | None:
    image_path = features.get("image_path")
    if isinstance(image_path, str) and image_path.strip() and Path(image_path).exists():
        return image_path

    image = features.get("image")
    if image is not None:
        return image

    return None


def _extract_positive_score(raw_output: Any) -> float:
    candidates = raw_output if isinstance(raw_output, list) else [raw_output]
    if not candidates:
        return 0.5

    positive_labels = {
        "positive",
        "disease",
        "abnormal",
        "pneumonia",
        "covid",
        "pathological",
        "label_1",
        "1",
    }

    best_label = ""
    best_score = 0.0
    for item in candidates:
        if not isinstance(item, Mapping):
            continue
        label = str(item.get("label", "")).strip().lower()
        score = float(item.get("score", 0.0))
        if score > best_score:
            best_score = score
            best_label = label
        if label in positive_labels:
            return max(0.0, min(1.0, score))

    # Fallback to max candidate score when class semantics are unknown.
    if best_label:
        return max(0.0, min(1.0, best_score))
    return 0.5
