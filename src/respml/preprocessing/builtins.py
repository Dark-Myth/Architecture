from __future__ import annotations

from statistics import mean
from typing import Any

from respml.core.contracts import RunContext, Sample
from respml.core.interfaces import FeaturePreprocessor


class BaseConfiguredPreprocessor(FeaturePreprocessor):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    def get_state(self) -> dict[str, Any]:
        return {"params": self.params}

    def load_state(self, state: dict[str, Any]) -> None:
        self.params = dict(state.get("params", {}))


class PassThroughPreprocessor(BaseConfiguredPreprocessor):
    @property
    def name(self) -> str:
        return "passthrough"

    def transform(self, samples: list[Sample], context: RunContext) -> list[Sample]:
        del context
        return samples


class AudioAmplitudeNormalizationPreprocessor(BaseConfiguredPreprocessor):
    @property
    def name(self) -> str:
        return "audio_amplitude_norm"

    @property
    def is_mandatory_for_model(self) -> bool:
        return True

    def transform(self, samples: list[Sample], context: RunContext) -> list[Sample]:
        del context
        normalized: list[Sample] = []
        scale = float(self.params.get("scale", 1.0))
        for sample in samples:
            features = dict(sample.features)
            amp = features.get("amplitude")
            if isinstance(amp, (int, float)):
                features["amplitude"] = amp / scale if scale else amp
            normalized.append(
                Sample(
                    id=sample.id,
                    features=features,
                    label=sample.label,
                    metadata=sample.metadata,
                )
            )
        return normalized


class AudioFeatureExtractorPreprocessor(BaseConfiguredPreprocessor):
    @property
    def name(self) -> str:
        return "audio_feature_extractor"

    @property
    def is_mandatory_for_model(self) -> bool:
        return True

    def transform(self, samples: list[Sample], context: RunContext) -> list[Sample]:
        del context
        extracted: list[Sample] = []
        for sample in samples:
            features = dict(sample.features)
            signal = features.get("signal")
            if isinstance(signal, list) and signal:
                features["signal_mean"] = mean(float(v) for v in signal)
                features["signal_len"] = len(signal)
            extracted.append(
                Sample(
                    id=sample.id,
                    features=features,
                    label=sample.label,
                    metadata=sample.metadata,
                )
            )
        return extracted


class ImageResizeMetadataPreprocessor(BaseConfiguredPreprocessor):
    @property
    def name(self) -> str:
        return "image_resize"

    @property
    def is_mandatory_for_model(self) -> bool:
        return True

    def transform(self, samples: list[Sample], context: RunContext) -> list[Sample]:
        del context
        width = int(self.params.get("width", 224))
        height = int(self.params.get("height", 224))
        transformed: list[Sample] = []
        for sample in samples:
            metadata = dict(sample.metadata)
            metadata["target_size"] = [width, height]
            transformed.append(
                Sample(
                    id=sample.id,
                    features=sample.features,
                    label=sample.label,
                    metadata=metadata,
                )
            )
        return transformed


class TabularZScorePreprocessor(BaseConfiguredPreprocessor):
    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params=params)
        self._means: dict[str, float] = {}
        self._std_like: dict[str, float] = {}

    @property
    def name(self) -> str:
        return "tabular_zscore"

    @property
    def requires_fit(self) -> bool:
        return True

    def fit(self, samples: list[Sample], context: RunContext) -> None:
        del context
        stats: dict[str, list[float]] = {}
        for sample in samples:
            for key, value in sample.features.items():
                if isinstance(value, (int, float)):
                    stats.setdefault(key, []).append(float(value))

        for key, values in stats.items():
            if not values:
                continue
            mu = mean(values)
            variance = mean((v - mu) ** 2 for v in values)
            # Use a small epsilon fallback to avoid division by zero.
            std = variance ** 0.5 if variance > 0 else 1.0
            self._means[key] = mu
            self._std_like[key] = std

    def transform(self, samples: list[Sample], context: RunContext) -> list[Sample]:
        del context
        transformed: list[Sample] = []
        for sample in samples:
            features = dict(sample.features)
            for key, value in list(features.items()):
                if key in self._means and isinstance(value, (int, float)):
                    features[key] = (float(value) - self._means[key]) / self._std_like[key]
            transformed.append(
                Sample(
                    id=sample.id,
                    features=features,
                    label=sample.label,
                    metadata=sample.metadata,
                )
            )
        return transformed

    def get_state(self) -> dict[str, Any]:
        base = super().get_state()
        base["means"] = self._means
        base["std_like"] = self._std_like
        return base

    def load_state(self, state: dict[str, Any]) -> None:
        super().load_state(state)
        self._means = {str(k): float(v) for k, v in dict(state.get("means", {})).items()}
        self._std_like = {str(k): float(v) for k, v in dict(state.get("std_like", {})).items()}


class NoiseReductionPreprocessor(BaseConfiguredPreprocessor):
    @property
    def name(self) -> str:
        return "noise_reduction"

    def transform(self, samples: list[Sample], context: RunContext) -> list[Sample]:
        del context
        level = str(self.params.get("level", "low"))
        transformed: list[Sample] = []
        for sample in samples:
            metadata = dict(sample.metadata)
            metadata["noise_reduction_level"] = level
            transformed.append(
                Sample(
                    id=sample.id,
                    features=sample.features,
                    label=sample.label,
                    metadata=metadata,
                )
            )
        return transformed


class AmplitudeNormalizationAliasPreprocessor(AudioAmplitudeNormalizationPreprocessor):
    @property
    def name(self) -> str:
        return "amplitude_normalization"
