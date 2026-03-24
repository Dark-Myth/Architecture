from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable, Mapping

from respml.core.contracts import Batch, Prediction, RunContext, Sample


class DataSource(ABC):
    """Loads raw records from external systems."""

    @abstractmethod
    def read_records(self) -> Iterable[Mapping[str, Any]]:
        raise NotImplementedError


class DatasetAdapter(ABC):
    """Converts raw records into canonical samples and splits."""

    @abstractmethod
    def load(self, source: DataSource, context: RunContext) -> list[Sample]:
        raise NotImplementedError

    @abstractmethod
    def split(self, samples: list[Sample], context: RunContext) -> dict[str, list[Sample]]:
        raise NotImplementedError


class DatasetResolver(ABC):
    """Resolves dataset IDs into concrete provider/source definitions."""

    @abstractmethod
    def list_datasets(self) -> list[Mapping[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def resolve(self, dataset_id: str, context: Mapping[str, Any]) -> Mapping[str, Any]:
        raise NotImplementedError


class DatasetDownloader(ABC):
    """Downloads or materializes datasets into a local target directory."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def download(
        self,
        source_ref: str,
        target_dir: str,
        options: Mapping[str, Any] | None = None,
    ) -> list[str]:
        raise NotImplementedError


class DatasetVerifier(ABC):
    """Verifies downloaded datasets using expected file and hash constraints."""

    @abstractmethod
    def verify(
        self,
        target_dir: str,
        required_files: list[str] | None = None,
        expected_hashes: Mapping[str, str] | None = None,
    ) -> Mapping[str, Any]:
        raise NotImplementedError


class DatasetHook(ABC):
    """Hook contract for extending dataset lifecycle behavior."""

    @property
    @abstractmethod
    def hook_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def run(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        raise NotImplementedError


class FeaturePreprocessor(ABC):
    """Defines fit/transform lifecycle for preprocessing stages."""

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    def requires_fit(self) -> bool:
        return False

    @property
    def is_mandatory_for_model(self) -> bool:
        return False

    def fit(self, samples: list[Sample], context: RunContext) -> None:
        del samples, context

    def get_state(self) -> dict[str, Any]:
        return {}

    def load_state(self, state: Mapping[str, Any]) -> None:
        del state

    @abstractmethod
    def transform(self, samples: list[Sample], context: RunContext) -> list[Sample]:
        raise NotImplementedError


class ModelAdapter(ABC):
    """Wraps model source specifics behind a common contract."""

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def supported_modalities(self) -> set[str]:
        raise NotImplementedError

    @abstractmethod
    def required_preprocessors(self) -> list[str]:
        raise NotImplementedError

    def required_input_fields(self) -> set[str]:
        return set()

    def contract_metadata(self) -> Mapping[str, Any]:
        return {}

    @abstractmethod
    def train_step(self, batch: Batch, context: RunContext) -> Mapping[str, float]:
        raise NotImplementedError

    @abstractmethod
    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        raise NotImplementedError


class TrainingEngine(ABC):
    """Coordinates epochs, batching, optimization, and callbacks."""

    @abstractmethod
    def train(
        self,
        model: ModelAdapter,
        splits: dict[str, list[Sample]],
        preprocessors: list[FeaturePreprocessor],
        context: RunContext,
    ) -> Mapping[str, Any]:
        raise NotImplementedError


class Evaluator(ABC):
    """Computes metrics for validation/test splits."""

    @abstractmethod
    def evaluate(
        self,
        model: ModelAdapter,
        samples: list[Sample],
        context: RunContext,
    ) -> Mapping[str, float]:
        raise NotImplementedError


class InferenceEngine(ABC):
    """Runs inference with a model on canonical samples."""

    @abstractmethod
    def run(self, model: ModelAdapter, samples: list[Sample], context: RunContext) -> list[Prediction]:
        raise NotImplementedError


class WorkflowNode(ABC):
    """Composable node abstraction for user-defined workflows."""

    @property
    @abstractmethod
    def node_type(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def execute(self, state: dict[str, Any], context: RunContext) -> dict[str, Any]:
        raise NotImplementedError


class ArtifactStore(ABC):
    """Persists and loads run artifacts such as checkpoints and manifests."""

    @abstractmethod
    def save(self, key: str, payload: Any, context: RunContext) -> str:
        raise NotImplementedError

    @abstractmethod
    def load(self, key: str, context: RunContext) -> Any:
        raise NotImplementedError
