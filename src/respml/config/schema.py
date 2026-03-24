from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class RunConfig(BaseModel):
    run_id: str = Field(min_length=3, max_length=128)
    seed: int = Field(default=42, ge=0)
    task_type: str = Field(min_length=2)
    modality: Literal["tabular", "image", "audio", "multimodal"]


class DataConfig(BaseModel):
    source_type: str = Field(min_length=2)
    source_params: dict[str, Any] = Field(default_factory=dict)
    dataset_adapter: str = Field(min_length=2)
    available_fields: list[str] = Field(default_factory=list)
    split_ratio: dict[str, float] = Field(default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15})

    @field_validator("split_ratio")
    @classmethod
    def validate_split_ratio(cls, value: dict[str, float]) -> dict[str, float]:
        required = {"train", "val", "test"}
        missing = required - set(value)
        if missing:
            raise ValueError(f"split_ratio missing keys: {sorted(missing)}")
        total = sum(value.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split_ratio values must sum to 1.0, got {total}")
        return value


class DatasetAcquisitionConfig(BaseModel):
    provider: Literal["local", "huggingface", "http_archive"] = "local"
    source_ref: str = ""
    dataset_id: str | None = None
    target_dir: str = "artifacts/datasets/default"
    expected_hashes: dict[str, str] = Field(default_factory=dict)
    required_files: list[str] = Field(default_factory=list)
    hooks: dict[str, list[str]] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    model_source: Literal["huggingface", "local", "custom"]
    model_ref: str = Field(min_length=2)
    model_adapter: str = Field(min_length=2)
    model_params: dict[str, Any] = Field(default_factory=dict)


class PreprocessingConfig(BaseModel):
    optional_preprocessors: list[str] = Field(default_factory=list)
    preprocessor_params: dict[str, dict[str, Any]] = Field(default_factory=dict)


class TrainingConfig(BaseModel):
    engine: str = Field(default="pytorch")
    epochs: int = Field(default=3, ge=1)
    batch_size: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0)
    mixed_precision: bool = False
    multi_gpu: bool = False


class EvaluationConfig(BaseModel):
    enabled: bool = True
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class CheckpointConfig(BaseModel):
    enabled: bool = True
    target_dir: str = "artifacts/checkpoints"
    file_name: str | None = None
    resume_from: str | None = None


class WorkflowNodeConfig(BaseModel):
    id: str = Field(min_length=2)
    node_type: str = Field(min_length=2)
    params: dict[str, Any] = Field(default_factory=dict)


class WorkflowConfig(BaseModel):
    mode: Literal["linear", "graph"] = "linear"
    nodes: list[WorkflowNodeConfig] = Field(default_factory=list)


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    output_dir: str = "artifacts/logs"
    emit_json: bool = True


class ExperimentConfig(BaseModel):
    run: RunConfig
    data: DataConfig
    acquisition: DatasetAcquisitionConfig = Field(default_factory=DatasetAcquisitionConfig)
    model: ModelConfig
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
