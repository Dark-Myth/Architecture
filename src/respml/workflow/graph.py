from __future__ import annotations

from typing import Any

from respml.config.schema import ExperimentConfig
from respml.core.contracts import RunContext
from respml.core.errors import ContractMismatchError, WorkflowExecutionError
from respml.core.registry import (
    dataset_downloader_registry,
    dataset_resolver_registry,
    model_registry,
    preprocessor_registry,
    training_engine_registry,
    workflow_node_registry,
)


def build_run_context(config: ExperimentConfig) -> RunContext:
    return RunContext(
        run_id=config.run.run_id,
        seed=config.run.seed,
        task_type=config.run.task_type,
        modality=config.run.modality,
        extras={
            "model_source": config.model.model_source,
            "model_ref": config.model.model_ref,
        },
    )


def validate_component_compatibility(config: ExperimentConfig) -> None:
    if not workflow_node_registry.exists("train"):
        return

    if not training_engine_registry.exists(config.training.engine):
        raise ContractMismatchError(
            f"Training engine '{config.training.engine}' is not registered"
        )

    if not dataset_downloader_registry.exists(config.acquisition.provider):
        raise ContractMismatchError(
            f"Dataset provider '{config.acquisition.provider}' is not registered"
        )

    if config.acquisition.dataset_id and not dataset_resolver_registry.exists("builtin"):
        raise ContractMismatchError("Dataset resolver 'builtin' is not registered")

    if not model_registry.exists(config.model.model_adapter):
        raise ContractMismatchError(
            f"Model adapter '{config.model.model_adapter}' is not registered"
        )

    model = model_registry.create(
        config.model.model_adapter,
        params={
            **config.model.model_params,
            "model_ref": config.model.model_ref,
        },
    )

    if config.run.modality not in model.supported_modalities and "multimodal" not in model.supported_modalities:
        raise ContractMismatchError(
            f"Model adapter '{config.model.model_adapter}' does not support modality '{config.run.modality}'"
        )

    required = model.required_preprocessors()
    for name in required:
        if not preprocessor_registry.exists(name):
            raise ContractMismatchError(
                f"Required preprocessor '{name}' for model '{config.model.model_adapter}' is not registered"
            )

    declared_fields = {field.strip() for field in config.data.available_fields if field.strip()}
    required_fields = model.required_input_fields()
    if required_fields and not declared_fields:
        raise ContractMismatchError(
            "Data config must declare available_fields when model defines required_input_fields"
        )
    missing_fields = sorted(required_fields - declared_fields)
    if missing_fields:
        raise ContractMismatchError(
            f"Model adapter '{config.model.model_adapter}' requires missing data fields: {missing_fields}"
        )

    if config.model.model_source == "huggingface":
        metadata = model.contract_metadata()
        if "hf_processor" not in metadata:
            raise ContractMismatchError(
                f"Model adapter '{config.model.model_adapter}' must provide hf_processor metadata"
            )

    for name in config.preprocessing.optional_preprocessors:
        if not preprocessor_registry.exists(name):
            raise ContractMismatchError(
                f"Optional preprocessor '{name}' is not registered"
            )

    if config.run.modality == "multimodal" and config.model.model_source == "huggingface":
        if "audio" not in config.model.model_ref and "vision" not in config.model.model_ref:
            raise ContractMismatchError(
                "Multimodal + huggingface config requires explicit model_ref indicating modality support"
            )


def execute_workflow(config: ExperimentConfig) -> dict[str, Any]:
    context = build_run_context(config)
    validate_component_compatibility(config)

    state: dict[str, Any] = {
        "config": config.model_dump(),
        "events": [],
    }

    nodes = config.workflow.nodes
    if not nodes:
        return state

    for node_cfg in nodes:
        try:
            node = workflow_node_registry.create(node_cfg.node_type, params=node_cfg.params)
            state = node.execute(state=state, context=context)
        except Exception as exc:
            raise WorkflowExecutionError(
                f"Workflow node '{node_cfg.id}' ({node_cfg.node_type}) failed: {exc}"
            ) from exc

    return state
