from __future__ import annotations

from typing import Any

from respml.config.schema import ExperimentConfig
from respml.core.contracts import RunContext
from respml.core.errors import ContractMismatchError, WorkflowExecutionError
from respml.core.registry import workflow_node_registry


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
