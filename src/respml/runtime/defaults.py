from __future__ import annotations

import logging
from typing import Any

from respml.core.contracts import RunContext
from respml.core.interfaces import WorkflowNode
from respml.core.registry import workflow_node_registry

LOGGER = logging.getLogger("respml.workflow")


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
        state.setdefault("events", []).append(
            {
                "node": self.node_type,
                "status": "simulated",
                "epochs": self.params.get("epochs", 1),
                "model_ref": context.extras.get("model_ref"),
            }
        )
        LOGGER.info(
            "training simulated",
            extra={"run_id": context.run_id, "component": "workflow", "event": "train.simulated"},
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


def register_default_components() -> None:
    workflow_node_registry.register("validate", ValidateNode, overwrite=True)
    workflow_node_registry.register("train", TrainNode, overwrite=True)
    workflow_node_registry.register("export", ExportNode, overwrite=True)
