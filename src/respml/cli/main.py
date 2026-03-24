from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from respml.checkpoint.store import load_checkpoint
from respml.config.loader import load_experiment_config
from respml.config.schema import WorkflowNodeConfig
from respml.core.errors import ConfigError, PlatformError
from respml.data.manager import DatasetManager
from respml.observability.manifest import build_run_manifest, write_run_manifest
from respml.observability.logging import configure_logging
from respml.runtime.defaults import register_default_components
from respml.workflow.graph import execute_workflow

LOGGER = logging.getLogger("respml.cli")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="respml", description="Respiratory ML platform CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config", help="Validate an experiment YAML file")
    validate.add_argument("--config", required=True, help="Path to experiment YAML")

    inspect = subparsers.add_parser("inspect-workflow", help="Validate and inspect workflow nodes")
    inspect.add_argument("--config", required=True, help="Path to experiment YAML")

    run = subparsers.add_parser("run", help="Execute workflow nodes")
    run.add_argument("--config", required=True, help="Path to experiment YAML")

    resume = subparsers.add_parser("resume-run", help="Resume workflow from checkpoint and run")
    resume.add_argument("--config", required=True, help="Path to experiment YAML")
    resume.add_argument("--checkpoint", required=True, help="Path to checkpoint JSON file")

    checkpoint_info = subparsers.add_parser("checkpoint-info", help="Inspect checkpoint metadata")
    checkpoint_info.add_argument("--path", required=True, help="Path to checkpoint JSON file")

    list_ds = subparsers.add_parser("list-datasets", help="List built-in dataset catalog entries")
    list_ds.add_argument("--resolver", default="builtin", help="Dataset resolver name")

    dl_ds = subparsers.add_parser("download-dataset", help="Download or materialize dataset for config")
    dl_ds.add_argument("--config", required=True, help="Path to experiment YAML")

    verify_ds = subparsers.add_parser("verify-dataset", help="Verify dataset files for config")
    verify_ds.add_argument("--config", required=True, help="Path to experiment YAML")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    register_default_components()
    dataset_manager = DatasetManager()

    if args.command == "list-datasets":
        print(json.dumps(dataset_manager.list_datasets(resolver_name=args.resolver), indent=2))
        return

    if args.command == "checkpoint-info":
        try:
            checkpoint = load_checkpoint(args.path)
        except Exception as exc:
            parser.error(f"Failed to read checkpoint: {exc}")
            return
        print(json.dumps(checkpoint, indent=2, default=str))
        return

    try:
        overrides = {}
        if args.command == "resume-run":
            overrides = {"checkpoint": {"resume_from": args.checkpoint}}
        config = load_experiment_config(args.config, overrides=overrides)
    except ConfigError as exc:
        parser.error(str(exc))
        return

    if args.command == "resume-run":
        _ensure_resume_node(config)

    configure_logging(
        level=config.logging.level,
        output_dir=config.logging.output_dir,
        emit_json=config.logging.emit_json,
    )

    if args.command == "validate-config":
        LOGGER.info("config validated", extra={"run_id": config.run.run_id, "component": "cli", "event": "config.valid"})
        print("Configuration is valid")
        return

    if args.command == "inspect-workflow":
        nodes = [n.model_dump() for n in config.workflow.nodes]
        print(json.dumps({"run_id": config.run.run_id, "nodes": nodes}, indent=2))
        return

    if args.command == "run":
        state = execute_workflow(config)
        manifest_path = _emit_run_manifest(config, state)
        state["run_manifest_path"] = manifest_path
        print(json.dumps(state, indent=2, default=str))
        return

    if args.command == "resume-run":
        state = execute_workflow(config)
        manifest_path = _emit_run_manifest(config, state)
        state["run_manifest_path"] = manifest_path
        print(json.dumps(state, indent=2, default=str))
        return

    if args.command == "download-dataset":
        result = dataset_manager.download_from_config(config)
        LOGGER.info(
            "dataset downloaded",
            extra={"run_id": config.run.run_id, "component": "cli", "event": "dataset.downloaded"},
        )
        print(json.dumps(result, indent=2, default=str))
        return

    if args.command == "verify-dataset":
        result = dataset_manager.verify_from_config(config)
        LOGGER.info(
            "dataset verified",
            extra={"run_id": config.run.run_id, "component": "cli", "event": "dataset.verified"},
        )
        print(json.dumps(result, indent=2, default=str))
        return

    raise PlatformError(f"Unsupported command: {args.command}")


def _emit_run_manifest(config, state: dict[str, object]) -> str:
    manifest = build_run_manifest(config.model_dump(), state)
    logs_dir = Path(config.logging.output_dir)
    manifest_dir = logs_dir.parent / "manifests"
    return write_run_manifest(str(manifest_dir), config.run.run_id, manifest)


def _ensure_resume_node(config) -> None:
    nodes = list(config.workflow.nodes)
    has_resume = any(node.node_type == "resume" for node in nodes)
    if has_resume:
        return
    nodes.insert(0, WorkflowNodeConfig(id="resume_auto", node_type="resume", params={}))
    config.workflow.nodes = nodes


if __name__ == "__main__":
    main()
