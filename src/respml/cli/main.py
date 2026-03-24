from __future__ import annotations

import argparse
import json
import logging

from respml.config.loader import load_experiment_config
from respml.core.errors import ConfigError, PlatformError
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

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    register_default_components()

    try:
        config = load_experiment_config(args.config)
    except ConfigError as exc:
        parser.error(str(exc))
        return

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
        print(json.dumps(state, indent=2, default=str))
        return

    raise PlatformError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
