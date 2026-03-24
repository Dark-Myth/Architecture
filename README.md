# Respiratory ML Platform

This repository contains a modular Python architecture for early respiratory disease prediction.

## Current Status

Phase 1 foundation is implemented:
- Interface-first contracts for data, preprocessing, model, and engine boundaries
- Registry-based plugin loading
- YAML + pydantic configuration validation
- Workflow inspection and basic execution scaffolding

Preprocessing baseline (Option 1) is implemented:
- Mandatory model preprocessors + optional user preprocessors in deterministic order
- Train-only fit lifecycle for fitted preprocessors
- Split-wise transform application and serialized preprocessor state snapshots

Hugging Face contract validation baseline (Option 2) is implemented:
- Model adapters declare required input fields and required preprocessors
- Data config declares available_fields and fails fast on contract mismatch
- Hugging Face adapters expose processor metadata checked during compatibility validation

Custom model + engine baseline (Option 3) is implemented:
- User-defined model adapter can import custom model classes via config
- PyTorch training engine skeleton runs train/eval loops through adapter contracts
- Train workflow node now records training metrics/history from engine output

Dataset subsystem baseline (Sprint 1) is implemented:
- Dataset acquisition interfaces and registries (resolver/downloader/verifier/hooks)
- Local and Hugging Face download providers with pluggable hook chain
- Dataset verification (required files + SHA-256) and provenance manifest generation
- CLI commands for dataset listing, download, and verification

Evaluation and safety-check baseline is implemented:
- Pluggable evaluator registry with a basic classification evaluator
- Workflow evaluate node producing metrics on configured split
- Safety checks for split leakage and class imbalance warnings

Checkpoint and resume baseline is implemented:
- Atomic checkpoint persistence with run metadata and state payload
- Resume workflow node that loads previous run payload and provenance
- Train workflow node emits checkpoint artifacts for replayability

Run observability enhancements are implemented:
- Run manifest generation linking config, model, preprocessing, training, evaluation, and checkpoint output
- CLI support for resume-run and checkpoint-info
- Manifest artifacts written under artifacts/manifests for auditability

Multi-model orchestration baseline is implemented:
- Workflow nodes: multi_model_train and multi_model_evaluate
- Continue-on-error model execution with per-model error capture
- Weighted voting aggregate summary and per-model metric outputs
- Parallel execution with worker cap and per-model checkpoints

Six-model adapter behavior is now hybrid:
- Hugging Face adapters support optional real model snapshot download for non-heuristic backend mode
- Offline-safe heuristic fallback remains default for deterministic architecture validation
- Custom adapters now follow paper-inspired scoring/fusion logic with explicit preprocessing contracts

HF adapter backend modes:
- `heuristic` (default): deterministic score surrogate with no network/model runtime
- `snapshot`: downloads HF model snapshot and records local model path metadata
- `transformers`: attempts live inference via `transformers` pipeline, with automatic fallback to heuristic when runtime/input requirements are not met

To enable live HF inference backends, install optional extras:

```bash
pip install -e .[hf_runtime]
```

See [configs/multi_model_example.yaml](configs/multi_model_example.yaml) for a six-model execution template.

## Quick Start

1. Install dependencies:

```bash
pip install -e .
```

2. Validate config:

```bash
respml validate-config --config configs/example.yaml
```

3. Inspect workflow:

```bash
respml inspect-workflow --config configs/example.yaml
```
