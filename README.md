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
