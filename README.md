# Respiratory ML Platform

This repository contains a modular Python architecture for early respiratory disease prediction.

## Current Status

Phase 1 foundation is implemented:
- Interface-first contracts for data, preprocessing, model, and engine boundaries
- Registry-based plugin loading
- YAML + pydantic configuration validation
- Workflow inspection and basic execution scaffolding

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
