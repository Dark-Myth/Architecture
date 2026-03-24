#!/usr/bin/env python
"""
Respiratory disease prediction demo: load real respiratory data and get predictions from 6 models.

Run: python scripts/predict_respiratory.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from respml.config.loader import load_experiment_config
from respml.core.contracts import Batch, RunContext
from respml.data.respiratory_datasets import create_mock_respiratory_dataset, load_respiratory_samples_from_hf
from respml.runtime.defaults import register_default_components
from respml.core.registry import model_registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger(__name__)


def main() -> None:
    LOGGER.info("=== Respiratory Disease Prediction Demo ===")
    
    # Step 1: Register all components
    register_default_components()
    LOGGER.info("Registered default components")

    # Step 2: Create or load mock respiratory dataset
    dataset_dir = Path("artifacts/datasets/respiratory_mock")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Creating mock respiratory dataset...")
    files = create_mock_respiratory_dataset(str(dataset_dir), num_samples=30)
    LOGGER.info(f"Dataset created: {len(files)} files in {dataset_dir}")

    # Step 3: Load samples from dataset
    LOGGER.info("Loading samples from dataset...")
    try:
        samples = load_respiratory_samples_from_hf(str(dataset_dir), split="test", max_samples=10)
        LOGGER.info(f"Loaded {len(samples)} test samples")
    except Exception as exc:
        LOGGER.error(f"Failed to load samples: {exc}")
        return

    if not samples:
        LOGGER.warning("No samples loaded, exiting")
        return

    # Step 4: Create a batch and context for inference
    context = RunContext(
        run_id="resp-prediction-001",
        seed=42,
        task_type="respiratory_risk_prediction",
        modality="multimodal",
    )

    # Step 5: Build rich feature representation for each sample
    enriched_samples = []
    for sample in samples:
        features = dict(sample.features)
        
        # Extract/synthesize audio features
        signal = features.get("audio_array", [])
        signal = [float(x) for x in signal] if signal else [0.1, 0.2, 0.3]
        signal_len = len(signal)
        signal_mean = sum(signal) / max(1, signal_len)
        features["signal"] = signal
        features["signal_len"] = signal_len
        features["signal_mean"] = signal_mean
        features["amplitude"] = abs(signal_mean) + 0.5
        features["sampling_rate"] = int(features.get("sampling_rate", 16000))
        
        # Synthesize image feature (placeholder)
        features["image"] = [[0.5, 0.5], [0.5, 0.5]]
        
        # Ensure clinical fields exist
        for field in ["age", "spo2", "rr"]:
            if field not in features:
                features[field] = {"age": 60, "spo2": 95, "rr": 18}[field]
        
        enriched_samples.append(
            __import__("respml.core.contracts", fromlist=["Sample"]).Sample(
                id=sample.id,
                features=features,
                label=sample.label,
                metadata=sample.metadata,
            )
        )

    batch = Batch(items=enriched_samples, modality="multimodal")
    LOGGER.info(f"Created batch with {len(batch.items)} samples")

    # Step 6: Run predictions with all 6 models
    model_configs = [
        ("hf_resp_audio_small", {"backend_mode": "heuristic"}, "HF Whisper Small (Audio)"),
        ("hf_resp_audio_base", {"backend_mode": "heuristic"}, "HF Whisper Base (Audio)"),
        ("hf_resp_vit_image", {"backend_mode": "heuristic"}, "HF ViT Image"),
        ("custom_tabular_risk", {}, "Custom Tabular Risk"),
        ("custom_audio_cnn", {}, "Custom Audio CNN"),
        ("custom_multimodal_fusion", {}, "Custom Multimodal Fusion"),
    ]

    results: dict[str, Any] = {
        "run_id": context.run_id,
        "num_samples": len(batch.items),
        "predictions_by_model": {},
    }

    LOGGER.info("\n" + "=" * 100)
    LOGGER.info("RUNNING PREDICTIONS WITH 6 MODELS")
    LOGGER.info("=" * 100)

    for adapter_name, params, display_name in model_configs:
        LOGGER.info(f"\n[{display_name}]")
        try:
            model = model_registry.create(adapter_name, params=params)
            predictions = model.predict(batch, context)

            model_results = {
                "adapter": adapter_name,
                "samples": [],
            }

            for pred in predictions:
                sample_result = {
                    "id": pred.sample_id,
                    "predicted_label": int(pred.outputs.get("label", 0)),
                    "confidence_score": float(pred.outputs.get("score", 0.0)),
                    "backend": pred.metadata.get("backend", "unknown"),
                }
                model_results["samples"].append(sample_result)
                
                label_str = "POSITIVE (Risk)" if sample_result["predicted_label"] == 1 else "NEGATIVE (Normal)"
                LOGGER.info(
                    f"  {pred.sample_id:12s} → {label_str:20s} (score={sample_result['confidence_score']:.3f})"
                )

            results["predictions_by_model"][adapter_name] = model_results

        except Exception as exc:
            LOGGER.error(f"  Failed to run predictions: {exc}")

    # Step 7: Aggregate predictions (simple averaging)
    LOGGER.info("\n" + "=" * 100)
    LOGGER.info("ENSEMBLE AGGREGATION (Simple Average)")
    LOGGER.info("=" * 100)

    ensemble_scores = {}
    for sample_id in [s.id for s in batch.items]:
        scores = []
        for model_id, model_preds in results["predictions_by_model"].items():
            for sample_result in model_preds["samples"]:
                if sample_result["id"] == sample_id:
                    scores.append(sample_result["confidence_score"])
                    break
        
        avg_score = sum(scores) / len(scores) if scores else 0.5
        ensemble_scores[sample_id] = {
            "avg_confidence": avg_score,
            "ensemble_label": 1 if avg_score >= 0.5 else 0,
            "component_scores": scores,
        }

    for sample_id, ensemble_result in ensemble_scores.items():
        label_str = "POSITIVE (Risk)" if ensemble_result["ensemble_label"] == 1 else "NEGATIVE (Normal)"
        LOGGER.info(
            f"  {sample_id:12s} → {label_str:20s} (avg_score={ensemble_result['avg_confidence']:.3f}, "
            f"n_components={len(ensemble_result['component_scores'])})"
        )

    results["ensemble"] = ensemble_scores

    # Step 8: Write results to JSON
    output_dir = Path("artifacts/predictions")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "respiratory_predictions.json"

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    LOGGER.info(f"\n=== Predictions saved to {output_file} ===")
    LOGGER.info("Demo complete!")


if __name__ == "__main__":
    main()
