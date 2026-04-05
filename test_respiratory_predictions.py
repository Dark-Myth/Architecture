import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from respml.core.contracts import Batch, RunContext, Sample
from respml.core.registry import dataset_downloader_registry, model_registry
from respml.data.respiratory_datasets import create_mock_respiratory_dataset, load_respiratory_samples_from_hf
from respml.runtime.defaults import register_default_components


def _has_transformers_runtime() -> bool:
    try:
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def _build_enriched_samples(samples: list[Sample]) -> list[Sample]:
    enriched: list[Sample] = []
    for sample in samples:
        features = dict(sample.features)

        signal = features.get("audio_array", [0.1])
        if not isinstance(signal, list):
            signal = [0.1]
        signal = [float(x) for x in signal]
        signal_len = len(signal)
        signal_mean = sum(signal) / max(1, signal_len)

        features.update(
            {
                "signal": signal,
                "signal_len": signal_len,
                "signal_mean": signal_mean,
                "amplitude": abs(signal_mean) + 0.5,
                "sampling_rate": int(features.get("sampling_rate", 16000)),
                "image": [[0.5, 0.5], [0.5, 0.5]],
            }
        )

        for field in ["age", "spo2", "rr"]:
            if field not in features:
                features[field] = {"age": 60, "spo2": 95, "rr": 18}[field]

        enriched.append(
            Sample(
                id=sample.id,
                features=features,
                label=sample.label,
                metadata=sample.metadata,
            )
        )
    return enriched


def main() -> None:
    print("\n" + "=" * 100)
    print("RESPIRATORY DISEASE PREDICTION WITH 6 MODELS")
    print("=" * 100)

    register_default_components()
    print("\n✓ Registered all components")

    workspace_root = Path(__file__).parent
    dataset_dir = workspace_root / "artifacts" / "datasets" / "respiratory_real"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    print("\n✓ Attempting to download dataset from Hugging Face (ashraq/esc50)...")
    try:
        downloader = dataset_downloader_registry.create("huggingface_respiratory")
        downloader.download(
            "ashraq/esc50",
            str(dataset_dir),
            options={
                # Avoid torchcodec requirement unless user explicitly requests decoding.
                "decode_audio": False,
            },
        )
        samples = load_respiratory_samples_from_hf(str(dataset_dir), split="train", max_samples=5)
        print(f"  Loaded {len(samples)} HF samples")
    except Exception as exc:
        print(f"  HF fetch failed ({exc}). Falling back to mock data.")
        dataset_dir = workspace_root / "artifacts" / "datasets" / "respiratory_mock"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        create_mock_respiratory_dataset(str(dataset_dir), num_samples=15)
        samples = load_respiratory_samples_from_hf(str(dataset_dir), split="test", max_samples=5)
        print(f"  Loaded {len(samples)} mock test samples")

    enriched_samples = _build_enriched_samples(samples)

    batch = Batch(items=enriched_samples, modality="multimodal")
    context = RunContext(
        run_id="resp-prediction-001",
        seed=42,
        task_type="respiratory_risk_prediction",
        modality="multimodal",
    )

    transformers_available = _has_transformers_runtime()
    hf_backend_mode = "transformers" if transformers_available else "heuristic"
    if transformers_available:
        print("\n✓ transformers runtime detected, HF adapters use transformers backend")
    else:
        print("\n[!] transformers runtime not found, HF adapters use heuristic backend")

    models_to_test = [
        (
            "hf_resp_audio_small",
            {"backend_mode": hf_backend_mode, "model_ref": "MIT/ast-finetuned-audioset-10-10-0.4593"},
            "HF AST (Audio)",
        ),
        (
            "hf_resp_audio_base",
            {"backend_mode": hf_backend_mode, "model_ref": "MIT/ast-finetuned-speech-commands-v2"},
            "HF AST Commands (Audio)",
        ),
        (
            "hf_resp_vit_image",
            {"backend_mode": hf_backend_mode, "model_ref": "nickmuchi/vit-finetuned-chest-xray-pneumonia"},
            "HF ViT Pneumonia (Image)",
        ),
        ("custom_tabular_risk", {}, "Custom Tabular Risk"),
        ("custom_audio_cnn", {}, "Custom Audio CNN"),
        ("custom_multimodal_fusion", {}, "Custom Multimodal Fusion"),
    ]

    results = {
        "dataset_samples": len(batch.items),
        "models_tested": len(models_to_test),
        "hf_backend_mode": hf_backend_mode,
        "predictions": {},
    }

    print(f"\n{'=' * 100}")
    print(f"INFERENCE WITH 6 MODELS ({len(batch.items)} samples each)")
    print(f"{'=' * 100}\n")

    for adapter_name, params, display_name in models_to_test:
        try:
            model = model_registry.create(adapter_name, params=params)
            predictions = model.predict(batch, context)

            print(f"[{display_name}]")
            model_results = []

            for pred in predictions:
                score = float(pred.outputs.get("score", 0.0))
                label = int(pred.outputs.get("label", 0))
                label_text = "POSITIVE (High Risk)" if label == 1 else "NEGATIVE (Normal)"

                print(f"  {pred.sample_id:12s} -> {label_text:25s} (confidence: {score:.3f})")

                model_results.append(
                    {
                        "sample_id": pred.sample_id,
                        "prediction": label,
                        "score": score,
                        "confidence": float(pred.confidence) if pred.confidence else score,
                    }
                )

            if hasattr(model, "_hf_backend_error") and model._hf_backend_error:
                print(f"  [!] HF fallback used. Cause: {model._hf_backend_error}")

            results["predictions"][adapter_name] = model_results

        except Exception as exc:
            print(f"[{display_name}]")
            print(f"  ERROR: {str(exc)[:120]}")

    print(f"\n{'=' * 100}")
    print("ENSEMBLE VOTING (Simple Average)")
    print(f"{'=' * 100}\n")

    ensemble_results = {}
    for sample_id in [s.id for s in batch.items]:
        scores = []
        for model_preds in results["predictions"].values():
            for pred in model_preds:
                if pred["sample_id"] == sample_id:
                    scores.append(pred["score"])

        avg_score = sum(scores) / len(scores) if scores else 0.5
        ensemble_label = 1 if avg_score >= 0.5 else 0
        label_text = "POSITIVE (High Risk)" if ensemble_label == 1 else "NEGATIVE (Normal)"

        print(f"  {sample_id:12s} -> {label_text:25s} (avg_score: {avg_score:.3f}, voters: {len(scores)})")
        ensemble_results[sample_id] = {
            "consensus_label": ensemble_label,
            "average_score": avg_score,
            "num_voters": len(scores),
        }

    results["ensemble"] = ensemble_results

    output_file = workspace_root / "artifacts" / "predictions" / "respiratory_predictions_demo.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'=' * 100}")
    print(f"✓ Predictions saved to: {output_file}")
    print(f"  - {len(batch.items)} samples processed")
    print(f"  - {len(models_to_test)} models evaluated")
    print("  - Ensemble voting applied")
    print(f"{'=' * 100}\n")


if __name__ == "__main__":
    main()
