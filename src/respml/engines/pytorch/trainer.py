from __future__ import annotations

import random
from typing import Any, Mapping

from respml.core.contracts import Batch, Prediction, RunContext, Sample
from respml.core.interfaces import FeaturePreprocessor, ModelAdapter, TrainingEngine


class PytorchTrainingEngine(TrainingEngine):
    """Engine skeleton that uses the model adapter contract for train/eval loops.

    This class is intentionally lightweight so model implementations can be swapped
    without changing orchestration code. Real optimizer/tensor logic can be added
    behind model adapter implementations later.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}
        self.epochs = int(self.params.get("epochs", 1))
        self.batch_size = max(1, int(self.params.get("batch_size", 8)))
        self.shuffle = bool(self.params.get("shuffle", True))

    def train(
        self,
        model: ModelAdapter,
        splits: dict[str, list[Sample]],
        preprocessors: list[FeaturePreprocessor],
        context: RunContext,
    ) -> Mapping[str, Any]:
        del preprocessors
        train_samples = list(splits.get("train", []))
        val_samples = list(splits.get("val", []))

        epoch_logs: list[dict[str, float]] = []
        for _epoch in range(1, self.epochs + 1):
            if self.shuffle:
                random.Random(context.seed).shuffle(train_samples)

            losses: list[float] = []
            for chunk in _chunked(train_samples, self.batch_size):
                metrics = model.train_step(
                    Batch(items=chunk, modality=context.modality),
                    context,
                )
                if "loss" in metrics:
                    losses.append(float(metrics["loss"]))

            avg_loss = sum(losses) / len(losses) if losses else 0.0
            val_accuracy = _compute_accuracy(model, val_samples, self.batch_size, context)
            epoch_logs.append({"loss": avg_loss, "val_accuracy": val_accuracy})

        last = epoch_logs[-1] if epoch_logs else {"loss": 0.0, "val_accuracy": 0.0}
        return {
            "engine": "pytorch",
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "loss": float(last["loss"]),
            "val_accuracy": float(last["val_accuracy"]),
            "history": epoch_logs,
        }


def _chunked(samples: list[Sample], batch_size: int) -> list[list[Sample]]:
    return [samples[i : i + batch_size] for i in range(0, len(samples), batch_size)]


def _compute_accuracy(
    model: ModelAdapter,
    samples: list[Sample],
    batch_size: int,
    context: RunContext,
) -> float:
    if not samples:
        return 0.0

    total = 0
    correct = 0
    for chunk in _chunked(samples, batch_size):
        predictions = model.predict(Batch(items=chunk, modality=context.modality), context)
        by_id: dict[str, Prediction] = {p.sample_id: p for p in predictions}
        for sample in chunk:
            pred = by_id.get(sample.id)
            if pred is None:
                continue
            label = pred.outputs.get("label")
            if sample.label is not None:
                total += 1
                if label == sample.label:
                    correct += 1

    if total == 0:
        return 0.0
    return correct / total
