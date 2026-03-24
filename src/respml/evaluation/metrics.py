from __future__ import annotations

from typing import Any

from respml.core.contracts import Batch, RunContext, Sample
from respml.core.interfaces import Evaluator, ModelAdapter


class BasicClassificationEvaluator(Evaluator):
    """Computes simple classification metrics for binary tasks."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = params or {}

    def evaluate(
        self,
        model: ModelAdapter,
        samples: list[Sample],
        context: RunContext,
    ) -> dict[str, float]:
        if not samples:
            return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

        predictions = model.predict(Batch(items=samples, modality=context.modality), context)
        by_id = {p.sample_id: p for p in predictions}

        tp = fp = tn = fn = 0
        considered = 0
        for sample in samples:
            if sample.label is None:
                continue
            pred = by_id.get(sample.id)
            if pred is None:
                continue
            considered += 1
            y_true = int(sample.label)
            y_pred = int(pred.outputs.get("label", 0))

            if y_true == 1 and y_pred == 1:
                tp += 1
            elif y_true == 0 and y_pred == 1:
                fp += 1
            elif y_true == 0 and y_pred == 0:
                tn += 1
            elif y_true == 1 and y_pred == 0:
                fn += 1

        if considered == 0:
            return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

        accuracy = (tp + tn) / considered
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
