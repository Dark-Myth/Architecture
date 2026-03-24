from __future__ import annotations

from respml.core.contracts import Batch, Prediction, RunContext


class FixtureUserModel:
    def __init__(self, gain: float = 1.0) -> None:
        self.gain = gain

    def required_preprocessors(self) -> list[str]:
        return ["tabular_zscore"]

    def required_input_fields(self) -> set[str]:
        return {"spo2", "rr"}

    def train_step(self, batch: Batch, context: RunContext) -> dict[str, float]:
        del context
        return {"loss": max(0.0, 1.0 - (len(batch.items) * 0.1 * self.gain))}

    def predict(self, batch: Batch, context: RunContext) -> list[Prediction]:
        del context
        out: list[Prediction] = []
        for item in batch.items:
            score = min(1.0, max(0.0, self.gain * 0.5))
            out.append(
                Prediction(
                    sample_id=item.id,
                    outputs={"label": 1 if score >= 0.5 else 0, "score": score},
                    confidence=score,
                )
            )
        return out
