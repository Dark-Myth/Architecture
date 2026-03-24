from __future__ import annotations

import unittest

from respml.core.contracts import RunContext, Sample
from respml.core.interfaces import FeaturePreprocessor
from respml.core.registry import preprocessor_registry
from respml.preprocessing.builtins import TabularZScorePreprocessor
from respml.preprocessing.pipeline import PreprocessingPipeline
from respml.runtime.defaults import register_default_components


class FitCounterPreprocessor(FeaturePreprocessor):
    def __init__(self, params: dict | None = None) -> None:
        del params
        self.fit_count = 0
        self.fit_seen_ids: list[str] = []

    @property
    def name(self) -> str:
        return "fit_counter"

    @property
    def requires_fit(self) -> bool:
        return True

    def fit(self, samples: list[Sample], context: RunContext) -> None:
        del context
        self.fit_count += 1
        self.fit_seen_ids = [s.id for s in samples]

    def transform(self, samples: list[Sample], context: RunContext) -> list[Sample]:
        del context
        transformed: list[Sample] = []
        for sample in samples:
            metadata = dict(sample.metadata)
            metadata["fit_counter_seen"] = self.fit_count
            transformed.append(
                Sample(
                    id=sample.id,
                    features=sample.features,
                    label=sample.label,
                    metadata=metadata,
                )
            )
        return transformed


class MarkingPreprocessor(FeaturePreprocessor):
    def __init__(self, params: dict | None = None) -> None:
        self.label = str((params or {}).get("label", "mark"))

    @property
    def name(self) -> str:
        return "marker"

    def transform(self, samples: list[Sample], context: RunContext) -> list[Sample]:
        del context
        transformed: list[Sample] = []
        for sample in samples:
            metadata = dict(sample.metadata)
            history = list(metadata.get("history", []))
            history.append(self.label)
            metadata["history"] = history
            transformed.append(
                Sample(
                    id=sample.id,
                    features=sample.features,
                    label=sample.label,
                    metadata=metadata,
                )
            )
        return transformed


class PreprocessingPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_default_components()
        preprocessor_registry.register("fit_counter", FitCounterPreprocessor, overwrite=True)
        preprocessor_registry.register("marker", MarkingPreprocessor, overwrite=True)

    def _context(self) -> RunContext:
        return RunContext(
            run_id="test-run",
            seed=7,
            task_type="respiratory_classification",
            modality="tabular",
            extras={},
        )

    def _splits(self) -> dict[str, list[Sample]]:
        return {
            "train": [
                Sample(id="tr1", features={"x": 1.0}),
                Sample(id="tr2", features={"x": 2.0}),
            ],
            "val": [Sample(id="v1", features={"x": 3.0})],
            "test": [Sample(id="te1", features={"x": 4.0})],
        }

    def test_pipeline_order_mandatory_then_optional(self) -> None:
        pipeline = PreprocessingPipeline.build(
            mandatory=["marker"],
            optional=["marker", "fit_counter"],
            preprocessor_params={"marker": {"label": "first"}},
        )
        self.assertEqual(pipeline.describe(), ["marker", "fit_counter"])

    def test_fit_runs_once_on_train_split(self) -> None:
        pipeline = PreprocessingPipeline.build(
            mandatory=["fit_counter"],
            optional=[],
            preprocessor_params={},
        )
        output = pipeline.apply_to_splits(self._splits(), self._context())

        fit_counter = pipeline.preprocessors[0]
        self.assertIsInstance(fit_counter, FitCounterPreprocessor)
        self.assertEqual(fit_counter.fit_count, 1)
        self.assertEqual(fit_counter.fit_seen_ids, ["tr1", "tr2"])

        self.assertEqual(output["val"][0].metadata.get("fit_counter_seen"), 1)
        self.assertEqual(output["test"][0].metadata.get("fit_counter_seen"), 1)

    def test_state_snapshot_and_restore(self) -> None:
        train = [Sample(id="t1", features={"x": 1.0}), Sample(id="t2", features={"x": 3.0})]
        val = [Sample(id="v1", features={"x": 2.0})]

        pipeline_a = PreprocessingPipeline.build(
            mandatory=["tabular_zscore"],
            optional=[],
            preprocessor_params={},
        )
        pipeline_a.apply_to_splits({"train": train, "val": val}, self._context())
        state = pipeline_a.snapshot_state()

        pipeline_b = PreprocessingPipeline.build(
            mandatory=["tabular_zscore"],
            optional=[],
            preprocessor_params={},
        )
        pipeline_b.restore_state(state)

        transformed_a = pipeline_a.preprocessors[0].transform(val, self._context())
        transformed_b = pipeline_b.preprocessors[0].transform(val, self._context())

        self.assertAlmostEqual(
            transformed_a[0].features["x"],
            transformed_b[0].features["x"],
            places=7,
        )


if __name__ == "__main__":
    unittest.main()
