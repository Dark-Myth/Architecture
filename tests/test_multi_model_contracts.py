from __future__ import annotations

import unittest

from respml.config.loader import load_experiment_config
from respml.core.errors import ContractMismatchError
from respml.runtime.defaults import register_default_components
from respml.workflow.graph import validate_component_compatibility


class MultiModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_default_components()

    def test_missing_fields_fail_validation(self) -> None:
        config = load_experiment_config("configs/multi_model_example.yaml")
        config.data.available_fields = ["signal", "amplitude"]
        for node in config.workflow.nodes:
            if node.node_type in {"multi_model_train", "multi_model_evaluate"}:
                node.params["continue_on_error"] = False

        with self.assertRaises(ContractMismatchError):
            validate_component_compatibility(config)


if __name__ == "__main__":
    unittest.main()
