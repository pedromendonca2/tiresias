from __future__ import annotations

import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.tiresias.predictor import InvalidInputError, predict


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PredictorTests(unittest.TestCase):
    def test_published_example_is_reproducible(self) -> None:
        input_data = pd.read_csv(PROJECT_ROOT / "examples" / "entrada.csv")
        expected = pd.read_csv(PROJECT_ROOT / "examples" / "resultado_esperado.csv")
        pd.testing.assert_frame_equal(predict(input_data), expected)

    def test_artifact_exposes_only_runtime_metadata(self) -> None:
        package = joblib.load(PROJECT_ROOT / "models" / "model.joblib")
        self.assertEqual(
            set(package),
            {"artifact_version", "features", "model", "performance", "supported_cities"},
        )

    def test_invalid_rows_are_reported_by_id(self) -> None:
        invalid = pd.DataFrame(
            [
                {
                    "id": "fora-do-escopo",
                    "tipo": "apartamento",
                    "cidade": "sao paulo",
                    "bairro": "centro",
                    "area_util": 60,
                }
            ]
        )
        with self.assertRaisesRegex(InvalidInputError, "fora-do-escopo"):
            predict(invalid)


if __name__ == "__main__":
    unittest.main()
