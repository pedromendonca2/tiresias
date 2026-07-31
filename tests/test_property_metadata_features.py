from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.property_metadata import (
    extract_listing_metadata,
    extract_suite_count,
    listing_characteristic_state,
)


class PropertyMetadataFeatureTests(unittest.TestCase):
    def test_extracts_explicit_characteristics_without_assuming_absence(self) -> None:
        self.assertEqual(listing_characteristic_state("Possui piscina", "piscina"), "sim")
        self.assertEqual(listing_characteristic_state("Imovel sem piscina", "piscina"), "nao")
        self.assertEqual(
            listing_characteristic_state("Apartamento reformado", "piscina"),
            "desconhecido",
        )

    def test_structured_suite_count_has_priority(self) -> None:
        self.assertEqual(extract_suite_count("Apartamento com 3 suites", 2), 2.0)
        self.assertTrue(np.isnan(extract_suite_count("Apartamento amplo")))

    def test_builds_features_from_title_description_and_amenities(self) -> None:
        raw = pd.DataFrame(
            {
                "titulo": ["Apartamento com 2 suites"],
                "descricao": ["Totalmente mobiliado, sem piscina"],
                "amenidades": ["Varanda; Elevador"],
            }
        )
        metadata = extract_listing_metadata(raw)
        self.assertEqual(metadata.loc[0, "suites"], 2.0)
        self.assertEqual(metadata.loc[0, "mobiliado"], "sim")
        self.assertEqual(metadata.loc[0, "piscina"], "nao")
        self.assertEqual(metadata.loc[0, "varanda"], "sim")
        self.assertEqual(metadata.loc[0, "elevador"], "sim")


if __name__ == "__main__":
    unittest.main()
