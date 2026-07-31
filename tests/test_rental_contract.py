from __future__ import annotations

import unittest

import numpy as np

from src.rental_contract import monthly_rental_exclusion_reason


class RentalContractTests(unittest.TestCase):
    def test_rejects_declared_seasonal_listing(self) -> None:
        self.assertEqual(
            monthly_rental_exclusion_reason(
                {"titulo": "Apartamento para temporada e diaria"}
            ),
            "aluguel_temporada_ou_diaria",
        )

    def test_rejects_low_price_without_confirmed_periodicity(self) -> None:
        self.assertEqual(
            monthly_rental_exclusion_reason(
                {
                    "titulo": "Apartamento para alugar em Praia do Morro",
                    "valor_aluguel": 700,
                }
            ),
            "preco_baixo_sem_periodicidade_mensal_confirmada",
        )

    def test_preserves_low_price_explicitly_monthly(self) -> None:
        self.assertIsNone(
            monthly_rental_exclusion_reason(
                {
                    "titulo": "Casa para alugar por R$ 733 / mes",
                    "valor_aluguel": 733,
                }
            )
        )

    def test_preserves_low_price_with_annual_contract(self) -> None:
        self.assertIsNone(
            monthly_rental_exclusion_reason(
                {
                    "titulo": "Apartamento para locacao anual",
                    "valor_aluguel": 800,
                }
            )
        )

    def test_does_not_trust_aggregator_price_suffix_as_monthly_evidence(self) -> None:
        self.assertEqual(
            monthly_rental_exclusion_reason(
                {
                    "titulo": "Casa Praia do Morro perfeita para 20 pessoas",
                    "preco_texto": "R$ 350/mes",
                    "valor_aluguel": 350,
                }
            ),
            "preco_baixo_sem_periodicidade_mensal_confirmada",
        )

    def test_uses_price_alias_after_missing_primary_value(self) -> None:
        self.assertEqual(
            monthly_rental_exclusion_reason(
                {
                    "titulo": "Apartamento para alugar em Guarapari",
                    "valor_aluguel": np.nan,
                    "valor": 500,
                }
            ),
            "preco_baixo_sem_periodicidade_mensal_confirmada",
        )

    def test_rejects_wanted_listing(self) -> None:
        self.assertEqual(
            monthly_rental_exclusion_reason(
                {
                    "titulo": "Procuro apartamento para alugar em Vitoria",
                    "valor_aluguel": 2500,
                }
            ),
            "anuncio_de_procura_por_imovel",
        )


if __name__ == "__main__":
    unittest.main()
