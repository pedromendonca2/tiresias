from __future__ import annotations

import unittest

import pandas as pd

from inferencia import prepare_model_input
from scripts.gerar_entrada_inferencia import (
    prepare_inference_input,
    valid_model_input_mask,
)
from src.tiresias.constants import MODEL_FEATURES


class InferencePreparationTests(unittest.TestCase):
    def test_compact_input_receives_unknown_optional_features(self) -> None:
        compact = pd.DataFrame(
            [
                {
                    "tipo": "Apartamento",
                    "cidade": "Vitoria",
                    "bairro": "Centro",
                    "area_util": 60,
                    "quartos": 2,
                    "banheiros": 1,
                    "vagas": 1,
                    "condominio": 400,
                    "iptu": 100,
                }
            ]
        )
        prepared = prepare_model_input(compact, MODEL_FEATURES)
        self.assertEqual(prepared.loc[0, "mobiliado"], "desconhecido")
        self.assertTrue(pd.isna(prepared.loc[0, "suites"]))

    def test_optional_text_is_converted_to_model_features(self) -> None:
        enriched = pd.DataFrame(
            [
                {
                    "tipo": "casa",
                    "cidade": "serra",
                    "bairro": "centro",
                    "area_util": 100,
                    "quartos": 3,
                    "banheiros": 2,
                    "vagas": 2,
                    "condominio": 0,
                    "iptu": 100,
                    "descricao": "Casa mobiliada com 2 suites e piscina",
                }
            ]
        )
        prepared = prepare_model_input(enriched, MODEL_FEATURES)
        self.assertEqual(prepared.loc[0, "mobiliado"], "sim")
        self.assertEqual(prepared.loc[0, "piscina"], "sim")
        self.assertEqual(prepared.loc[0, "suites"], 2.0)

    def test_generator_contract_rejects_incomplete_or_unsupported_rows(self) -> None:
        data = pd.DataFrame(
            [
                {
                    "tipo": "apartamento",
                    "cidade": "vitoria",
                    "bairro": "centro",
                    "area_util": 60,
                },
                {
                    "tipo": "apartamento",
                    "cidade": "sao paulo",
                    "bairro": "centro",
                    "area_util": 60,
                },
                {
                    "tipo": "casa",
                    "cidade": "serra",
                    "bairro": "desconhecido",
                    "area_util": None,
                },
            ]
        )
        self.assertEqual(valid_model_input_mask(data).tolist(), [True, False, False])

    def test_public_spreadsheet_text_is_converted_without_private_data(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "Id": "anuncio-1",
                    "Imovel": "Casa",
                    "Local": "Vitória",
                    "Descrição": (
                        "Casa em Mata da Praia, Vitória com área aproximada "
                        "120 m², 3 quartos, 2 banheiros e 1 vaga"
                    ),
                }
            ]
        )
        prepared = prepare_inference_input(raw, id_column="Id")
        self.assertEqual(prepared.loc[0, "id"], "anuncio-1")
        self.assertEqual(prepared.loc[0, "cidade"], "vitoria")
        self.assertEqual(prepared.loc[0, "bairro"], "mata da praia")
        self.assertEqual(prepared.loc[0, "area_util"], 120)


if __name__ == "__main__":
    unittest.main()
