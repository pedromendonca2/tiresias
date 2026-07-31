"""Public input contract and deterministic model features."""

from __future__ import annotations


UNKNOWN_CATEGORY = "desconhecido"
TARGET = "valor_aluguel"
INFERENCE_ID_COLUMN = "id"

SUPPORTED_CITIES = frozenset(
    {
        "cariacica",
        "fundao",
        "guarapari",
        "serra",
        "viana",
        "vila velha",
        "vitoria",
    }
)

INFERENCE_INPUT_COLUMNS = [
    INFERENCE_ID_COLUMN,
    "tipo",
    "cidade",
    "bairro",
    "area_util",
    "quartos",
    "banheiros",
    "vagas",
    "condominio",
    "iptu",
]

CATEGORICAL_FEATURES = [
    "tipo",
    "cidade",
    "bairro",
    "cidade_bairro",
    "cidade_tipo",
    "bairro_tipo",
    "area_faixa",
]
NUMERIC_FEATURES = [
    "area_util",
    "quartos",
    "banheiros",
    "vagas",
    "condominio",
    "iptu",
    "tem_condominio",
    "quartos_missing",
    "banheiros_missing",
    "vagas_missing",
    "area_m2_missing",
    "condominio_missing",
    "is_apartamento",
    "is_casa",
    "banheiros_por_quarto",
    "vagas_por_quarto",
    "area_por_quarto",
    "condominio_por_m2",
    "log_area_m2",
    "log_condominio",
]
LISTING_METADATA_CATEGORICAL_FEATURES = [
    "mobiliado",
    "piscina",
    "varanda",
    "churrasqueira",
    "elevador",
    "portaria",
]
LISTING_METADATA_NUMERIC_FEATURES = ["suites"]
LISTING_METADATA_FEATURES = [
    *LISTING_METADATA_CATEGORICAL_FEATURES,
    *LISTING_METADATA_NUMERIC_FEATURES,
]
MODEL_FEATURES = [
    *CATEGORICAL_FEATURES,
    *LISTING_METADATA_CATEGORICAL_FEATURES,
    *NUMERIC_FEATURES,
    *LISTING_METADATA_NUMERIC_FEATURES,
]

RAW_COLUMN_ALIASES = {
    "tipo": ["tipo", "tipo_anuncio", "tipo_busca"],
    "cidade": ["cidade", "cidade_busca"],
    "bairro": ["bairro"],
    "area_util": ["area_util", "areainterna", "area"],
    "quartos": ["quartos", "numeroquartos"],
    "banheiros": ["banheiros", "numerobanhos"],
    "vagas": ["vagas", "numerovagas"],
    "condominio": ["condominio"],
    "iptu": ["iptu"],
}

TYPE_COLUMNS = RAW_COLUMN_ALIASES["tipo"]
CITY_COLUMNS = RAW_COLUMN_ALIASES["cidade"]
NEIGHBORHOOD_COLUMNS = RAW_COLUMN_ALIASES["bairro"]
AREA_COLUMNS = RAW_COLUMN_ALIASES["area_util"]
ROOM_COLUMNS = RAW_COLUMN_ALIASES["quartos"]
BATHROOM_COLUMNS = RAW_COLUMN_ALIASES["banheiros"]
PARKING_COLUMNS = RAW_COLUMN_ALIASES["vagas"]
CONDO_COLUMNS = RAW_COLUMN_ALIASES["condominio"]
IPTU_COLUMNS = RAW_COLUMN_ALIASES["iptu"]

# Configuration required by the already-built prediction artifact.
COMPARABLE_CONFIGS = {
    "geometrica_area_k5": {
        "k": 5,
        "aggregation": "geometric",
        "area_beta": 0.45,
    }
}
