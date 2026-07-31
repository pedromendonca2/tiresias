"""Small, user-facing prediction API."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.property_metadata import extract_listing_metadata, normalize_category
from src.tiresias.constants import (
    INFERENCE_ID_COLUMN,
    LISTING_METADATA_CATEGORICAL_FEATURES,
    LISTING_METADATA_FEATURES,
    LISTING_METADATA_NUMERIC_FEATURES,
    SUPPORTED_CITIES,
)
from src.tiresias.features import add_engineered_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"


class InvalidInputError(ValueError):
    """Raised when a row is outside the public prediction contract."""


def prepare_model_input(input_data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    source = input_data.copy()
    extracted = extract_listing_metadata(source)
    for column in LISTING_METADATA_FEATURES:
        if column not in source:
            source[column] = extracted[column]
            continue
        if column in LISTING_METADATA_CATEGORICAL_FEATURES:
            missing = source[column].map(normalize_category).isna()
        elif column in LISTING_METADATA_NUMERIC_FEATURES:
            missing = pd.to_numeric(source[column], errors="coerce").isna()
        else:  # pragma: no cover - protects future metadata extensions
            missing = source[column].isna()
        source.loc[missing, column] = extracted.loc[missing, column]

    prepared = add_engineered_features(source)
    for column in features:
        if column not in prepared:
            if column in LISTING_METADATA_CATEGORICAL_FEATURES:
                prepared[column] = "desconhecido"
            else:
                prepared[column] = np.nan
    return prepared[features]


def _invalid_row_mask(input_data: pd.DataFrame) -> pd.Series:
    invalid = pd.Series(False, index=input_data.index)
    area = pd.to_numeric(
        input_data.get("area_util", pd.Series(np.nan, index=input_data.index)),
        errors="coerce",
    )
    invalid |= area.isna() | area.le(0)

    for column in ("tipo", "cidade", "bairro"):
        if column not in input_data:
            invalid |= True
            continue
        normalized = input_data[column].map(normalize_category)
        invalid |= normalized.isna() | normalized.eq("desconhecido")
        if column == "cidade":
            invalid |= ~normalized.isin(SUPPORTED_CITIES)
    return invalid


def validate_input(input_data: pd.DataFrame) -> None:
    if INFERENCE_ID_COLUMN not in input_data:
        raise InvalidInputError("O CSV deve conter a coluna 'id'.")

    identifiers = input_data[INFERENCE_ID_COLUMN].astype("string").str.strip()
    bad_ids = identifiers.isna() | identifiers.eq("") | identifiers.duplicated(keep=False)
    if bad_ids.any():
        raise InvalidInputError("A coluna 'id' não pode ter valores vazios ou repetidos.")

    invalid = _invalid_row_mask(input_data)
    if invalid.any():
        ids = identifiers.loc[invalid].tolist()
        preview = ", ".join(ids[:10])
        suffix = "…" if len(ids) > 10 else ""
        raise InvalidInputError(
            "Cada imóvel precisa de área positiva, tipo, bairro e uma cidade atendida. "
            f"IDs inválidos: {preview}{suffix}"
        )


@lru_cache(maxsize=4)
def load_model_package(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    path = Path(model_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Artefato de previsão não encontrado: {path}")
    package = joblib.load(path)
    if not isinstance(package, dict) or not {"model", "features"}.issubset(package):
        raise RuntimeError("Artefato de previsão inválido.")
    return package


def predict(
    input_data: pd.DataFrame,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Return one rounded monthly-rent estimate for each input ID."""
    validate_input(input_data)
    package = load_model_package(model_path)
    features = list(package["features"])
    prepared = prepare_model_input(input_data, features)
    values = np.rint(package["model"].predict(prepared)).astype("int64")
    return pd.DataFrame(
        {
            INFERENCE_ID_COLUMN: input_data[INFERENCE_ID_COLUMN].to_numpy(),
            "valor_previsto": values,
        }
    )
