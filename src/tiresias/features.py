"""Deterministic transformations shared by CSV preparation and prediction."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.property_metadata import (
    UNKNOWN_CATEGORY,
    canonical_property_type,
    normalize_category,
    normalize_text,
)


MISSING_STRINGS = {"", "nan", "none", "null", UNKNOWN_CATEGORY, "nao informado"}


def parse_number(value: object) -> float:
    """Parse Brazilian or plain numeric text without guessing missing values."""
    try:
        if bool(pd.isna(value)):
            return np.nan
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float, np.number)):
        return float(value)

    text = str(value).strip()
    if normalize_text(text) in MISSING_STRINGS:
        return np.nan
    text = text.replace("R$", "").replace("m²", "").replace("m2", "")
    text = re.sub(r"[^\d,.\-]", "", text)
    if not text or text in {"-", ".", ","}:
        return np.nan
    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return np.nan


def numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return frame[column].map(parse_number).astype("float64")


def text_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(pd.NA, index=frame.index, dtype="object")
    values = frame[column].astype("string").str.strip()
    missing = values.fillna("").map(lambda value: normalize_text(value) in MISSING_STRINGS)
    return values.mask(missing, pd.NA)


def first_valid_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    result = pd.Series(np.nan, index=frame.index, dtype="float64")
    for column in columns:
        result = result.fillna(numeric_series(frame, column))
    return result


def first_valid_text(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    result = pd.Series(pd.NA, index=frame.index, dtype="object")
    for column in columns:
        result = result.fillna(text_series(frame, column))
    return result


def title_series(frame: pd.DataFrame) -> pd.Series:
    return text_series(frame, "titulo")


def extract_neighborhood_from_listing(title: object, city: object) -> str | None:
    """Extract a neighborhood only when it is explicitly adjacent to the city."""
    normalized_title = normalize_category(title)
    normalized_city = normalize_category(city)
    if not normalized_title or not normalized_city:
        return None

    escaped_city = re.escape(normalized_city)
    patterns = [
        rf"\bem\s+(?P<neighborhood>.+?),\s*{escaped_city}\b",
        rf"\bem\s+(?P<neighborhood>.+?)\s+-\s+{escaped_city}\b",
        rf"\bem\s+(?P<neighborhood>.+?)\s*\({escaped_city}\)",
    ]
    for pattern in patterns:
        match = re.search(pattern, normalized_title)
        if not match:
            continue
        neighborhood = normalize_category(match.group("neighborhood"))
        if neighborhood and neighborhood != normalized_city and len(neighborhood) < 40:
            return neighborhood
    return None


def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
    """Derive all model fields from the documented public inputs."""
    result = data.copy()
    for column in ["area_util", "quartos", "banheiros", "vagas", "condominio", "iptu"]:
        if column not in result:
            result[column] = np.nan
        result[column] = result[column].map(parse_number).astype("float64")

    for column in ["tipo", "cidade", "bairro"]:
        if column not in result:
            result[column] = UNKNOWN_CATEGORY
        result[column] = result[column].map(normalize_category).fillna(UNKNOWN_CATEGORY)
    result["tipo"] = result["tipo"].map(canonical_property_type).fillna(UNKNOWN_CATEGORY)

    area = result["area_util"]
    rooms = result["quartos"]
    bathrooms = result["banheiros"]
    parking = result["vagas"]
    condo = result["condominio"]

    result["cidade_bairro"] = result["cidade"] + "__" + result["bairro"]
    result["cidade_tipo"] = result["cidade"] + "__" + result["tipo"]
    result["bairro_tipo"] = result["bairro"] + "__" + result["tipo"]
    result["area_faixa"] = pd.cut(
        area,
        bins=[-np.inf, 40, 70, 110, 180, np.inf],
        labels=["ate_40", "41_70", "71_110", "111_180", "mais_180"],
    ).astype("string").fillna(UNKNOWN_CATEGORY)

    result["tem_condominio"] = (condo.fillna(0) > 0).astype("int8")
    result["quartos_missing"] = rooms.isna().astype("int8")
    result["banheiros_missing"] = bathrooms.isna().astype("int8")
    result["vagas_missing"] = parking.isna().astype("int8")
    result["area_m2_missing"] = area.isna().astype("int8")
    result["condominio_missing"] = condo.isna().astype("int8")
    result["is_apartamento"] = result["tipo"].eq("apartamento").astype("int8")
    result["is_casa"] = result["tipo"].eq("casa").astype("int8")

    valid_rooms = rooms.where(rooms > 0)
    valid_area = area.where(area > 0)
    result["banheiros_por_quarto"] = bathrooms / valid_rooms
    result["vagas_por_quarto"] = parking / valid_rooms
    result["area_por_quarto"] = area / valid_rooms
    result["condominio_por_m2"] = condo / valid_area
    result["log_area_m2"] = np.log1p(area.clip(lower=0))
    result["log_condominio"] = np.log1p(condo.clip(lower=0))
    return result
