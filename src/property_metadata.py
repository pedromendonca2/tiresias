from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd


UNKNOWN_CATEGORY = "desconhecido"
MISSING_TEXTS = {"", "nan", "none", "null", UNKNOWN_CATEGORY, "nao informado"}

LISTING_CHARACTERISTIC_PATTERNS = {
    "mobiliado": r"(?:semi\s*)?mobiliad[oa]|mobilia completa",
    "piscina": r"piscinas?",
    "varanda": r"varandas?|sacadas?",
    "churrasqueira": r"churrasqueiras?",
    "elevador": r"elevador(?:es)?",
    "portaria": r"portaria|porteir[oa]",
}

NON_RESIDENTIAL_RE = re.compile(
    r"\b(?:comercial|loja|galpao|terreno|lote|armazem|deposito|ponto comercial|"
    r"predio|edificio|andar|laje|corporativa|escritorio)\b"
)


def normalize_text(value: object) -> str:
    """Return a lowercase, accent-free representation suitable for matching."""
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass

    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(character for character in text if not unicodedata.combining(character))
    return re.sub(r"\s+", " ", text).strip().casefold()


def normalize_category(value: object) -> str | None:
    text = normalize_text(value)
    return None if text in MISSING_TEXTS else text


def normalize_categorical_values(values: object) -> np.ndarray:
    """Normalize categorical values consumed by the published artifact."""
    data = np.asarray(values, dtype=object)
    normalized = np.empty(data.shape, dtype=object)

    for index, value in np.ndenumerate(data):
        normalized[index] = normalize_category(value) or UNKNOWN_CATEGORY

    return normalized


def normalize_model_categorical_values(values: object) -> np.ndarray:
    """Normalize ``tipo``, ``cidade`` and ``bairro`` in model column order."""
    data = np.asarray(values, dtype=object)
    normalized = normalize_categorical_values(data)
    if data.ndim != 2 or data.shape[1] == 0:
        return normalized

    for row_index in range(data.shape[0]):
        normalized_type = canonical_property_type(data[row_index, 0])
        normalized[row_index, 0] = normalized_type or UNKNOWN_CATEGORY

    return normalized


def canonical_property_type(value: object) -> str | None:
    """Map a structured type or title fragment to the supported residential types."""
    text = normalize_category(value)
    if not text or NON_RESIDENTIAL_RE.search(text):
        return None

    if re.search(r"\bcoberturas?\b", text):
        return "cobertura"
    if re.search(r"\b(?:kitnets?|quitinetes?)\b", text):
        return "kitnet"
    if re.search(r"\b(?:studios?|estudios?)\b", text):
        return "studio"
    if re.search(r"\bflats?\b", text):
        return "flat"
    if re.search(r"\blofts?\b", text):
        return "loft"
    if re.search(r"\b(?:casas?|sobrados?)\b", text):
        return "casa"
    if re.search(r"\b(?:apartamentos?|aptos?|apart)\b", text):
        return "apartamento"
    return None


def extract_neighborhood_from_title(title: object, city: object) -> str | None:
    """Extract ``bairro`` only from the explicit ``em Bairro, Cidade`` suffix."""
    normalized_title = normalize_category(title)
    normalized_city = normalize_category(city)
    if not normalized_title or not normalized_city:
        return None

    match = re.search(
        rf"\bem\s+(?P<neighborhood>.+?),\s*{re.escape(normalized_city)}\s*$",
        normalized_title,
    )
    if not match:
        return None

    neighborhood = normalize_category(match.group("neighborhood"))
    if not neighborhood or neighborhood == normalized_city:
        return None
    return neighborhood


def listing_characteristic_state(text: object, characteristic: str) -> str:
    """Return ``sim``, ``nao`` or ``desconhecido`` from explicit text evidence."""
    try:
        pattern = LISTING_CHARACTERISTIC_PATTERNS[characteristic]
    except KeyError as error:
        raise ValueError(f"Caracteristica desconhecida: {characteristic}") from error

    normalized = normalize_text(text)
    if not normalized:
        return UNKNOWN_CATEGORY

    negative = re.search(
        rf"\b(?:sem|nao\s+(?:possui|tem|inclui))\s+(?:{pattern})\b",
        normalized,
    )
    if negative:
        return "nao"
    if re.search(rf"\b(?:{pattern})\b", normalized):
        return "sim"
    return UNKNOWN_CATEGORY


def extract_suite_count(text: object, structured_value: object = None) -> float:
    """Extract a conservative suite count, preferring a structured field."""
    try:
        numeric = float(structured_value)
    except (TypeError, ValueError):
        numeric = np.nan
    if np.isfinite(numeric) and 0 <= numeric <= 20:
        return numeric

    normalized = normalize_text(text)
    if not normalized:
        return np.nan
    if re.search(r"\bsem\s+suites?\b", normalized):
        return 0.0

    for pattern in (
        r"\b(\d{1,2})\s+suites?\b",
        r"\bsuites?\s*[:\-]?\s*(\d{1,2})\b",
    ):
        match = re.search(pattern, normalized)
        if match:
            value = float(match.group(1))
            return value if value <= 20 else np.nan
    if re.search(r"\b(?:uma suite|quarto com suite)\b", normalized):
        return 1.0
    return np.nan


def extract_listing_metadata(raw: pd.DataFrame) -> pd.DataFrame:
    """Build optional inference-reproducible fields from structured data and text."""
    text_columns = [column for column in ("titulo", "descricao", "amenidades") if column in raw]
    if text_columns:
        text = raw[text_columns].apply(
            lambda row: " ".join(
                str(value) for value in row if normalize_text(value)
            ),
            axis=1,
        )
    else:
        text = pd.Series("", index=raw.index, dtype="string")

    structured_suites = pd.Series(np.nan, index=raw.index, dtype="float64")
    for column in ("suites", "numerosuites", "numero_suites"):
        if column in raw:
            candidate = pd.to_numeric(raw[column], errors="coerce")
            structured_suites = structured_suites.fillna(candidate)

    result = pd.DataFrame(index=raw.index)
    result["suites"] = [
        extract_suite_count(row_text, structured)
        for row_text, structured in zip(text, structured_suites)
    ]
    for characteristic in LISTING_CHARACTERISTIC_PATTERNS:
        result[characteristic] = text.map(
            lambda value, name=characteristic: listing_characteristic_state(value, name)
        )
    return result
