#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tiresias.constants import (
    AREA_COLUMNS,
    BATHROOM_COLUMNS,
    CITY_COLUMNS,
    CONDO_COLUMNS,
    INFERENCE_ID_COLUMN,
    INFERENCE_INPUT_COLUMNS,
    IPTU_COLUMNS,
    LISTING_METADATA_FEATURES,
    NEIGHBORHOOD_COLUMNS,
    PARKING_COLUMNS,
    ROOM_COLUMNS,
    TYPE_COLUMNS,
)
from src.tiresias.features import (
    extract_neighborhood_from_listing,
    first_valid_numeric,
    first_valid_text,
    parse_number,
    title_series,
)
from src.tiresias.constants import SUPPORTED_CITIES
from src.property_metadata import (
    UNKNOWN_CATEGORY,
    canonical_property_type,
    normalize_category,
)
from src.rental_contract import monthly_rental_exclusion_reason


DEFAULT_OUTPUT = Path("entrada.csv")


def first_existing_column(raw: pd.DataFrame, names: list[str]) -> str | None:
    """Find a source column ignoring case, accents and surrounding spaces."""
    normalized = {
        normalize_category(column): column
        for column in raw.columns
    }
    for name in names:
        column = normalized.get(normalize_category(name))
        if column is not None:
            return column
    return None


def text_from_source(raw: pd.DataFrame, names: list[str]) -> pd.Series:
    column = first_existing_column(raw, names)
    if column is None:
        return pd.Series(pd.NA, index=raw.index, dtype="object")
    return raw[column].astype("string").str.strip()


def number_from_text(text: pd.Series, patterns: list[str]) -> pd.Series:
    """Extract the first advertised numeric attribute from listing text."""
    extracted = pd.Series(pd.NA, index=text.index, dtype="string")
    for pattern in patterns:
        extracted = extracted.fillna(text.str.extract(pattern, flags=re.IGNORECASE)[0])
    return extracted.map(parse_number).astype("float64")


def annual_iptu_from_text(text: pd.Series) -> pd.Series:
    """Convert an advertised IPTU installment (for example, ``R$ 62,66 (6x)``)
    to its full annual value.
    """
    matches = text.str.extract(
        r"iptu\s*r?\$?\s*(?P<value>[\d.,]+)(?:\s*\(\s*(?P<installments>\d+)\s*x\s*\))?",
        flags=re.IGNORECASE,
    )
    value = matches["value"].map(parse_number).astype("float64")
    installments = pd.to_numeric(matches["installments"], errors="coerce").fillna(1)
    return value * installments


def canonicalize_public_listing_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Expose common public-spreadsheet headers under the pipeline aliases."""
    source = raw.copy()
    aliases = {
        "id_publico": ["id", "Id", "codigo", "código"],
        "tipo": ["tipo", "imovel", "imóvel"],
        "cidade": ["cidade", "local", "localizacao", "localização"],
        "descricao": ["descricao", "descrição", "description"],
        "titulo": ["titulo", "título", "imovel", "imóvel"],
    }
    for target, names in aliases.items():
        if target not in source:
            source[target] = text_from_source(source, names)
    return source


def text_numeric_fallbacks(source: pd.DataFrame) -> dict[str, pd.Series]:
    description = source["descricao"].fillna("").astype("string")
    return {
        "area_util": number_from_text(description, [
            r"(?:area(?:\s+aproximada|\s+util)?\s*)?(\d+(?:[.,]\d+)?)\s*m(?:²|2)\b",
            r"metragem\s*(\d+(?:[.,]\d+)?)",
        ]),
        "quartos": number_from_text(description, [r"\b(\d+)\s*quartos?\b"]),
        "banheiros": number_from_text(description, [r"\b(\d+)\s*\+?\s*banheiros?\b", r"\b(\d+)\s*banhos?\b"]),
        "vagas": number_from_text(description, [r"\b(\d+)\s*vagas?\b"]),
        "condominio": number_from_text(description, [r"condom[ií]nio\s*r?\$?\s*([\d.,]+)"]),
        "iptu": annual_iptu_from_text(description),
    }


def neighborhoods_from_reference(
    source: pd.DataFrame,
    cities: pd.Series,
    reference_path: Path | None,
) -> pd.Series:
    """Match known local neighborhoods in listing text as a conservative fallback."""
    result = pd.Series(pd.NA, index=source.index, dtype="object")
    if reference_path is None or not reference_path.exists():
        return result
    reference = pd.read_csv(reference_path, usecols=["cidade", "bairro"])
    text = (source["titulo"].fillna("") + " " + source["descricao"].fillna("")).map(normalize_category)
    for city in cities.dropna().unique():
        known = reference.loc[
            reference["cidade"].map(normalize_category).eq(city), "bairro"
        ].map(normalize_category).dropna().unique()
        city_mask = cities.eq(city)
        for neighborhood in sorted(known, key=len, reverse=True):
            match = city_mask & text.str.contains(
                rf"(?<!\w){re.escape(neighborhood)}(?!\w)", regex=True, na=False
            )
            result.loc[match & result.isna()] = neighborhood
    return result


def neighborhoods_from_location_text(source: pd.DataFrame, cities: pd.Series) -> pd.Series:
    """Prefer a neighborhood explicitly placed beside the city in the ad text."""
    result = pd.Series(pd.NA, index=source.index, dtype="object")
    descriptions = source["descricao"].fillna("").map(normalize_category)
    for index, (description, city) in enumerate(zip(descriptions, cities)):
        if not description or not city:
            continue
        city_pattern = re.escape(city)
        patterns = [
            rf"(?:rua|avenida|av\.?|rodovia|estrada)[^,]{{0,100}},\s*(?P<bairro>[^,|–-]{{2,50}}?)\s*[–-]\s*{city_pattern}\b",
            rf"\bem\s+(?P<bairro>[^,|–-]{{2,50}}?),\s*{city_pattern}\b",
            rf"\b(?:no|na|bairro)\s+(?P<bairro>[a-z ]{{2,40}}?)\s+de\s+{city_pattern}\b",
            rf"\b(?P<bairro>[^,|–-]{{2,50}}?)\s*[–-]\s*{city_pattern}\s*(?:/\s*es)?\b",
        ]
        for pattern in patterns:
            match = re.search(pattern, description)
            if not match:
                continue
            neighborhood = normalize_category(match.group("bairro"))
            if neighborhood and neighborhood != city and len(neighborhood) < 40:
                result.iloc[index] = neighborhood
                break
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Converte um CSV canônico ou uma planilha pública para o formato "
            "esperado por inferencia.py."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="CSV de origem.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--id-column",
        help=(
            "Coluna da origem a preservar como id. Sem esta opcao, ids "
            "sequenciais e unicos serao gerados."
        ),
    )
    parser.add_argument("--id-prefix", default="imovel")
    parser.add_argument(
        "--sample-size",
        type=int,
        help="Seleciona uma amostra aleatoria reproduzivel apos preparar a entrada.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--keep-invalid",
        action="store_true",
        help=(
            "Preserva linhas sem area/tipo/localizacao valida apenas para "
            "auditoria; por padrao elas sao descartadas."
        ),
    )
    parser.add_argument(
        "--include-listing-metadata",
        action="store_true",
        help=(
            "Acrescenta suites e indicadores derivados de titulo, descricao e "
            "amenidades quando esses campos existirem na origem."
        ),
    )
    parser.add_argument(
        "--neighborhood-reference",
        type=Path,
        help="CSV público opcional com as colunas cidade e bairro.",
    )
    return parser.parse_args()


def inference_ids(
    raw: pd.DataFrame,
    id_column: str | None,
    prefix: str,
) -> pd.Series:
    if id_column is None:
        width = max(4, len(str(len(raw))))
        return pd.Series(
            [f"{prefix}_{index:0{width}d}" for index in range(1, len(raw) + 1)],
            index=raw.index,
            dtype="string",
        )

    if id_column not in raw.columns:
        raise ValueError(f"Coluna de id nao encontrada: {id_column}")

    identifiers = raw[id_column].astype("string").str.strip()
    invalid = identifiers.isna() | identifiers.eq("") | identifiers.duplicated(keep=False)
    if invalid.any():
        raise ValueError(
            f"A coluna {id_column} possui {int(invalid.sum())} ids vazios ou repetidos."
        )
    return identifiers


def prepare_inference_input(
    raw: pd.DataFrame,
    id_column: str | None = None,
    id_prefix: str = "imovel",
    include_listing_metadata: bool = False,
    neighborhood_reference: Path | None = None,
) -> pd.DataFrame:
    source = canonicalize_public_listing_columns(raw)
    titles = title_series(source)
    data = pd.DataFrame(index=raw.index)

    structured_type = first_valid_text(source, TYPE_COLUMNS).map(canonical_property_type)
    data["tipo"] = structured_type.fillna(titles.map(canonical_property_type))
    data["cidade"] = first_valid_text(source, CITY_COLUMNS).map(normalize_category)
    data["bairro"] = first_valid_text(source, NEIGHBORHOOD_COLUMNS).map(normalize_category)

    neighborhood_fallback = pd.Series(
        [
            extract_neighborhood_from_listing(title, city)
            for title, city in zip(titles, data["cidade"])
        ],
        index=raw.index,
        dtype="object",
    )
    data["bairro"] = data["bairro"].fillna(neighborhood_fallback)

    numeric_columns = {
        "area_util": AREA_COLUMNS,
        "quartos": ROOM_COLUMNS,
        "banheiros": BATHROOM_COLUMNS,
        "vagas": PARKING_COLUMNS,
        "condominio": CONDO_COLUMNS,
        "iptu": IPTU_COLUMNS,
    }
    fallbacks = text_numeric_fallbacks(source)
    for target, aliases in numeric_columns.items():
        data[target] = first_valid_numeric(source, aliases).fillna(fallbacks[target])

    data["bairro"] = data["bairro"].fillna(
        neighborhoods_from_location_text(source, data["cidade"])
    ).fillna(
        neighborhoods_from_reference(source, data["cidade"], neighborhood_reference)
    )

    if data.isna().all(axis=1).any():
        invalid_rows = data.index[data.isna().all(axis=1)].tolist()
        preview = ", ".join(str(index + 2) for index in invalid_rows[:10])
        raise ValueError(
            "Ha linhas sem nenhum atributo utilizavel para inferencia. "
            f"Linhas do CSV: {preview}"
        )

    for column in ["tipo", "cidade", "bairro"]:
        data[column] = data[column].map(normalize_category).fillna(UNKNOWN_CATEGORY)

    data.insert(0, INFERENCE_ID_COLUMN, inference_ids(raw, id_column, id_prefix))
    output_columns = list(INFERENCE_INPUT_COLUMNS)
    if include_listing_metadata:
        from src.property_metadata import extract_listing_metadata

        metadata = extract_listing_metadata(source)
        for column in LISTING_METADATA_FEATURES:
            data[column] = metadata[column]
        output_columns.extend(LISTING_METADATA_FEATURES)
    return data[output_columns]


def valid_model_input_mask(data: pd.DataFrame) -> pd.Series:
    area = pd.to_numeric(data["area_util"], errors="coerce")
    valid = area.notna() & area.gt(0)
    for column in ("tipo", "cidade", "bairro"):
        values = data[column].map(normalize_category)
        valid &= values.notna() & values.ne(UNKNOWN_CATEGORY)
        if column == "cidade":
            valid &= values.isin(SUPPORTED_CITIES)
    return valid


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"Arquivo de entrada nao encontrado: {args.input}")

    try:
        raw = pd.read_csv(args.input, low_memory=False)
        prepared = prepare_inference_input(
            raw,
            id_column=args.id_column,
            id_prefix=args.id_prefix,
            include_listing_metadata=args.include_listing_metadata,
            neighborhood_reference=args.neighborhood_reference,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

    discarded = 0
    if not args.keep_invalid:
        monthly_contract = raw.apply(monthly_rental_exclusion_reason, axis=1).isna()
        valid = valid_model_input_mask(prepared) & monthly_contract
        discarded = int((~valid).sum())
        prepared = prepared.loc[valid].reset_index(drop=True)
        if prepared.empty:
            raise SystemExit("Nenhuma linha valida restou para inferencia.")

    if args.sample_size is not None:
        if args.sample_size <= 0:
            raise SystemExit("--sample-size deve ser positivo.")
        if args.sample_size > len(prepared):
            raise SystemExit(
                f"A amostra solicitada ({args.sample_size}) excede as "
                f"{len(prepared)} linhas disponiveis."
            )
        prepared = prepared.sample(
            n=args.sample_size,
            random_state=args.random_state,
        ).reset_index(drop=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(args.output, index=False)
    print(f"Linhas preparadas: {len(prepared)}")
    if discarded:
        print(f"Linhas descartadas pelo contrato do modelo: {discarded}")
    print(f"Arquivo gerado: {args.output}")


if __name__ == "__main__":
    main()
