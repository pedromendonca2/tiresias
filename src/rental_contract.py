from __future__ import annotations

import re
import unicodedata
from math import isfinite
from collections.abc import Mapping


TEXT_FIELDS = (
    "titulo",
    "descricao",
    "tipo",
    "tipo_anuncio",
    "tipo_busca",
    "transacao",
    "periodicidade",
    "preco_texto",
    "url",
    "cidade",
    "cidade_busca",
    "bairro",
    "endereco_publico",
)

PRICE_FIELDS = ("valor_aluguel", "valor", "preco")

RENT_PATTERN = re.compile(
    r"\b(?:aluguel|alugar|aluga se|locacao|locar|mensal|por mes|ao mes|rent)\b"
)
SEASONAL_PATTERN = re.compile(
    r"\b(?:temporada\w*|diaria|por dia|fim de semana|ferias|carnaval|reveillon|"
    r"hospedagem|pousada|airbnb|short stay|day use)\b"
)
SALE_PATTERN = re.compile(
    r"\b(?:venda|vende se|vendo|comprar|financiamento|leilao)\b"
)
COMMERCIAL_PATTERN = re.compile(
    r"\b(?:sala comercial|ponto comercial|loja|galpao|deposito|armazem|"
    r"terreno|lote|predio comercial|andar comercial|laje corporativa|"
    r"escritorio|consultorio|clinica medica|fins comerciais|espaco para festa|"
    r"salao de festa)\b"
)
GARAGE_ONLY_PATTERN = re.compile(r"\b(?:somente|apenas)\s+vaga\b")
RESIDENTIAL_EVIDENCE_PATTERN = re.compile(
    r"\b(?:apartamento|apto|casa|sobrado|kitnet|quitinete|studio|flat|loft|"
    r"cobertura|quarto|dormitorio)\b"
)
ROOM_ONLY_PATTERN = re.compile(
    r"\b(?:alugo|aluguel|locacao de)?\s*quartos?\s+(?:individual|compartilhado)\b|"
    r"\bquarto\s+(?:para\s+)?(?:alugar|locacao)\b|"
    r"\baluguel compartilhado\b"
)
WANTED_LISTING_PATTERN = re.compile(
    r"\b(?:procuro|busco|preciso)\s+(?:de\s+)?(?:alugar|aluguel|locar|"
    r"apartamento|apto|casa|kitnet|quitinete|studio|imovel)\b"
)
LONG_TERM_PATTERN = re.compile(
    r"\b(?:mensal|mes|por mes|ao mes|locacao anual|aluguel anual|contrato anual|"
    r"contrato de 12 meses)\b"
)
SHORT_STAY_RISK_PATTERN = re.compile(
    r"\b(?:guarapari|praia|beira mar|frente mar|orla|mobiliad[oa]|wifi|"
    r"jogo de cama|hospedes?|pessoas?)\b"
)
SUSPICIOUS_SHORT_STAY_MAX_PRICE = 600.0
MIN_PRICE_WITHOUT_EXPLICIT_MONTHLY_EVIDENCE = 1_000.0


def normalize_contract_text(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = re.sub(r"[^a-zA-Z0-9]+", " ", text).casefold()
    return re.sub(r"\s+", " ", text).strip()


def listing_text(row: Mapping[str, object]) -> str:
    return " ".join(normalize_contract_text(row.get(field)) for field in TEXT_FIELDS)


def listing_price(row: Mapping[str, object]) -> float | None:
    for field in PRICE_FIELDS:
        value = row.get(field)
        if value is None:
            continue
        if isinstance(value, (int, float)):
            numeric_value = float(value)
            if isfinite(numeric_value):
                return numeric_value
            continue

        text = str(value).strip().replace("R$", "").replace(" ", "")
        text = re.sub(r"[^0-9,.-]", "", text)
        if not text:
            continue
        if "," in text and "." in text:
            text = text.replace(".", "").replace(",", ".")
        elif "," in text:
            text = text.replace(",", ".")
        try:
            return float(text)
        except ValueError:
            continue
    return None


def has_explicit_long_term_evidence(row: Mapping[str, object]) -> bool:
    original_text = " ".join(
        normalize_contract_text(row.get(field)) for field in ("titulo", "descricao")
    )
    return bool(LONG_TERM_PATTERN.search(original_text))


def monthly_rental_exclusion_reason(row: Mapping[str, object]) -> str | None:
    text = listing_text(row)
    price = listing_price(row)
    transaction = normalize_contract_text(
        row.get("transacao") or row.get("transaction") or row.get("operation")
    )

    if transaction in {"sale", "venda", "sell", "comprar"}:
        return "transacao_venda"
    if SEASONAL_PATTERN.search(text):
        return "aluguel_temporada_ou_diaria"
    if COMMERCIAL_PATTERN.search(text):
        return "imovel_comercial_ou_terreno"
    if GARAGE_ONLY_PATTERN.search(text):
        return "somente_vaga"
    if (
        "vaga de garagem" in text or "garagem para alugar" in text
    ) and not RESIDENTIAL_EVIDENCE_PATTERN.search(text):
        return "somente_vaga"
    if ROOM_ONLY_PATTERN.search(text):
        return "aluguel_de_quarto"
    if WANTED_LISTING_PATTERN.search(text):
        return "anuncio_de_procura_por_imovel"
    if (
        price is not None
        and 0 < price < MIN_PRICE_WITHOUT_EXPLICIT_MONTHLY_EVIDENCE
        and not has_explicit_long_term_evidence(row)
    ):
        return "preco_baixo_sem_periodicidade_mensal_confirmada"
    if (
        price is not None
        and 0 < price <= SUSPICIOUS_SHORT_STAY_MAX_PRICE
        and SHORT_STAY_RISK_PATTERN.search(text)
        and not has_explicit_long_term_evidence(row)
    ):
        return "preco_de_curta_duracao_sem_evidencia_mensal"
    if SALE_PATTERN.search(text) and not RENT_PATTERN.search(text) and transaction != "rent":
        return "anuncio_apenas_venda"
    return None


def is_monthly_residential_rental(row: Mapping[str, object]) -> bool:
    return monthly_rental_exclusion_reason(row) is None
