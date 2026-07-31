#!/usr/bin/env python3
"""Command-line interface for Tirésias."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.tiresias.predictor import (
    DEFAULT_MODEL_PATH,
    InvalidInputError,
    predict,
    prepare_model_input,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estima o aluguel mensal de imóveis residenciais da Grande Vitória."
    )
    parser.add_argument("--input", type=Path, default=Path("entrada.csv"))
    parser.add_argument("--output", type=Path, default=Path("resultado.csv"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.input.exists():
        raise SystemExit(f"Arquivo de entrada não encontrado: {args.input}")

    started_at = perf_counter()
    try:
        input_data = pd.read_csv(args.input)
        result = predict(input_data, args.model)
    except (InvalidInputError, FileNotFoundError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    elapsed = perf_counter() - started_at
    print(f"{len(result)} estimativas geradas em {elapsed:.2f}s → {args.output}")


if __name__ == "__main__":
    main()
