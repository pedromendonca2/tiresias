#!/usr/bin/env python3
"""Measure cold and warm inference latency with a public CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tiresias import predict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mede a latência local do Tirésias.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "examples" / "entrada.csv",
    )
    parser.add_argument("--runs", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs <= 0:
        raise SystemExit("--runs deve ser positivo.")
    input_data = pd.read_csv(args.input)

    started_at = perf_counter()
    predict(input_data)
    cold = perf_counter() - started_at

    started_at = perf_counter()
    for _ in range(args.runs):
        predict(input_data)
    warm = (perf_counter() - started_at) / args.runs

    print(f"imóveis por rodada: {len(input_data)}")
    print(f"primeira rodada: {cold:.3f}s")
    print(f"média com artefato em cache: {warm:.3f}s")


if __name__ == "__main__":
    main()
