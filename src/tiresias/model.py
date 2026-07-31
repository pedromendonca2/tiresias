"""Runtime objects stored in the published Tirésias artifact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.property_metadata import UNKNOWN_CATEGORY
from src.tiresias.constants import (
    CATEGORICAL_FEATURES,
    COMPARABLE_CONFIGS,
    LISTING_METADATA_CATEGORICAL_FEATURES,
    LISTING_METADATA_NUMERIC_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    SUPPORTED_CITIES,
    TARGET,
)


COMPARABLE_NUMERIC_COLUMNS = ["area_util", "quartos", "banheiros", "vagas"]
MODEL_CATEGORICAL_FEATURES = [
    *CATEGORICAL_FEATURES,
    *LISTING_METADATA_CATEGORICAL_FEATURES,
]
MODEL_NUMERIC_FEATURES = [
    *NUMERIC_FEATURES,
    *LISTING_METADATA_NUMERIC_FEATURES,
]


@dataclass
class ComparableIndex:
    """Small nearest-property index bundled with the artifact."""

    reference: pd.DataFrame

    def _candidate_indices(self, row: pd.Series, minimum: int) -> np.ndarray:
        city = self.reference["cidade"].eq(row["cidade"])
        property_type = self.reference["tipo"].eq(row["tipo"])
        neighborhood = self.reference["bairro"].eq(row["bairro"])
        for mask in [
            city & property_type & neighborhood,
            city & property_type,
            property_type,
        ]:
            indices = np.flatnonzero(mask.to_numpy())
            if len(indices) >= minimum:
                return indices
        same_type = np.flatnonzero(property_type.to_numpy())
        return same_type if len(same_type) else np.arange(len(self.reference))

    def predict_one(
        self,
        row: pd.Series,
        *,
        k: int,
        aggregation: str,
        area_beta: float | None,
    ) -> float:
        candidates = self._candidate_indices(row, k)
        query = pd.to_numeric(
            row[COMPARABLE_NUMERIC_COLUMNS], errors="coerce"
        ).fillna(self.medians)
        distances = np.sqrt(
            np.square(
                (self.numeric.iloc[candidates].to_numpy() - query.to_numpy())
                / self.scales.to_numpy()
            ).sum(axis=1)
        )
        nearest = candidates[np.argsort(distances, kind="stable")[:k]]
        prices = self.reference.iloc[nearest][TARGET].to_numpy(dtype=float)
        if area_beta is not None:
            comparable_area = self.reference.iloc[nearest]["area_util"].to_numpy(
                dtype=float
            )
            prices = prices * np.power(
                float(row["area_util"]) / comparable_area, area_beta
            )
        if aggregation == "median":
            return float(np.median(prices))
        if aggregation == "geometric":
            return float(np.exp(np.mean(np.log(prices))))
        raise ValueError(f"Agregação de comparáveis desconhecida: {aggregation}")

    def predict(self, rows: pd.DataFrame, **config: object) -> np.ndarray:
        return np.array(
            [self.predict_one(row, **config) for _, row in rows.iterrows()],
            dtype=float,
        )


class TiresiasRegressor:
    """Combine a statistical estimate with nearby reference properties."""

    def __init__(
        self,
        xgb_weight: float = 0.80,
        comparable_config_name: str = "geometrica_area_k5",
    ) -> None:
        self.xgb_weight = xgb_weight
        self.comparable_config_name = comparable_config_name

    @staticmethod
    def _complete_features(features: pd.DataFrame) -> pd.DataFrame:
        completed = features.copy()
        for column in MODEL_CATEGORICAL_FEATURES:
            if column not in completed:
                completed[column] = UNKNOWN_CATEGORY
        for column in MODEL_NUMERIC_FEATURES:
            if column not in completed:
                completed[column] = np.nan
        return completed

    @staticmethod
    def _validate_required_features(features: pd.DataFrame) -> None:
        area = pd.to_numeric(features["area_util"], errors="coerce")
        invalid = area.isna() | area.le(0)
        for column in ("tipo", "cidade", "bairro"):
            values = features[column].astype("string").str.strip().str.casefold()
            invalid |= values.isna() | values.eq("") | values.eq(UNKNOWN_CATEGORY)
        cities = features["cidade"].astype("string").str.casefold()
        invalid |= ~cities.isin(SUPPORTED_CITIES)
        if invalid.any():
            rows = ", ".join(str(index) for index in features.index[invalid][:10])
            raise ValueError(f"Imóveis fora do contrato nos índices: {rows}")

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        completed = self._complete_features(features)
        self._validate_required_features(completed)
        statistical = np.maximum(
            self.xgb_model_.predict(completed[MODEL_FEATURES]), 0
        )
        comparable = self.comparable_index_.predict(
            completed,
            **COMPARABLE_CONFIGS[self.comparable_config_name],
        )
        return self.xgb_weight * statistical + (1 - self.xgb_weight) * comparable
