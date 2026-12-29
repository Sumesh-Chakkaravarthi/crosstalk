"""Pre-deployment incumbent clinical prediction models (A, B, C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

IncumbentKind = Literal["logistic", "gbdt"]


@dataclass
class IncumbentModelZoo:
    """Frozen incumbent models trained on an independent pre-deployment cohort."""

    model_a_aki: Pipeline
    model_b_mortality: Pipeline
    model_c_sepsis: Pipeline
    feature_names: tuple[str, ...]

    def predict_a(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model_a_aki.predict_proba(X)[:, 1], dtype=np.float64)

    def predict_b(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model_b_mortality.predict_proba(X)[:, 1], dtype=np.float64)

    def predict_c(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model_c_sepsis.predict_proba(X)[:, 1], dtype=np.float64)


def fit_incumbent_zoo(
    X_train: np.ndarray,
    y_a_train: np.ndarray,
    y_b_train: np.ndarray,
    y_c_train: np.ndarray,
    feature_names: tuple[str, ...],
    seed: int = 101,
) -> IncumbentModelZoo:
    """Train well-calibrated baseline incumbent models A, B, C strictly on baseline data."""

    def _fit_one(y: np.ndarray) -> Pipeline:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=500, random_state=seed)),
            ]
        )
        pipe.fit(X_train, y)
        return pipe

    return IncumbentModelZoo(
        model_a_aki=_fit_one(y_a_train),
        model_b_mortality=_fit_one(y_b_train),
        model_c_sepsis=_fit_one(y_c_train),
        feature_names=feature_names,
    )
