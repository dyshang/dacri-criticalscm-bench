"""LambdaMART ranker (default ranker per §5.3)."""
from __future__ import annotations

import numpy as np

from .features import FEATURE_NAMES


class LambdaMARTRanker:
    name = "lambdamart"

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        random_state: int = 0,
    ) -> None:
        self.params = {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "random_state": random_state,
            "verbose": -1,
        }
        self._model = None

    def fit(
        self,
        feature_matrices: list[np.ndarray],
        y_labels: list[np.ndarray],
    ) -> "LambdaMARTRanker":
        import lightgbm as lgb

        valid_X, valid_Y, valid_groups = [], [], []
        for X_i, Y_i in zip(feature_matrices, y_labels, strict=True):
            if X_i.size == 0 or Y_i.size == 0:
                continue
            valid_X.append(X_i)
            # Discretize Y into integer relevance grades 0..4 per group
            y_arr = np.maximum(Y_i, 0.0)
            ranks = (-y_arr).argsort().argsort()  # 0 = best, len-1 = worst
            grades = np.maximum(4 - ranks, 0).astype(int)
            valid_Y.append(grades)
            valid_groups.append(len(Y_i))

        if not valid_X:
            return self

        X = np.concatenate(valid_X, axis=0)
        y_graded = np.concatenate(valid_Y, axis=0)
        self._model = lgb.LGBMRanker(**self.params)
        self._model.fit(X, y_graded, group=valid_groups)
        return self

    def score(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Raw ranker scores, one per candidate row.

        Available at decision time and carries no label information, so it is
        the score the explanation layer is allowed to see.
        """
        if self._model is None or feature_matrix.size == 0:
            return np.zeros(len(feature_matrix), dtype=float)
        return np.asarray(self._model.predict(feature_matrix), dtype=float)

    def rank(
        self,
        feature_matrix: np.ndarray,
        candidate_names: list[str],
    ) -> list[str]:
        if self._model is None or feature_matrix.size == 0:
            return list(candidate_names)
        scores = self.score(feature_matrix)
        order = np.argsort(-scores)
        return [candidate_names[i] for i in order]

    def feature_importance(self) -> dict[str, float]:
        if self._model is None:
            return {}
        imp = self._model.feature_importances_
        return {FEATURE_NAMES[i]: float(imp[i]) for i in range(len(FEATURE_NAMES))}
