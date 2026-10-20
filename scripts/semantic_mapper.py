from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


RegressionType = Literal["ridge", "lasso"]
LASSO_MAX_ITER = 10_000
LASSO_TOLERANCE = 1e-6
DEFAULT_ALPHA_MIN = 1e-3
DEFAULT_ALPHA_MAX = 1e3
DEFAULT_ALPHA_GRID_SIZE = 100


class SemanticMapper:
    def __init__(
        self,
        regression_type: RegressionType = "ridge",
        alpha: float = 1.0,
    ) -> None:
        if regression_type not in {"ridge", "lasso"}:
            raise ValueError("regression_type має бути 'ridge' або 'lasso'.")
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha має бути скінченним додатним числом.")

        self.regression_type = regression_type
        self.alpha = alpha
        self.transition_matrix_: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None
        self.selected_alpha_: float | None = None
        self.validation_scores_: dict[float, float] = {}

    def fit(
        self,
        A_train: ArrayLike,
        B_train: ArrayLike,
        A_val: ArrayLike | None = None,
        B_val: ArrayLike | None = None,
        alpha_candidates: ArrayLike | None = None,
        *,
        output_dir: Path,
    ) -> SemanticMapper:
        """Навчити T*, обрати alpha та зберегти матрицю переходу."""
        self.transition_matrix_ = None
        self.n_features_in_ = None
        self.selected_alpha_ = None
        self.validation_scores_ = {}
        A = self._as_matrix(A_train, "A_train")
        B = self._as_matrix(B_train, "B_train")
        if A.shape[0] != B.shape[0]:
            raise ValueError("A_train і B_train мають містити однакову кількість рядків.")
        if A.shape[1] == 0 or B.shape[1] == 0:
            raise ValueError("Матриці навчання мають містити принаймні одну ознаку.")

        if (A_val is None) != (B_val is None):
            raise ValueError("A_val і B_val потрібно передавати разом.")
        if A_val is None:
            if alpha_candidates is not None:
                raise ValueError("alpha_candidates можна задавати лише з валідаційною вибіркою.")
            selected_alpha = self.alpha
        else:
            validation_features = self._as_matrix(A_val, "A_val")
            validation_targets = self._as_matrix(B_val, "B_val")
            if validation_features.shape[1] != A.shape[1]:
                raise ValueError("A_val має містити стільки ж ознак, скільки A_train.")
            if validation_targets.shape != (
                validation_features.shape[0],
                B.shape[1],
            ):
                raise ValueError("B_val має відповідати розмірностям A_val і B_train.")

            candidates = self._validate_alpha_candidates(alpha_candidates)
            selected_alpha = candidates[0]
            best_error = float("inf")
            best_transition: NDArray[np.float64] | None = None
            for candidate in candidates:
                candidate_transition = self._fit_transition(A, B, candidate)
                predictions = validation_features @ candidate_transition
                attribute_errors = np.mean(
                    np.abs(validation_targets - predictions),
                    axis=0,
                )
                error = float(np.mean(attribute_errors))
                self.validation_scores_[candidate] = error
                if error < best_error:
                    selected_alpha = candidate
                    best_error = error
                    best_transition = candidate_transition
            if best_transition is None:
                raise RuntimeError("Не вдалося оцінити жодного значення alpha.")
            transition = best_transition

        if A_val is None:
            transition = self._fit_transition(A, B, selected_alpha)
        self.transition_matrix_ = transition
        self.n_features_in_ = A.shape[1]
        self.selected_alpha_ = selected_alpha
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez(output_dir / "transition.npz", transition_matrix=transition)
        return self

    def transform(self, A: ArrayLike) -> NDArray[np.float64]:
        """Обчислити семантичні ознаки через T*"""
        if self.transition_matrix_ is None or self.n_features_in_ is None:
            raise RuntimeError("Спочатку потрібно оптимізувати матрицю переходу.")

        features = self._as_matrix(A, "A")
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"A має містити {self.n_features_in_} ознак, отримано {features.shape[1]}."
            )
        return features @ self.transition_matrix_

    def _fit_transition(
        self,
        A: NDArray[np.float64],
        B: NDArray[np.float64],
        alpha: float,
    ) -> NDArray[np.float64]:
        if self.regression_type == "ridge":
            gram = A.T @ A
            gram.flat[:: gram.shape[0] + 1] += alpha
            return np.linalg.solve(gram, A.T @ B)
        return self._fit_lasso(A, B, alpha)

    def _fit_lasso(
        self,
        A: NDArray[np.float64],
        B: NDArray[np.float64],
        alpha: float,
    ) -> NDArray[np.float64]:
        """Регуляризація L1"""
        gram = A.T @ A
        cross_product = A.T @ B
        transition = np.zeros_like(cross_product)
        diagonal = np.diag(gram)

        for target_index in range(B.shape[1]):
            coefficients = transition[:, target_index]
            for _ in range(LASSO_MAX_ITER):
                largest_update = 0.0
                for feature_index in range(A.shape[1]):
                    feature_norm = diagonal[feature_index]
                    if feature_norm == 0:
                        continue

                    previous = coefficients[feature_index]
                    partial_residual = (
                        cross_product[feature_index, target_index]
                        - gram[feature_index] @ coefficients
                        + feature_norm * previous
                    )
                    thresholded = np.sign(partial_residual) * max(
                        abs(partial_residual) - alpha / 2,
                        0.0,
                    )
                    updated = thresholded / feature_norm
                    coefficients[feature_index] = updated
                    largest_update = max(largest_update, abs(updated - previous))

                if largest_update <= LASSO_TOLERANCE * max(
                    1.0, float(np.max(np.abs(coefficients)))
                ):
                    break
            else:
                raise RuntimeError("Lasso не збігся за відведену кількість ітерацій.")

        return transition

    def _validate_alpha_candidates(
        self,
        alpha_candidates: ArrayLike | None,
    ) -> tuple[float, ...]:
        values = (
            np.logspace(
                np.log10(DEFAULT_ALPHA_MIN),
                np.log10(DEFAULT_ALPHA_MAX),
                num=DEFAULT_ALPHA_GRID_SIZE,
            )
            if alpha_candidates is None
            else np.asarray(alpha_candidates, dtype=np.float64)
        )
        if values.ndim != 1 or values.size == 0:
            raise ValueError("alpha_candidates має містити хоча б одне значення.")
        candidates = tuple(float(value) for value in values)
        if any(not np.isfinite(value) or value <= 0 for value in candidates):
            raise ValueError("Усі alpha_candidates мають бути скінченними додатними числами.")
        if len(set(candidates)) != len(candidates):
            raise ValueError("alpha_candidates не має містити повторів.")
        return candidates

    @staticmethod
    def _as_matrix(values: ArrayLike, name: str) -> NDArray[np.float64]:
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"{name} має бути двовимірною матрицею.")
        if matrix.shape[0] == 0:
            raise ValueError(f"{name} має містити принаймні один рядок.")
        if not np.isfinite(matrix).all():
            raise ValueError(f"{name} не має містити NaN або нескінченні значення.")
        return matrix