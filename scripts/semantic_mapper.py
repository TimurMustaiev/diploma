from __future__ import annotations

import json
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
    ) -> None:
        if regression_type not in {"ridge", "lasso"}:
            raise ValueError("regression_type має бути 'ridge' або 'lasso'.")

        self.regression_type = regression_type
        self.transition_matrix_: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None
        self.selected_alpha_: float | None = None
        self.validation_scores_: dict[float, float] = {}
        self.lasso_convergence_: dict[float, bool] = {}
        self.attribute_errors_: NDArray[np.float64] | None = None
        self.validation_metrics_: dict[str, float] = {}

    @classmethod
    def load(cls, path: Path) -> SemanticMapper:
        """Завантажити збережену матрицю переходу."""
        with np.load(path) as archive:
            transition = np.asarray(archive["transition_matrix"], dtype=np.float64)
        if transition.ndim != 2 or 0 in transition.shape:
            raise ValueError("Матриця переходу має бути непорожньою двовимірною матрицею.")
        if not np.isfinite(transition).all():
            raise ValueError("Матриця переходу не має містити NaN або нескінченні значення.")

        mapper = cls()
        mapper.transition_matrix_ = transition
        mapper.n_features_in_ = transition.shape[0]
        errors_path = path.with_name("attribute_errors.txt")
        if errors_path.is_file():
            attribute_errors = np.loadtxt(errors_path, dtype=np.float64)
            attribute_errors = np.asarray(attribute_errors, dtype=np.float64).reshape(-1)
            if attribute_errors.size != transition.shape[1]:
                raise ValueError(
                    "Файл attribute_errors.txt має містити похибку для кожного атрибута."
                )
            if not np.isfinite(attribute_errors).all():
                raise ValueError("Похибки атрибутів мають бути скінченними.")
            mapper.attribute_errors_ = attribute_errors
        return mapper

    def fit(
        self,
        A_train: ArrayLike,
        B_train: ArrayLike,
        A_val: ArrayLike,
        B_val: ArrayLike,
        alpha_candidates: ArrayLike,
        *,
        output_dir: Path,
    ) -> SemanticMapper:
        """Навчити T*, обрати alpha та зберегти матрицю переходу."""
        self.transition_matrix_ = None
        self.n_features_in_ = None
        self.selected_alpha_ = None
        self.validation_scores_ = {}
        self.lasso_convergence_ = {}
        self.attribute_errors_ = None
        self.validation_metrics_ = {}
        A = self._as_matrix(A_train, "A_train")
        B = self._as_matrix(B_train, "B_train")
        if A.shape[0] != B.shape[0]:
            raise ValueError("A_train і B_train мають містити однакову кількість рядків.")
        if A.shape[1] == 0 or B.shape[1] == 0:
            raise ValueError("Матриці навчання мають містити принаймні одну ознаку.")

        validation_features = self._as_matrix(A_val, "A_val")
        validation_targets = self._as_matrix(B_val, "B_val")
        if validation_features.shape[1] != A.shape[1]:
            raise ValueError("A_val має містити стільки ж ознак, скільки A_train.")
        if validation_targets.shape != (
            validation_features.shape[0],
            B.shape[1],
        ):
            raise ValueError("B_val має відповідати розмірностям A_val і B_train.")

        alpha_candidates = self._validate_alpha_candidates(alpha_candidates)
        selected_alpha = alpha_candidates[0]
        best_error = float("inf")
        best_transition: NDArray[np.float64] | None = None
        best_attribute_errors: NDArray[np.float64] | None = None
        best_predictions: NDArray[np.float64] | None = None
        for alpha in alpha_candidates:
            if self.regression_type == "ridge":
                gram = A.T @ A
                gram.flat[:: gram.shape[0] + 1] += alpha
                candidate_transition = np.linalg.solve(gram, A.T @ B)
            else:
                candidate_transition, converged = self._fit_lasso(A, B, alpha)
                self.lasso_convergence_[alpha] = converged
                if not converged:
                    continue

            predictions = validation_features @ candidate_transition
            attribute_errors = np.mean(
                np.abs(validation_targets - predictions),
                axis=0,
            )
            error = float(np.mean(attribute_errors))
            self.validation_scores_[alpha] = error
            if error < best_error:
                selected_alpha = alpha
                best_error = error
                best_transition = candidate_transition
                best_attribute_errors = attribute_errors.copy()
                best_predictions = predictions
        if best_transition is None:
            raise RuntimeError(
                "Жодне значення alpha не досягло збіжності або не було оцінене."
            )
        transition = best_transition
        if best_predictions is None:
            raise RuntimeError("Не вдалося отримати реконструкцію для обраної моделі.")
        self.validation_metrics_ = self._calculate_metrics(
            validation_targets,
            best_predictions,
        )

        self.transition_matrix_ = transition
        self.n_features_in_ = A.shape[1]
        self.selected_alpha_ = selected_alpha
        self.attribute_errors_ = best_attribute_errors
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez(output_dir / "transition.npz", transition_matrix=transition)
        if self.attribute_errors_ is not None:
            np.savetxt(
                output_dir / "attribute_errors.txt",
                self.attribute_errors_,
                fmt="%.10g",
            )
        (output_dir / "semantic_mapper_results.json").write_text(
            json.dumps(self.validation_metrics_, indent=2),
            encoding="utf-8",
        )
        return self

    def record_test_metrics(
        self,
        A_test: ArrayLike,
        B_test: ArrayLike,
        *,
        output_dir: Path,
    ) -> None:
        """Додати метрики реконструкції test-вибірки до JSON-результатів."""
        test_features = self._as_matrix(A_test, "A_test")
        test_targets = self._as_matrix(B_test, "B_test")
        predictions = self.transform(test_features)
        if test_targets.shape != predictions.shape:
            raise ValueError("B_test має відповідати розмірностям A_test і матриці переходу.")

        results_path = output_dir / "semantic_mapper_results.json"
        results = self.validation_metrics_.copy()
        if results_path.is_file():
            saved_results = json.loads(results_path.read_text(encoding="utf-8"))
            if not isinstance(saved_results, dict):
                raise ValueError("Файл semantic_mapper_results.json має містити JSON-об'єкт.")
            results.update(saved_results)
            if self.validation_metrics_:
                results.update(self.validation_metrics_)

        test_metrics = self._calculate_metrics(test_targets, predictions)
        results.update(
            {
                f"{name}_test": value
                for name, value in test_metrics.items()
            }
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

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

    def _fit_lasso(
        self,
        A: NDArray[np.float64],
        B: NDArray[np.float64],
        alpha: float,
    ) -> tuple[NDArray[np.float64], bool]:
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
                return transition, False

        return transition, True

    def _validate_alpha_candidates(
        self,
        alpha_candidates: ArrayLike,
    ) -> tuple[float, ...]:
        values = np.asarray(alpha_candidates, dtype=np.float64)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("alpha_candidates має містити хоча б одне значення.")
        candidates = tuple(float(value) for value in values)
        if any(not np.isfinite(value) or value <= 0 for value in candidates):
            raise ValueError("Усі alpha_candidates мають бути скінченними додатними числами.")
        if len(set(candidates)) != len(candidates):
            raise ValueError("alpha_candidates не має містити повторів.")
        return candidates

    @staticmethod
    def _mean_attribute_correlation(
        targets: NDArray[np.float64],
        predictions: NDArray[np.float64],
    ) -> float:
        centered_targets = targets - targets.mean(axis=0)
        centered_predictions = predictions - predictions.mean(axis=0)
        target_norms = np.linalg.norm(centered_targets, axis=0)
        prediction_norms = np.linalg.norm(centered_predictions, axis=0)
        denominators = target_norms * prediction_norms
        correlations = np.zeros(targets.shape[1], dtype=np.float64)
        valid = denominators > 0
        correlations[valid] = (
            np.sum(centered_targets[:, valid] * centered_predictions[:, valid], axis=0)
            / denominators[valid]
        )
        return float(np.mean(np.clip(correlations, -1.0, 1.0)))

    @classmethod
    def _calculate_metrics(
        cls,
        targets: NDArray[np.float64],
        predictions: NDArray[np.float64],
    ) -> dict[str, float]:
        residuals = targets - predictions
        return {
            "MAE_sem": float(np.mean(np.abs(residuals))),
            "PCC_mean": cls._mean_attribute_correlation(targets, predictions),
            "RMSE": float(np.sqrt(np.mean(np.square(residuals)))),
        }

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