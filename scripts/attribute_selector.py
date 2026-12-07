"""Багатокритеріальний відбір семантичних атрибутів."""

from __future__ import annotations

import json
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.feature_selection import mutual_info_classif


class AttributeRating(NamedTuple):
    """Позиція атрибута в повному рейтингу та його інтегральна оцінка."""

    attribute_index: int
    score: float


class SelectionLogEntry(NamedTuple):
    """Компоненти оцінки атрибута на ітерації його вибору."""

    iteration: int
    attribute_index: int
    score: float
    reconstruction_quality: float
    stability: float
    discriminativeness: float
    redundancy: float


class AttributeSelectionResult(NamedTuple):
    """Рейтинг, компоненти оцінки, відібрана множина та журнал відбору."""

    rating: tuple[AttributeRating, ...]
    components: dict[str, NDArray[np.float64]]
    S_K: frozenset[int]
    selection_log: tuple[SelectionLogEntry, ...]


def selection_to_payload(
    result: AttributeSelectionResult,
    attribute_names: Sequence[str] | None = None,
) -> dict[str, object]:
    """Серіалізує результат відбору у формат ``selection.json``."""
    return {
        "rating": [
            {
                "attribute_index": entry.attribute_index,
                "score": entry.score,
                **(
                    {"name": attribute_names[entry.attribute_index]}
                    if attribute_names is not None
                    else {}
                ),
            }
            for entry in result.rating
        ],
        "components": {
            name: values.tolist()
            for name, values in result.components.items()
        },
        "S_K": sorted(result.S_K),
        "selection_log": [
            {
                **entry._asdict(),
                **(
                    {"name": attribute_names[entry.attribute_index]}
                    if attribute_names is not None
                    else {}
                ),
            }
            for entry in result.selection_log
        ],
    }


class AttributeSelector:
    """Послідовно ранжує атрибути.

    Взаємну інформацію оцінює ``sklearn.feature_selection.mutual_info_classif``
    (оцінювач k-найближчих сусідів для неперервних атрибутів).
    Якщо передати ``validation_data`` у ``fit``, ваги вибираються на скінченній
    сітці від 0,05 до 0,70 з кроком 0,05 за середнім інтегральним балом
    top-k атрибутів на валідації.
    """

    _WEIGHT_GRID_DENOMINATOR = 20
    _WEIGHT_GRID_MIN_UNITS = 1
    _WEIGHT_GRID_MAX_UNITS = 14

    def __init__(
        self,
        alpha: float = 0.25,
        beta: float = 0.25,
        gamma: float = 0.25,
        delta: float = 0.25,
        *,
        n_neighbors: int = 3,
        random_state: int = 0,
    ) -> None:
        weights = np.asarray([alpha, beta, gamma, delta], dtype=np.float64)
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError(
                "Ваги alpha, beta, gamma та delta мають бути скінченними "
                "невід'ємними числами."
            )
        if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-9):
            raise ValueError("Сума ваг alpha, beta, gamma та delta має дорівнювати 1.")
        if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer)):
            raise ValueError("n_neighbors має бути додатним цілим числом.")
        if n_neighbors < 1:
            raise ValueError("n_neighbors має бути додатним цілим числом.")
        if isinstance(random_state, bool) or not isinstance(random_state, (int, np.integer)):
            raise ValueError("random_state має бути цілим числом.")
        if not 0 <= random_state <= np.iinfo(np.uint32).max:
            raise ValueError("random_state має бути в межах діапазону uint32.")

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.delta = float(delta)
        self.n_neighbors = int(n_neighbors)
        self.random_state = int(random_state)
        self.n_features_in_: int | None = None
        self.result_: AttributeSelectionResult | None = None
        self.validation_score_: float | None = None

    def select(
        self,
        attributes: ArrayLike,
        labels: ArrayLike,
        reconstructed_runs: ArrayLike,
        *,
        k: int,
        validation_data: tuple[ArrayLike, ArrayLike, ArrayLike] | None = None,
        output_dir: str | Path | None = None,
        attribute_names: Sequence[str] | None = None,
    ) -> AttributeSelectionResult:
        """Повертає повний рейтинг, оцінки, S_K і журнал послідовного відбору.

        ``attributes`` має форму (зразки, атрибути), а
        ``reconstructed_runs`` — (запуски, зразки, атрибути). Кожен запуск
        містить реконструкцію матриці ``attributes`` через окремо навчену
        матрицю переходу.
        ``validation_data`` — необов'язкова трійка
        (validation_attributes, validation_labels, validation_reconstructed_runs).
        Якщо її передано, ваги вибираються в діапазоні від 0,05 до 0,70
        з кроком 0,05; інакше використовуються ваги, задані під час створення
        селектора.
        ``attribute_names`` — назви атрибутів у тому ж порядку, що й стовпці
        ``attributes``; за наявності вони записуються в кожен запис рейтингу
        та журналу ``selection.json``.

        Рейтинг будується повним жадібним проходом; ``S_K`` містить його перші
        ``k`` атрибутів. Якщо передано ``output_dir``, повний результат
        записується у ``selection.json`` у цій директорії.
        """
        self.result_ = None
        self.n_features_in_ = None
        self.validation_score_ = None

        values = self._as_matrix(attributes, "attributes")
        targets = np.asarray(labels)
        predictions = np.asarray(reconstructed_runs, dtype=np.float64)
        if values.shape[0] < 2:
            raise ValueError("attributes має містити щонайменше два зразки.")
        if values.shape[1] == 0:
            raise ValueError("attributes має містити щонайменше один атрибут.")
        if attribute_names is not None and (
            isinstance(attribute_names, (str, bytes))
            or len(attribute_names) != values.shape[1]
            or any(
                not isinstance(name, str) or not name.strip()
                for name in attribute_names
            )
        ):
            raise ValueError(
                "attribute_names має містити непорожню назву для кожного атрибута."
            )
        if targets.ndim != 1 or targets.shape[0] != values.shape[0]:
            raise ValueError("labels має бути вектором з одним значенням на кожен зразок.")
        if targets.dtype.kind in "iufc" and not np.isfinite(targets).all():
            raise ValueError("labels не має містити NaN або нескінченні значення.")
        if np.unique(targets).size < 2:
            raise ValueError("Для оцінювання взаємної інформації потрібні щонайменше два класи.")
        if predictions.ndim != 3 or predictions.shape[1:] != values.shape:
            raise ValueError(
                "reconstructed_runs має мати форму "
                "(запуски, кількість зразків, кількість атрибутів)."
            )
        if predictions.shape[0] < 2:
            raise ValueError("Для оцінювання стабільності потрібні щонайменше два запуски.")
        if not np.isfinite(predictions).all():
            raise ValueError("reconstructed_runs не має містити NaN або нескінченні значення.")
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise ValueError("k має бути цілим числом у межах кількості атрибутів.")
        if not 1 <= k <= values.shape[1]:
            raise ValueError("k має бути в межах від 1 до кількості атрибутів.")

        validation_components = None
        validation_correlations = None
        if validation_data is not None:
            (
                validation_values,
                validation_targets,
                validation_predictions,
            ) = self._as_validation_data(validation_data, values.shape[1])
            validation_components, validation_correlations = self._calc_components(
                validation_values,
                validation_targets,
                validation_predictions,
            )

        component_values, absolute_correlations = self._calc_components(
            values,
            targets,
            predictions,
        )
        weights = (self.alpha, self.beta, self.gamma, self.delta)
        validation_score = None
        if validation_components is not None and validation_correlations is not None:
            weights, validation_score = self._select_weights(
                component_values,
                absolute_correlations,
                validation_components,
                validation_correlations,
                int(k),
            )

        selected: list[int] = []
        rating: list[AttributeRating] = []
        selection_log: list[SelectionLogEntry] = []

        for iteration, (attribute_index, score, redundancy_score) in enumerate(
            self._rank(
                component_values,
                absolute_correlations,
                weights,
            ),
            start=1,
        ):
            component_values["redundancy"][attribute_index] = redundancy_score
            component_values["score"][attribute_index] = score
            rating.append(AttributeRating(attribute_index, score))
            selection_log.append(
                SelectionLogEntry(
                    iteration=iteration,
                    attribute_index=attribute_index,
                    score=score,
                    reconstruction_quality=float(
                        component_values["reconstruction_quality"][attribute_index]
                    ),
                    stability=float(component_values["stability"][attribute_index]),
                    discriminativeness=float(
                        component_values["discriminativeness"][attribute_index]
                    ),
                    redundancy=redundancy_score,
                )
            )
            selected.append(attribute_index)

        result = AttributeSelectionResult(
            rating=tuple(rating),
            components=component_values,
            S_K=frozenset(selected[: int(k)]),
            selection_log=tuple(selection_log),
        )
        if output_dir is not None:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "selection.json").write_text(
                json.dumps(selection_to_payload(result, attribute_names), indent=2),
                encoding="utf-8",
            )
        self.alpha, self.beta, self.gamma, self.delta = weights
        self.validation_score_ = validation_score
        self.n_features_in_ = values.shape[1]
        self.result_ = result
        return result

    def _as_validation_data(
        self,
        validation_data: tuple[ArrayLike, ArrayLike, ArrayLike],
        n_features: int,
    ) -> tuple[NDArray[np.float64], NDArray, NDArray[np.float64]]:
        if not isinstance(validation_data, tuple) or len(validation_data) != 3:
            raise ValueError(
                "validation_data має бути трійкою "
                "(validation_attributes, validation_labels, "
                "validation_reconstructed_runs)."
            )
        raw_values, raw_targets, raw_predictions = validation_data
        values = self._as_matrix(raw_values, "validation_attributes")
        targets = np.asarray(raw_targets)
        predictions = np.asarray(raw_predictions, dtype=np.float64)
        if values.shape[0] < 2:
            raise ValueError(
                "validation_attributes має містити щонайменше два зразки."
            )
        if values.shape[1] != n_features:
            raise ValueError(
                "validation_attributes має містити стільки ж атрибутів, "
                "скільки attributes."
            )
        if targets.ndim != 1 or targets.shape[0] != values.shape[0]:
            raise ValueError(
                "validation_labels має бути вектором з одним значенням "
                "на кожен validation-зразок."
            )
        if targets.dtype.kind in "iufc" and not np.isfinite(targets).all():
            raise ValueError(
                "validation_labels не має містити NaN або нескінченні значення."
            )
        if np.unique(targets).size < 2:
            raise ValueError(
                "Для оцінювання validation-вибірки потрібні щонайменше два класи."
            )
        if predictions.ndim != 3 or predictions.shape[1:] != values.shape:
            raise ValueError(
                "validation_reconstructed_runs має мати форму "
                "(запуски, кількість validation-зразків, кількість атрибутів)."
            )
        if predictions.shape[0] < 2:
            raise ValueError(
                "Для оцінювання стабільності на validation потрібні "
                "щонайменше два запуски."
            )
        if not np.isfinite(predictions).all():
            raise ValueError(
                "validation_reconstructed_runs не має містити NaN "
                "або нескінченні значення."
            )
        return values, targets, predictions

    def _calc_components(
        self,
        values: NDArray[np.float64],
        targets: NDArray,
        predictions: NDArray[np.float64],
    ) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]]:
        reconstruction_errors = np.mean(
            np.abs(predictions - values[np.newaxis, :, :]),
            axis=1,
        )
        if not np.isfinite(reconstruction_errors).all():
            raise ValueError("Похибка реконструкції вийшла за межі скінченних значень.")

        reconstruction_quality_by_run = np.vstack(
            [
                self._normalize(error, higher_is_better=False, constant_value=1.0)
                for error in reconstruction_errors
            ]
        )
        reconstruction_quality = self._normalize(
            reconstruction_errors.mean(axis=0),
            higher_is_better=False,
            constant_value=1.0,
        )
        mean_quality = reconstruction_quality_by_run.mean(axis=0)
        stability = np.clip(
            1.0
            - reconstruction_quality_by_run.std(axis=0)
            / (np.finfo(np.float64).eps + mean_quality),
            0.0,
            1.0,
        )

        discrete_features = np.asarray(
            [np.unique(values[:, index]).size <= 2 for index in range(values.shape[1])],
            dtype=bool,
        )
        mutual_information = mutual_info_classif(
            values,
            targets,
            discrete_features=discrete_features,
            n_neighbors=min(self.n_neighbors, values.shape[0] - 1),
            random_state=self.random_state,
        )
        discriminativeness = self._normalize(
            mutual_information,
            higher_is_better=True,
            constant_value=0.0,
        )
        return (
            {
                "reconstruction_error": reconstruction_errors.mean(axis=0),
                "reconstruction_quality": reconstruction_quality,
                "stability": stability,
                "mutual_information": mutual_information,
                "discriminativeness": discriminativeness,
                "redundancy": np.zeros(values.shape[1], dtype=np.float64),
                "score": np.zeros(values.shape[1], dtype=np.float64),
            },
            self._absolute_correlations(values),
        )

    def _select_weights(
        self,
        training_components: dict[str, NDArray[np.float64]],
        training_correlations: NDArray[np.float64],
        validation_components: dict[str, NDArray[np.float64]],
        validation_correlations: NDArray[np.float64],
        k: int,
    ) -> tuple[tuple[float, float, float, float], float]:
        best_weights: tuple[float, float, float, float] | None = None
        best_score = -np.inf
        denominator = self._WEIGHT_GRID_DENOMINATOR
        minimum_units = self._WEIGHT_GRID_MIN_UNITS
        maximum_units = self._WEIGHT_GRID_MAX_UNITS
        for alpha_units, beta_units, gamma_units in product(
            range(minimum_units, maximum_units + 1),
            repeat=3,
        ):
            delta_units = denominator - alpha_units - beta_units - gamma_units
            if not minimum_units <= delta_units <= maximum_units:
                continue
            weights = (
                alpha_units / denominator,
                beta_units / denominator,
                gamma_units / denominator,
                delta_units / denominator,
            )
            training_selection = self._rank(
                training_components,
                training_correlations,
                weights,
                limit=k,
            )
            validation_score = self._validation_score(
                [attribute_index for attribute_index, _, _ in training_selection],
                validation_components,
                validation_correlations,
                weights,
            )
            if validation_score > best_score:
                best_weights = weights
                best_score = validation_score

        if best_weights is None:
            raise RuntimeError("Не вдалося підібрати ваги на скінченній сітці.")
        return best_weights, best_score

    @classmethod
    def _rank(
        cls,
        components: dict[str, NDArray[np.float64]],
        absolute_correlations: NDArray[np.float64],
        weights: tuple[float, float, float, float],
        *,
        limit: int | None = None,
    ) -> list[tuple[int, float, float]]:
        remaining = list(range(components["score"].size))
        selected: list[int] = []
        ranked: list[tuple[int, float, float]] = []
        count = len(remaining) if limit is None else min(limit, len(remaining))
        alpha, beta, gamma, delta = weights
        for _ in range(count):
            redundancy = cls._redundancy(absolute_correlations, remaining, selected)
            scores = (
                alpha * components["reconstruction_quality"][remaining]
                + beta * components["stability"][remaining]
                + gamma * components["discriminativeness"][remaining]
                - delta * redundancy
            )
            best_position = max(
                range(len(remaining)),
                key=lambda position: (scores[position], -remaining[position]),
            )
            attribute_index = remaining.pop(best_position)
            score = float(scores[best_position])
            redundancy_score = float(redundancy[best_position])
            selected.append(attribute_index)
            ranked.append((attribute_index, score, redundancy_score))
        return ranked

    @classmethod
    def _validation_score(
        cls,
        selected: list[int],
        components: dict[str, NDArray[np.float64]],
        absolute_correlations: NDArray[np.float64],
        weights: tuple[float, float, float, float],
    ) -> float:
        alpha, beta, gamma, delta = weights
        scores = []
        for position, attribute_index in enumerate(selected):
            redundancy = (
                0.0
                if position == 0
                else float(
                    np.max(absolute_correlations[attribute_index, selected[:position]])
                )
            )
            scores.append(
                alpha * components["reconstruction_quality"][attribute_index]
                + beta * components["stability"][attribute_index]
                + gamma * components["discriminativeness"][attribute_index]
                - delta * redundancy
            )
        return float(np.mean(scores))

    @staticmethod
    def _as_matrix(values: ArrayLike, name: str) -> NDArray[np.float64]:
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError(f"{name} має бути двовимірною матрицею.")
        if matrix.shape[0] == 0:
            raise ValueError(f"{name} має містити щонайменше один зразок.")
        if not np.isfinite(matrix).all():
            raise ValueError(f"{name} не має містити NaN або нескінченні значення.")
        return matrix

    @staticmethod
    def _normalize(
        values: NDArray[np.float64],
        *,
        higher_is_better: bool,
        constant_value: float,
    ) -> NDArray[np.float64]:
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        if maximum == minimum:
            return np.full(values.shape, constant_value, dtype=np.float64)
        normalized = (values - minimum) / (maximum - minimum)
        if not higher_is_better:
            normalized = 1.0 - normalized
        return np.clip(normalized, 0.0, 1.0)

    @staticmethod
    def _absolute_correlations(values: NDArray[np.float64]) -> NDArray[np.float64]:
        centered = values - values.mean(axis=0)
        norms = np.sqrt(np.sum(np.square(centered), axis=0))
        denominator = np.outer(norms, norms)
        correlations = np.divide(
            centered.T @ centered,
            denominator,
            out=np.zeros((values.shape[1], values.shape[1]), dtype=np.float64),
            where=denominator > 0,
        )
        np.fill_diagonal(correlations, 0.0)
        return np.clip(np.abs(correlations), 0.0, 1.0)

    @staticmethod
    def _redundancy(
        absolute_correlations: NDArray[np.float64],
        remaining: list[int],
        selected: list[int],
    ) -> NDArray[np.float64]:
        if not selected:
            return np.zeros(len(remaining), dtype=np.float64)
        return np.max(absolute_correlations[np.ix_(remaining, selected)], axis=1)
