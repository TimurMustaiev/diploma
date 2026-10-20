"""Дискретизація вибраних неперервних семантичних ознак."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


DiscretizationMethod = Literal["quantile", "entropy"]


class Discretizer:
    """Навчає пороги для семантичних ознак і перетворює їх на категорії.

    ``B_hat_train`` має містити лише відібрані семантичні ознаки. До ``fit``
    передаються тільки навчальні дані або дозволена навчально-валідаційна
    частина; тестові дані не використовуються для оцінювання порогів.
    """

    def __init__(
        self,
        method: DiscretizationMethod = "quantile",
        n_bins: int = 3,
    ) -> None:
        if method not in {"quantile", "entropy"}:
            raise ValueError("method має бути 'quantile' або 'entropy'.")
        if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)):
            raise ValueError("n_bins має бути цілим числом не меншим за 2.")
        if n_bins < 2:
            raise ValueError("n_bins має бути цілим числом не меншим за 2.")

        self.method = method
        self.n_bins = int(n_bins)
        self.thresholds_: tuple[NDArray[np.float64], ...] | None = None
        self.n_features_in_: int | None = None
        self.Z_train_: NDArray[np.str_] | None = None

    def fit(
        self,
        B_hat_train: ArrayLike,
        y_train: ArrayLike | None = None,
        *,
        output_dir: str | Path | None = None,
    ) -> Discretizer:
        """Оцінити пороги лише за навчальними ознаками та, для entropy, мітками.

        Квантильний метод ділить кожну ознаку за однаковими квантилями.
        Ентропійний метод потребує ``y_train`` — прогнозів базового
        класифікатора для тих самих навчальних прикладів — і відбирає межі за
        приростом інформації з критерієм зупинки MDL Файяд-Ірані. Якщо
        передано ``output_dir``, пороги записуються у ``thresholds.json``.
        """
        self.thresholds_ = None
        self.n_features_in_ = None
        self.Z_train_ = None
        features = self._as_matrix(B_hat_train, "B_hat_train")
        if features.shape[1] == 0:
            raise ValueError("B_hat_train має містити принаймні одну ознаку.")

        targets: NDArray[np.int64] | None = None
        if self.method == "entropy":
            if y_train is None:
                raise ValueError(
                    "Для entropy потрібно передати y_train — прогнози "
                    "базового класифікатора для навчальних прикладів."
                )
            targets = self._encode_targets(y_train, features.shape[0])
        elif y_train is not None:
            raise ValueError("y_train використовується лише методом entropy.")

        thresholds: list[NDArray[np.float64]] = []
        for feature_index in range(features.shape[1]):
            feature = features[:, feature_index]
            if self.method == "quantile":
                cuts = self._quantile_thresholds(feature)
            else:
                if targets is None:
                    raise RuntimeError("Не вдалося підготувати мітки для entropy.")
                cuts = self._entropy_thresholds(feature, targets)
            thresholds.append(cuts)

        if output_dir is not None:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "thresholds.json").write_text(
                json.dumps(
                    {"thresholds": [cuts.tolist() for cuts in thresholds]},
                    indent=2,
                ),
                encoding="utf-8",
            )

        self.thresholds_ = tuple(thresholds)
        self.n_features_in_ = features.shape[1]
        labels = (
            ("low", "mid", "high")
            if self.n_bins == 3
            else tuple(f"bin_{index}" for index in range(self.n_bins))
        )
        self.Z_train_ = np.asarray(labels, dtype=str)[self.transform(features)]
        return self

    def transform(self, B_hat: ArrayLike) -> NDArray[np.int64]:
        """Замінити значення ознак індексами інтервалів від 0 до n_bins-1."""
        if self.thresholds_ is None or self.n_features_in_ is None:
            raise RuntimeError("Спочатку потрібно навчити пороги методом fit.")

        features = self._as_matrix(B_hat, "B_hat")
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"B_hat має містити {self.n_features_in_} ознак, "
                f"отримано {features.shape[1]}."
            )

        discretized = np.empty(features.shape, dtype=np.int64)
        for feature_index, cuts in enumerate(self.thresholds_):
            # side="right" відносить значення, рівне порогу, до наступного інтервалу:
            # b < t — нижній інтервал, t <= b — наступний.
            discretized[:, feature_index] = np.searchsorted(
                cuts,
                features[:, feature_index],
                side="right",
            )
        return discretized

    # def fit_transform(
    #     self,
    #     B_hat_train: ArrayLike,
    #     y_train: ArrayLike | None = None,
    # ) -> NDArray[np.int64]:
    #     """Навчити пороги на навчальній частині та повернути її категорії."""
    #     return self.fit(B_hat_train, y_train).transform(B_hat_train)

    def _quantile_thresholds(
        self,
        feature: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        # Рівномірні квантили дають однакову верхню межу кількості інтервалів
        # для всіх ознак. Повторні квантилі та межі на краях діапазону не
        # створюють порожніх інтервалів; крайній квантиль переносимо в проміжок
        # між двома найбільшими спостереженими значеннями, якщо це можливо.
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        unique_values = np.unique(feature)
        if unique_values.size < 2:
            return np.empty(0, dtype=np.float64)

        cuts = np.unique(np.quantile(feature, quantiles))
        cuts = cuts[cuts > unique_values[0]]
        cuts[cuts >= unique_values[-1]] = (
            unique_values[-2] / 2.0 + unique_values[-1] / 2.0
        )
        return np.unique(cuts)

    def _entropy_thresholds(
        self,
        feature: NDArray[np.float64],
        targets: NDArray[np.int64],
    ) -> NDArray[np.float64]:
        # Сортування дає змогу перевіряти лише точки між різними значеннями
        # ознаки; межа всередині однакових значень не розділяла б дані коректно.
        order = np.argsort(feature, kind="mergesort")
        sorted_feature = feature[order]
        sorted_targets = targets[order]
        segments = [(0, feature.size)]
        cuts: list[float] = []

        # Кожен прийнятий поділ збільшує число сегментів на одиницю. На кожному
        # кроці обираємо допустимий поділ із найбільшим приростом ентропії,
        # доки не буде досягнуто ліміту інтервалів або MDL не відхилить усі поділи.
        while len(segments) < self.n_bins:
            best_split: tuple[int, int, int, float, float] | None = None
            for segment_index, (start, end) in enumerate(segments):
                candidate = self._best_mdl_split(
                    sorted_feature,
                    sorted_targets,
                    start,
                    end,
                )
                if candidate is None:
                    continue
                split_index, threshold, gain = candidate
                if best_split is None or gain > best_split[4]:
                    best_split = (
                        segment_index,
                        split_index,
                        start,
                        threshold,
                        gain,
                    )

            if best_split is None:
                break

            segment_index, split_index, start, threshold, _ = best_split
            _, end = segments.pop(segment_index)
            segments.extend(((start, split_index), (split_index, end)))
            cuts.append(threshold)

        return np.asarray(sorted(cuts), dtype=np.float64)

    @staticmethod
    def _best_mdl_split(
        feature: NDArray[np.float64],
        targets: NDArray[np.int64],
        start: int,
        end: int,
    ) -> tuple[int, float, float] | None:
        """Повернути найкращий допустимий поділ сегмента за MDL Файяд-Ірані.

        Поділ приймається лише коли приріст інформації більший за
        ``(log2(N-1) + delta) / N``. Цей штраф за складність моделі є
        критерієм зупинки: слабкі поділи не додаються, навіть якщо доступні
        невикористані інтервали.
        """
        count = end - start
        if count < 2:
            return None

        values = feature[start:end]
        labels = targets[start:end]
        changes = np.flatnonzero(
            (values[:-1] < values[1:]) & (labels[:-1] != labels[1:])
        ) + 1
        if changes.size == 0:
            return None

        parent_counts = np.bincount(labels)
        parent_entropy = Discretizer._entropy(parent_counts)
        class_count = int(np.count_nonzero(parent_counts))
        best_gain = float("-inf")
        best_index = -1
        best_threshold = 0.0

        for local_index in changes:
            left_labels = labels[:local_index]
            right_labels = labels[local_index:]
            left_counts = np.bincount(left_labels, minlength=parent_counts.size)
            right_counts = np.bincount(right_labels, minlength=parent_counts.size)
            left_size = int(local_index)
            right_size = count - left_size
            gain = parent_entropy - (
                left_size / count * Discretizer._entropy(left_counts)
                + right_size / count * Discretizer._entropy(right_counts)
            )
            if gain <= best_gain:
                continue

            left_class_count = int(np.count_nonzero(left_counts))
            right_class_count = int(np.count_nonzero(right_counts))
            delta = (
                np.log2(3**class_count - 2)
                - (
                    class_count * parent_entropy
                    - left_class_count * Discretizer._entropy(left_counts)
                    - right_class_count * Discretizer._entropy(right_counts)
                )
            )
            minimum_gain = (np.log2(count - 1) + delta) / count
            if gain > minimum_gain:
                left_value = float(values[local_index - 1])
                right_value = float(values[local_index])
                threshold = left_value / 2.0 + right_value / 2.0
                # Для сусідніх float значень середина може округлитися до
                # лівого значення; права межа все ще розділяє дві групи.
                if threshold <= left_value:
                    threshold = right_value
                best_gain = gain
                best_index = start + int(local_index)
                best_threshold = threshold

        if best_index < 0:
            return None
        return best_index, best_threshold, best_gain

    @staticmethod
    def _entropy(class_counts: NDArray[np.int64]) -> float:
        """Обчислити Shannon entropy у бітах, ігноруючи порожні класи."""
        probabilities = class_counts[class_counts > 0] / class_counts.sum()
        return float(-np.sum(probabilities * np.log2(probabilities)))

    @staticmethod
    def _encode_targets(
        values: ArrayLike,
        expected_size: int,
    ) -> NDArray[np.int64]:
        targets = np.asarray(values)
        if targets.ndim != 1 or targets.size != expected_size:
            raise ValueError(
                "y_train має бути вектором з одним прогнозом на кожен рядок "
                "B_hat_train."
            )
        if targets.dtype.kind in "iufc" and not np.isfinite(targets).all():
            raise ValueError("y_train не має містити NaN або нескінченні значення.")
        if targets.dtype.kind == "O" and any(
            value is None or (isinstance(value, float) and np.isnan(value))
            for value in targets
        ):
            raise ValueError("y_train не має містити пропущені значення.")
        _, encoded = np.unique(targets, return_inverse=True)
        return encoded.astype(np.int64, copy=False)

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