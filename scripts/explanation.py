"""Інференс ResNet18 AwA2 та відмова від ненадійного правила-пояснення."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import tempfile
from typing import Any, Hashable, Sequence

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from scripts.classifier import Classifier


ROOT = Path(__file__).resolve().parents[1]
CATEGORY_LABELS = {"low": "низький", "mid": "середній", "high": "високий"}
MAX_IMAGE_PIXELS = 20_000_000


def condition_parts(condition: Any) -> tuple[int, Any]:
    if isinstance(condition, dict):
        feature_index = condition.get("feature_index")
        if feature_index is None:
            feature_index = condition.get("selected_attribute_index")
        category = condition.get("category")
        if (
            isinstance(feature_index, bool)
            or not isinstance(feature_index, int)
            or category is None
        ):
            raise ValueError("Умова правила має некоректний формат.")
        return feature_index, category
    
    return condition[0], condition[1]


class InvalidImageError(ValueError):
    """Завантажений файл не є зображенням, яке можна безпечно обробити."""


@dataclass(frozen=True)
class ExplanationAssets:
    classifier: Classifier
    transition: np.ndarray
    selected_indices: np.ndarray
    attribute_names: tuple[str, ...]
    thresholds: tuple[np.ndarray, ...]
    rules: tuple[dict[str, Any], ...]
    rule_metrics: tuple[dict[str, float], ...]


def calculate_rule_metrics(
    rules: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    categories: np.ndarray,
    predictions: np.ndarray,
) -> tuple[dict[str, float], ...]:
    """Оцінити покриття й узгодженість кожного правила з прогнозами моделі."""
    categories = np.asarray(categories)
    predictions = np.asarray(predictions)
    if categories.ndim != 2 or not categories.shape[0] or not categories.shape[1]:
        raise ValueError("Категорії перевірки мають бути непорожньою матрицею.")
    if predictions.ndim != 1 or predictions.size != categories.shape[0]:
        raise ValueError("Для кожного рядка категорій має бути один прогноз.")

    active = np.ones((len(rules), categories.shape[0]), dtype=bool)
    for rule_index, rule in enumerate(rules):
        for condition in rule["conditions"]:
            feature_index, value = condition_parts(condition)
            if not 0 <= feature_index < categories.shape[1]:
                raise ValueError("Індекс атрибута у правилі виходить за межі матриці.")
            active[rule_index] &= categories[:, feature_index] == value

    decisions = tuple(rule["decision"] for rule in rules)
    non_conflicting = np.zeros_like(active)
    for sample_index in range(categories.shape[0]):
        active_indices = np.flatnonzero(active[:, sample_index]).tolist()
        for rule_index in non_conflicting_active_rules(
            decisions,
            active_indices,
        ):
            non_conflicting[rule_index, sample_index] = True

    metrics = []
    for rule_index, rule in enumerate(rules):
        support = non_conflicting[rule_index]
        support_count = int(np.count_nonzero(support))
        consistency = (
            float(np.count_nonzero(predictions[support] == rule["decision"]))
            / support_count
            if support_count
            else 0.0
        )
        metrics.append(
            {
                "coverage": support_count / categories.shape[0],
                "consistency": consistency,
            }
        )
    return tuple(metrics)


def non_conflicting_active_rules(
    decisions: Sequence[Hashable],
    active_indices: Sequence[int],
) -> tuple[int, ...]:
    """Return active rules when their decisions do not conflict."""
    if not active_indices:
        return ()
    if len({decisions[index] for index in active_indices}) > 1:
        return ()
    return tuple(active_indices)


def choose_active_rule(
    rules: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    active_indices: list[int],
    rule_metrics: tuple[dict[str, float], ...],
) -> tuple[int | None, str | None]:
    """Вибрати правило або відмовитися за наявності близького конфлікту."""
    if not active_indices:
        return None, "Жодне правило не активувалося для цього зображення."

    priorities = tuple(len(rule["conditions"]) for rule in rules)
    decisions = tuple(rule["decision"] for rule in rules)
    for offset, first_index in enumerate(active_indices):
        for second_index in active_indices[offset + 1 :]:
            if (
                decisions[first_index] != decisions[second_index]
                and abs(priorities[first_index] - priorities[second_index]) <= 1
            ):
                return None, (
                    "Активні правила з різними рішеннями мають близькі пріоритети."
                )

    selected_index = min(
        active_indices,
        key=lambda index: (
            priorities[index],
            -rule_metrics[index]["consistency"],
            -rule_metrics[index]["coverage"],
            index,
        ),
    )
    return selected_index, None


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _discretize(values: np.ndarray, thresholds: tuple[np.ndarray, ...]) -> np.ndarray:
    categories = np.empty(values.shape, dtype=object)
    labels = np.asarray(("low", "mid", "high"), dtype=object)
    for index, cuts in enumerate(thresholds):
        categories[:, index] = labels[np.searchsorted(cuts, values[:, index], side="right")]
    return categories


def _validation_predictions(classifier: Classifier, features: np.ndarray) -> np.ndarray:
    if classifier.model is None:
        raise RuntimeError("Не завантажено модель класифікатора.")
    output_layer = classifier.model.get_submodule("fc")
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(features), 256):
            batch = torch.as_tensor(
                features[start : start + 256],
                dtype=torch.float32,
                device=classifier.device,
            )
            predictions.append(output_layer(batch).argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


@lru_cache(maxsize=1)
def _load_assets(artifact_path: str) -> ExplanationAssets:
    experiment_dir = Path(artifact_path)
    model_dir = experiment_dir.parent

    if not experiment_dir.is_dir():
        raise RuntimeError(f"Не знайдено каталог експерименту: {experiment_dir}")

    classifier = Classifier.load_configuration(model_dir / "model_config.json")
    with np.load(model_dir / "transition.npz") as archive:
        transition = archive["transition_matrix"]

    registry = _load_json(experiment_dir / "selection.json")
    rating = registry.get("rating")
    selected_indices_payload = registry.get("S_K")
    if not isinstance(rating, list) or not isinstance(selected_indices_payload, list):
        raise RuntimeError("Файл selection.json має некоректний формат.")

    selected_set = set()
    selected_indices_list = []
    attribute_names_list = []
    for entry in rating:
        attribute_index = entry.get("attribute_index")
        attribute_name = entry.get("name")
        if (
            isinstance(attribute_index, bool)
            or not isinstance(attribute_index, int)
            or attribute_index < 0
            or not isinstance(attribute_name, str)
            or not attribute_name.strip()
        ):
            raise RuntimeError("Рейтинг атрибутів у selection.json некоректний.")
        if attribute_index in selected_indices_payload:
            if attribute_index in selected_set:
                raise RuntimeError("У вибірці атрибутів є дублікати.")
            selected_set.add(attribute_index)
            selected_indices_list.append(attribute_index)
            attribute_names_list.append(attribute_name)

    if len(selected_indices_list) != len(selected_indices_payload):
        raise RuntimeError("S_K не повністю описано у рейтингу атрибутів.")

    selected_indices = np.asarray(selected_indices_list, dtype=np.int64)
    attribute_names = tuple(attribute_names_list)
    thresholds_data = _load_json(experiment_dir / "thresholds.json").get("thresholds")
    if not isinstance(thresholds_data, list):
        raise RuntimeError("Файл thresholds.json має некоректний формат.")
    thresholds = tuple(np.asarray(values, dtype=np.float64) for values in thresholds_data)
    if len(thresholds) != len(selected_indices):
        raise RuntimeError("Кількість порогів не відповідає K відібраних атрибутів.")

    rules_payload = _load_json(experiment_dir / "rules.json")
    rules_data = rules_payload.get("rules")
    if not isinstance(rules_data, list):
        raise RuntimeError("Файл rules.json має некоректний формат.")
    rules = tuple(rules_data)

    with np.load(model_dir / "latent_val.npz") as archive:
        validation_features = archive["latent_vectors"]
    if classifier.model is None:
        raise RuntimeError("Не завантажено модель класифікатора.")
    validation_semantics = (
        validation_features @ transition
    )[:, selected_indices]
    validation_categories = _discretize(validation_semantics, thresholds)
    class_names = np.asarray(classifier.config["classifier_classes"])
    validation_predictions = class_names[
        _validation_predictions(classifier, validation_features)
    ]
    metrics = calculate_rule_metrics(
        rules, validation_categories, validation_predictions
    )
    return ExplanationAssets(
        classifier=classifier,
        transition=transition,
        selected_indices=selected_indices,
        attribute_names=attribute_names,
        thresholds=thresholds,
        rules=rules,
        rule_metrics=metrics,
    )


def _validate_image(image_data: bytes) -> str:
    try:
        with Image.open(BytesIO(image_data)) as image:
            image_format = image.format
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InvalidImageError("Зображення має надто велику роздільність.")
            image.verify()
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidImageError(
            "Не вдалося прочитати зображення. Завантажте коректний файл PNG або JPEG."
        ) from error
    if image_format not in {"JPEG", "PNG"}:
        raise InvalidImageError("Підтримуються лише зображення у форматі PNG або JPEG.")
    return ".jpg" if image_format == "JPEG" else ".png"


def get_explanation(
    image_data: bytes,
    artifact_path: str | Path,
) -> dict[str, Any]:
    """Класифікувати зображення за артефактами обраного експерименту."""
    suffix = _validate_image(image_data)
    assets = _load_assets(str(Path(artifact_path).resolve()))
    with tempfile.TemporaryDirectory() as temporary_directory:
        image_path = Path(temporary_directory) / f"uploaded{suffix}"
        image_path.write_bytes(image_data)
        latent = assets.classifier.extract_features(image_path)

    classifier = assets.classifier
    if classifier.model is None:
        raise RuntimeError("Не завантажено модель класифікатора.")
    with torch.inference_mode():
        logits = classifier.model.get_submodule("fc")(latent)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    class_index = int(probabilities.argmax())
    class_names = classifier.config["classifier_classes"]

    semantic_values = (
        latent[0].cpu().numpy() @ assets.transition
    )[assets.selected_indices]
    category_row = _discretize(semantic_values.reshape(1, -1), assets.thresholds)[0]
    active_indices = [
        index
        for index, rule in enumerate(assets.rules)
        if all(
            category_row[feature_index] == value
            for feature_index, value in (
                condition_parts(condition) for condition in rule["conditions"]
            )
        )
    ]
    rule_index, abstention_reason = choose_active_rule(
        assets.rules, active_indices, assets.rule_metrics
    )

    attribute_order = np.argsort(semantic_values)[::-1][:5]
    attributes = [
        {
            "name": assets.attribute_names[index],
            "score": float(np.clip(semantic_values[index], 0.0, 1.0)),
        }
        for index in attribute_order
    ]
    rule_result = None
    if rule_index is not None:
        rule = assets.rules[rule_index]
        rule_result = {
            "decision": rule["decision"],
            "conditions": [
                {
                    "attribute": (
                        condition["attribute_name"]
                        if isinstance(condition, dict)
                        and isinstance(condition.get("attribute_name"), str)
                        else assets.attribute_names[
                            assets.selected_indices[
                                condition_parts(condition)[0]
                            ]
                        ]
                    ),
                    "category": CATEGORY_LABELS[condition_parts(condition)[1]],
                }
                for condition in rule["conditions"]
            ],
            **assets.rule_metrics[rule_index],
        }

    return {
        "class_label": class_names[class_index],
        "probability": float(probabilities[class_index]),
        "attributes": attributes,
        "rule": rule_result,
        "abstention_reason": abstention_reason,
    }