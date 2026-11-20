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
CONFIG_DIR = ROOT / "model_configs" / "resnet18" / "AwA2"
CATEGORY_LABELS = {"low": "низький", "mid": "середній", "high": "високий"}
MAX_IMAGE_PIXELS = 20_000_000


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
        for feature_index, value in rule["conditions"]:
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
    """Вибрати найпріоритетніше активне правило, якщо немає конфлікту рішень."""
    if not active_indices:
        return None, "Жодне правило не активувалося для цього зображення."

    priorities = tuple(len(rule["conditions"]) for rule in rules)
    decisions = tuple(rule["decision"] for rule in rules)
    eligible_indices = non_conflicting_active_rules(
        decisions,
        active_indices,
    )
    if not eligible_indices:
        return None, "Жодне активне правило не є неконфліктним."

    highest_priority = max(priorities[index] for index in eligible_indices)
    highest_priority_rules = [
        index for index in eligible_indices if priorities[index] == highest_priority
    ]

    selected_index = max(
        highest_priority_rules,
        key=lambda index: (
            rule_metrics[index]["consistency"],
            rule_metrics[index]["coverage"],
            -index,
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
def _load_assets() -> ExplanationAssets:
    classifier = Classifier.load_configuration(CONFIG_DIR / "config.json")
    with np.load(CONFIG_DIR / "transition.npz") as archive:
        transition = archive["transition_matrix"]

    explainer_config = _load_json(CONFIG_DIR / "explainer_config.json")
    selected_indices = np.asarray(
        explainer_config["selected_attribute_indices"], dtype=np.int64
    )
    registry = _load_json(CONFIG_DIR / "attribute_registry.json")
    attribute_names = tuple(entry["name"] for entry in registry)
    thresholds_data = _load_json(CONFIG_DIR / "thresholds.json")["thresholds"]
    thresholds = tuple(np.asarray(values, dtype=np.float64) for values in thresholds_data)
    rules = tuple(_load_json(CONFIG_DIR / "rules.json")["rules"])

    with np.load(CONFIG_DIR / "latent_val.npz") as archive:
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


def get_explanation(image_data: bytes) -> dict[str, Any]:
    """Класифікувати зображення та повернути результат і активне правило AwA2."""
    suffix = _validate_image(image_data)
    assets = _load_assets()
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
        if all(category_row[feature] == value for feature, value in rule["conditions"])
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
                    "attribute": assets.attribute_names[index],
                    "category": CATEGORY_LABELS[value],
                }
                for index, value in rule["conditions"]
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