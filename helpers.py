import math
from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database.models import ClassifierModel, Dataset, Experiment
from scripts.explanation import CATEGORY_LABELS


def _finite_score(value: object, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"Некоректне значення компонента {field}.")
    return float(value)


def load_research_results(experiment: Experiment) -> dict[str, object]:
    epochs = experiment.parameters.get("epochs")
    learning_rate = experiment.parameters.get("learning_rate")
    selected_k = experiment.parameters.get("K")

    rating = experiment.selected_attributes.get("rating")
    components_data = experiment.selected_attributes.get("components")
    selected_indices = experiment.selected_attributes.get("S_K")
    rules = experiment.rules.get("rules")
    rules_before_count = experiment.final_metrics.get("rule_before_compression_count")
    if not isinstance(rating, list) or not isinstance(components_data, dict):
        raise ValueError("Рейтинг атрибутів або його компоненти відсутні.")
    if (
        isinstance(rules_before_count, bool)
        or not isinstance(rules_before_count, int)
        or rules_before_count < 0
    ):
        raise ValueError("Кількість правил до стиснення відсутня в метриках.")

    component_names = (
        "reconstruction_quality",
        "stability",
        "discriminativeness",
        "redundancy",
    )
    components: dict[str, list[object]] = {}
    for name in component_names:
        values = components_data.get(name)
        if not isinstance(values, list):
            raise ValueError(f"Компонент оцінки {name} відсутній.")
        components[name] = values

    ranked_attributes = []
    ranked_indices = set()
    for rank, entry in enumerate(rating, start=1):
        attribute_index = entry.get("attribute_index")
        if (
            isinstance(attribute_index, bool)
            or not isinstance(attribute_index, int)
            or attribute_index < 0
            or attribute_index in ranked_indices
        ):
            raise ValueError("Індекс атрибута в рейтингу некоректний.")
        ranked_indices.add(attribute_index)
        if any(
            attribute_index >= len(components[name])
            for name in component_names
        ):
            raise ValueError("Компоненти оцінки не відповідають рейтингу.")
        attribute_name = entry.get("name")
        if attribute_name is None:
            attribute_name = f"Атрибут №{attribute_index + 1}"

        ranked_attributes.append(
            {
                "rank": rank,
                "name": attribute_name,
                "score": _finite_score(entry.get("score"), "інтегральна оцінка"),
                **{
                    name: _finite_score(components[name][attribute_index], name)
                    for name in component_names
                },
            }
        )

    if not set(selected_indices).issubset(ranked_indices):
        raise ValueError("Список відібраних атрибутів містить невідомі індекси.")
    selected_indices_set = set(selected_indices)
    ordered_selected_indices = [
        entry["attribute_index"]
        for entry in rating
        if entry["attribute_index"] in selected_indices_set
    ]

    attribute_names: dict[int, str] = {}
    for entry in rating:
        attribute_index = entry["attribute_index"]
        entry_name = entry.get("name")
        if isinstance(entry_name, str) and entry_name.strip():
            attribute_names.setdefault(attribute_index, entry_name.strip())

    displayed_rules = []
    for rule in rules:
        decision = rule.get("decision")
        conditions = []
        for condition in rule["conditions"]:
            if isinstance(condition, dict):
                feature_index = condition.get("feature_index")
                if (
                    isinstance(feature_index, bool)
                    or not isinstance(feature_index, int)
                ):
                    feature_index = condition.get("selected_attribute_index")
                category = str(condition.get("category", ""))
                attribute_name = condition.get("attribute_name")
            else:
                feature_index = condition[0]
                category = str(condition[1])
                attribute_name = None
            if (
                isinstance(feature_index, bool)
                or not isinstance(feature_index, int)
                or not 0 <= feature_index < len(ordered_selected_indices)
            ):
                raise ValueError("Індекс ознаки в умові правила некоректний.")
            attribute_index = ordered_selected_indices[feature_index]
            conditions.append(
                {
                    "attribute": (
                        attribute_name.strip()
                        if isinstance(attribute_name, str) and attribute_name.strip()
                        else attribute_names.get(
                            attribute_index,
                            f"Атрибут №{attribute_index + 1}",
                        )
                    ),
                    "category": CATEGORY_LABELS.get(category, category),
                }
            )
        displayed_rules.append(
            {"conditions": conditions, "decision": str(decision)}
        )

    return {
        "parameters": {
            "epochs": epochs,
            "learning_rate": float(learning_rate),
            "K": selected_k,
        },
        "attributes": ranked_attributes,
        "rules_before_count": rules_before_count,
        "rules_after_count": len(displayed_rules),
        "rules": displayed_rules,
    }


async def render_research_page(
    templates: Jinja2Templates,
    request: Request,
    db: AsyncSession,
    *,
    error: str | None = None,
    research_data: dict[str, object] | None = None,
    selected_ids: dict[str, int] | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    classifier_models = (await db.scalars(select(ClassifierModel))).all()
    datasets = (await db.scalars(select(Dataset))).all()
    return templates.TemplateResponse(
        request=request,
        name="research.html",
        context={
            "classifier_models": classifier_models,
            "datasets": datasets,
            "error": error,
            "research_data": research_data,
            "selected_ids": selected_ids or {},
        },
        status_code=status_code,
    )