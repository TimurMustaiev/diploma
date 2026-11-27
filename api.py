from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from database.connection import get_db
from database.models import Experiment


router = APIRouter()


@router.get("/api/experiments", name="research_experiments")
async def research_experiments(
    dataset_id: int = Query(gt=0),
    classifier_model_id: int = Query(gt=0),
    db: AsyncSession = Depends(get_db),
) -> list[dict[str, int | str]]:
    experiments = await db.execute(
        select(Experiment.id, Experiment.started_at)
        .where(
            Experiment.dataset_id == dataset_id,
            Experiment.classifier_model_id == classifier_model_id,
        )
        .order_by(Experiment.started_at.desc(), Experiment.id.desc())
    )
    return [
        {
            "id": experiment_id,
            "label": f"{started_at:%Y-%m-%d %H:%M}",
        }
        for experiment_id, started_at in experiments
    ]
