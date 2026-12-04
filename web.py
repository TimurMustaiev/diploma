import os
from pathlib import Path
from fastapi import (
    Depends,
    FastAPI,
    Form,
    File,
    Request,
    UploadFile
)
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from api import router as api_router
from database.connection import get_db
from database.models import Experiment, ClassifierModel, Dataset
from helpers import load_research_results, render_research_page
from scripts.explanation import InvalidImageError, get_explanation


app = FastAPI()
app.add_middleware(
    SessionMiddleware,
    secret_key=os.environ["SECRET_KEY"],
)
app.include_router(api_router)
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))
MAX_UPLOAD_SIZE = 10 * 1024 * 1024


@app.get("/", response_class=HTMLResponse, name="main")
async def main(request: Request, db: AsyncSession = Depends(get_db)) -> HTMLResponse:
    error = request.session.pop("error", None)
    classifier_models = (await db.scalars(select(ClassifierModel))).all()
    datasets = (await db.scalars(select(Dataset))).all()

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "classifier_models": classifier_models,
            "datasets": datasets,
            "error": error,
            "selected_ids": {},
        }
    )


@app.post("/", response_class=HTMLResponse, name="explain")
async def explain(
    request: Request,
    db: AsyncSession = Depends(get_db),
    image: UploadFile | None = File(default=None),
    dataset_id: int = Form(),
    classifier_model_id: int = Form(),
    experiment_id: int = Form(),
) -> HTMLResponse:
    if image is None:
        request.session["error"] = "Оберіть зображення для аналізу."
        return RedirectResponse(request.url_for("main"), status_code=400)

    image_data = await image.read(MAX_UPLOAD_SIZE + 1)
    await image.close()
    if not image_data:
        request.session["error"] = "Файл порожній."
        return RedirectResponse(request.url_for("main"), status_code=400)
    if len(image_data) > MAX_UPLOAD_SIZE:
        request.session["error"] = "Розмір зображення не має перевищувати 10 МБ."
        return RedirectResponse(request.url_for("main"), status_code=413)

    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        request.session["error"] = "Набір даних не знайдено."
        return RedirectResponse(request.url_for("main"), status_code=400)
    classifier_model = await db.get(ClassifierModel, classifier_model_id)
    if not classifier_model:
        request.session["error"] = "Модель не знайдена."
        return RedirectResponse(request.url_for("main"), status_code=400)
    experiment = await db.get(Experiment, experiment_id)
    if not experiment:
        request.session["error"] = "Експеримент не знайдено."
        return RedirectResponse(request.url_for("main"), status_code=400)
    if (
        experiment.dataset_id != dataset.id
        or experiment.classifier_model_id != classifier_model.id
    ):
        request.session["error"] = "Експеримент не відповідає обраному набору даних і моделі."
        return RedirectResponse(request.url_for("main"), status_code=400)

    try:
        result = get_explanation(image_data, experiment.artifact_path)
    except InvalidImageError:
        request.session["error"] = "Неможливо обробити зображення."
        return RedirectResponse(request.url_for("main"), status_code=303)
    classifier_models = (await db.scalars(select(ClassifierModel))).all()
    datasets = (await db.scalars(select(Dataset))).all()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "result": result,
            "error": None,
            "classifier_models": classifier_models,
            "datasets": datasets,
            "selected_ids": {
                "dataset_id": dataset_id,
                "classifier_model_id": classifier_model_id,
                "experiment_id": experiment_id,
            },
        },
    )


@app.get("/research", response_class=HTMLResponse, name="research")
async def research(request: Request, db: AsyncSession = Depends(get_db)) -> HTMLResponse:
    return await render_research_page(
        templates,
        request,
        db,
        error=request.session.pop("research_error", None),
    )


@app.post("/research", response_class=HTMLResponse, name="show_research_data")
async def show_research_data(
    request: Request,
    db: AsyncSession = Depends(get_db),
    dataset_id: int = Form(),
    classifier_model_id: int = Form(),
    experiment_id: int = Form(),
) -> HTMLResponse:
    selected_ids = {
        "dataset_id": dataset_id,
        "classifier_model_id": classifier_model_id,
        "experiment_id": experiment_id,
    }
    dataset = await db.get(Dataset, dataset_id)
    if not dataset:
        return await render_research_page(
            templates,
            request,
            db,
            error="Набір даних не знайдено.",
            selected_ids=selected_ids,
            status_code=400,
        )
    classifier_model = await db.get(ClassifierModel, classifier_model_id)
    if not classifier_model:
        return await render_research_page(
            templates,
            request,
            db,
            error="Модель не знайдена.",
            selected_ids=selected_ids,
            status_code=400,
        )
    experiment = await db.get(Experiment, experiment_id)
    if not experiment:
        return await render_research_page(
            templates,
            request,
            db,
            error="Експеримент не знайдено.",
            selected_ids=selected_ids,
            status_code=400,
        )

    if (
        experiment.dataset_id != dataset.id
        or experiment.classifier_model_id != classifier_model.id
    ):
        return await render_research_page(
            templates,
            request,
            db,
            error="Експеримент не відповідає обраному набору даних і моделі.",
            selected_ids=selected_ids,
            status_code=400,
        )

    try:
        research_data = load_research_results(experiment)
    except ValueError as error:
        return await render_research_page(
            templates,
            request,
            db,
            error=str(error),
            selected_ids=selected_ids,
            status_code=400,
        )
    return await render_research_page(
        templates,
        request,
        db,
        research_data=research_data,
        selected_ids=selected_ids,
    )