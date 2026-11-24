import os

from pathlib import Path
from fastapi import (
    Depends,
    FastAPI,
    File,
    Request,
    UploadFile
)
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from scripts.explanation import InvalidImageError, get_explanation
from database.connection import get_db
from database.models import Experiment, ClassificatorModel, Dataset


app = FastAPI()
app.add_middleware(
    SessionMiddleware,
    secret_key=os.environ["SECRET_KEY"],
)
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))
MAX_UPLOAD_SIZE = 10 * 1024 * 1024


@app.get("/", response_class=HTMLResponse, name="main")
async def main(request: Request, db: AsyncSession = Depends(get_db)) -> HTMLResponse:
    error = request.session.pop("error", None)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"error": error}
    )


@app.get("/research", response_class=HTMLResponse, name="research")
async def research(request: Request, db: AsyncSession = Depends(get_db)) -> HTMLResponse:
    experiments = await db.scalars(
        select(Experiment)
    )
    classifier_models = await db.scalars(
        select(ClassificatorModel)
    )
    datasets = await db.scalars(
        select(Dataset)
    )

    return templates.TemplateResponse(
        request=request,
        name="research.html",
        context={
            "experiments": experiments,
            "classifier_models": classifier_models,
            "datasets": datasets
        }
    )


@app.post("/", response_class=HTMLResponse, name="explain")
async def explain(
    request: Request,
    image: UploadFile | None = File(default=None),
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

    try:
        result = get_explanation(image_data)
    except InvalidImageError as error:
        request.session["error"] = "Неможливо обробити зображення."
        return RedirectResponse(request.url_for("main"), status_code=400)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"result": result, "error": error},
    )
