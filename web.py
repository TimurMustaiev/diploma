from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from scripts.explanation import InvalidImageError, get_explanation


app = FastAPI()
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))
MAX_UPLOAD_SIZE = 10 * 1024 * 1024


def render_page(
    request: Request,
    *,
    result: dict | None = None,
    error: str | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"result": result, "error": error},
        status_code=status_code,
    )


@app.get("/", response_class=HTMLResponse)
def main(request: Request) -> HTMLResponse:
    return render_page(request)


@app.post("/", response_class=HTMLResponse)
async def classify(
    request: Request,
    image: UploadFile | None = File(default=None),
) -> HTMLResponse:
    if image is None:
        return render_page(
            request,
            error="Оберіть зображення для аналізу.",
            status_code=400,
        )

    image_data = await image.read(MAX_UPLOAD_SIZE + 1)
    await image.close()
    if not image_data:
        return render_page(request, error="Файл порожній.", status_code=400)
    if len(image_data) > MAX_UPLOAD_SIZE:
        return render_page(
            request,
            error="Розмір зображення не має перевищувати 10 МБ.",
            status_code=413,
        )

    try:
        result = get_explanation(image_data)
    except InvalidImageError as error:
        return render_page(request, error=str(error), status_code=400)
    return render_page(request, result=result)
