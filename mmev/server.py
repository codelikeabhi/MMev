"""Loopback HTTP interface for a single resident model."""

from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .schema import DecisionRequest, Result


def create_app(model) -> FastAPI:
    app = FastAPI(title="MMev")
    lock = Lock()
    assets = Path(__file__).with_name("playground")

    @app.get("/", include_in_schema=False)
    def playground():
        return FileResponse(
            assets / "index.html",
            headers={
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; "
                "media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
            },
        )

    app.mount("/fonts", StaticFiles(directory=assets / "fonts"))

    @app.get("/mark.svg", include_in_schema=False)
    def mark():
        return FileResponse(assets / "mark.svg", media_type="image/svg+xml")

    @app.get("/style.css", include_in_schema=False)
    def style():
        return FileResponse(assets / "style.css", media_type="text/css")

    @app.get("/icons.js", include_in_schema=False)
    def icons():
        return FileResponse(assets / "icons.js", media_type="text/javascript")

    @app.get("/app.js", include_in_schema=False)
    def javascript():
        return FileResponse(assets / "app.js", media_type="text/javascript")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # Do not echo private inputs or base64 attachments in error responses.
        errors = [{"loc": e["loc"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @app.get("/health")
    def health():
        return {"status": "ready"}

    @app.get("/v1/models")
    def models():
        return {"data": [model.info()]}

    @app.post("/v1/systemone")
    @app.post("/v1beta/decisions")
    @app.post("/v1/decisions")
    def decide(request: DecisionRequest) -> Result:
        try:
            with lock:
                return model.predict(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app
