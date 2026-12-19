"""Loopback HTTP interface for a single resident model."""

import io
import wave
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .comparison import FileComparison, compare_files
from .media import FORMATS, SAMPLE_RATE, TEXT_FORMATS, decode
from .ordering import rotations
from .schema import Choice, DecisionRequest, Media, Result


def create_app(model, *, loader=None) -> FastAPI:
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
    app.mount("/samples", StaticFiles(directory=assets / "samples"))

    @app.get("/mark.svg", include_in_schema=False)
    def mark():
        return FileResponse(assets / "mark.svg", media_type="image/svg+xml")

    @app.get("/style.css", include_in_schema=False)
    def style():
        return FileResponse(assets / "style.css", media_type="text/css")

    @app.get("/workspace.css", include_in_schema=False)
    def workspace_style():
        return FileResponse(assets / "workspace.css", media_type="text/css")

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

    @app.get("/v1/formats")
    def formats():
        return {ext: (kind, mime) for ext, (kind, mime, _) in FORMATS.items()} | {
            ext: ("text", "text/plain") for ext in sorted(TEXT_FORMATS)
        }

    @app.post("/v1/preview", include_in_schema=False)
    def preview(block: Media, page: int = 1):
        """Render the decoded pages, frames or waveform without calling the model."""
        import numpy as np
        from PIL import Image

        try:
            parts = decode([block])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        frames = [p for p in parts if isinstance(p, Image.Image)]
        out = io.BytesIO()
        headers = {"Cache-Control": "no-store"}
        if frames and 1 <= page <= len(frames):
            frames[page - 1].save(out, format="PNG")
            headers["X-Frames"] = str(len(frames))
            return Response(out.getvalue(), media_type="image/png", headers=headers)
        if not frames and page == 1 and isinstance(parts[0], np.ndarray):
            with wave.open(out, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(SAMPLE_RATE)
                wav.writeframes((np.clip(parts[0], -1, 1) * 32767).astype("<i2").tobytes())
            return Response(out.getvalue(), media_type="audio/wav", headers=headers)
        raise HTTPException(status_code=422, detail="Invalid preview page")

    @app.get("/v1/models")
    def models(include_question: bool = False):
        if model is None:
            return {"data": [], "can_load": loader is not None}
        info = model.info()
        if include_question and info.get("backend") == "ridge":
            info["question"] = model.question.model_dump()
        return {"data": [info]}

    if loader is not None:

        @app.post("/v1/load", include_in_schema=False)
        def load(request: Request):
            nonlocal model
            # A cross-site form must not be able to initiate a model download.
            if request.headers.get("X-MMev-Load") != "local":
                raise HTTPException(
                    status_code=403, detail="Use the local playground to load Gemma"
                )
            with lock:
                if model is None:
                    try:
                        model = loader()
                    except (OSError, RuntimeError, ValueError) as exc:
                        raise HTTPException(
                            status_code=503,
                            detail="Cannot load Gemma. Check the checkpoint, available memory and offline settings.",
                        ) from exc
                return models()

    @app.post("/v1/compare")
    def compare(request: DecisionRequest) -> FileComparison:
        if model is None:
            raise HTTPException(status_code=503, detail="Load the local model first")
        try:
            with lock:
                return compare_files(model, request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/systemone")
    @app.post("/v1beta/decisions")
    @app.post("/v1/decisions")
    def decide(request: DecisionRequest, rotate: str | None = None) -> Result:
        if model is None:
            raise HTTPException(status_code=503, detail="Load the local model first")
        try:
            if rotate is not None:
                question = request.questions.get(rotate)
                if not isinstance(question, Choice):
                    raise ValueError("Only a choice question can be rotated")
                if model.backend not in ("gemma", "transformers") or model.balance_choices:
                    raise ValueError("Use an unbalanced, letter-based model to rotate options")
                # Rotate after validation, which sorts choice keys. Keep score levels ordered.
                view = next(q for i, q in enumerate(rotations(question)) if i == 1)
                request = request.model_copy(
                    update={"questions": {**request.questions, rotate: view}}
                )
            with lock:
                return model.predict(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app
