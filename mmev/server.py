"""Loopback HTTP interface for a single resident model."""

import io
import wave
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .comparison import FileComparison, compare_files
from .media import FORMATS, SAMPLE_RATE, TEXT_FORMATS, decode
from .model import MMev, available_devices
from .model_library import Change
from .ordering import rotations
from .schema import Choice, DecisionRequest, Media, Result


def create_app(model, *, loader=None, library=None) -> FastAPI:
    app = FastAPI(title="MMev")
    lock = Lock()
    assets = Path(__file__).with_name("playground")

    @app.get("/", include_in_schema=False)
    def playground():
        return FileResponse(
            assets / "index.html",
            headers={
                "Cache-Control": "no-cache",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; "
                "media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            },
        )

    app.mount("/fonts", StaticFiles(directory=assets / "fonts"))
    app.mount("/samples", StaticFiles(directory=assets / "samples"))

    def ui_asset(filename, media_type):
        # Modules, icons and CSS share unversioned URLs across local upgrades.
        return FileResponse(
            assets / filename, media_type=media_type, headers={"Cache-Control": "no-cache"}
        )

    @app.get("/mark.svg", include_in_schema=False)
    def mark():
        return ui_asset("mark.svg", "image/svg+xml")

    @app.get("/style.css", include_in_schema=False)
    def style():
        return ui_asset("style.css", "text/css")

    @app.get("/workspace.css", include_in_schema=False)
    def workspace_style():
        return ui_asset("workspace.css", "text/css")

    @app.get("/icons.js", include_in_schema=False)
    def icons():
        return ui_asset("icons.js", "text/javascript")

    @app.get("/models.js", include_in_schema=False)
    def model_controls():
        return ui_asset("models.js", "text/javascript")

    @app.get("/app.js", include_in_schema=False)
    def javascript():
        return ui_asset("app.js", "text/javascript")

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

    def current(generation=None):
        if library is not None:
            if generation and generation != library.generation:
                raise HTTPException(409, "Model changed in another tab. Open Models to reconnect.")
            return library.model
        return model

    def describe(include_question):
        engine = current()
        response = {"data": []}
        if include_question:
            response["devices"] = available_devices()
        if library is not None:
            response["workspace"] = True
            response["generation"] = library.generation
        if engine is None:
            response["can_load"] = loader is not None or library is not None
        else:
            info = engine.info()
            if include_question and isinstance(engine, MMev) and "document" in engine.modalities:
                response["pdf_calculations"] = True
            if include_question and info.get("backend") == "ridge":
                info["question"] = engine.question.model_dump()
            response["data"] = [info]
        return response

    @app.get("/v1/models")
    def models(include_question: bool = False):
        with lock:
            return describe(include_question)

    if library is not None:

        def authorize(request):
            origin = request.headers.get("origin")
            if (
                request.headers.get("X-MMev-Workspace") != "local"
                or request.url.hostname not in ("127.0.0.1", "localhost", "::1")
                or (origin and origin != f"{request.url.scheme}://{request.headers['host']}")
            ):
                raise HTTPException(403, "Open the local MMev playground to manage models.")

        def workspace_state():
            return {**describe(True), **library.describe()}

        @app.get("/v1/workspace", include_in_schema=False)
        def profiles(request: Request, response: Response):
            authorize(request)
            response.headers["Cache-Control"] = "no-store"
            with lock:
                return workspace_state()

        @app.post("/v1/workspace", include_in_schema=False)
        def switch(request: Request, change: Change):
            authorize(request)
            with lock:
                if change.generation != library.generation:
                    raise HTTPException(409, "The model list changed. Open Models again.")
                try:
                    library.change(change)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                except (OSError, RuntimeError) as exc:
                    raise HTTPException(422, "Cannot access this folder or save profiles.") from exc
                return workspace_state()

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
                return describe(False)

    @app.post("/v1/compare")
    def compare(
        request: DecisionRequest, x_mmev_generation: str | None = Header(None)
    ) -> FileComparison:
        try:
            with lock:
                engine = current(x_mmev_generation)
                if engine is None:
                    raise HTTPException(503, "Load a model first")
                return compare_files(engine, request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/systemone")
    @app.post("/v1beta/decisions")
    @app.post("/v1/decisions")
    def decide(
        request: DecisionRequest,
        rotate: str | None = None,
        compare_pdf_percentages: bool = False,
        x_mmev_generation: str | None = Header(None),
    ) -> Result:
        with lock:
            return run(current(x_mmev_generation), request, rotate, compare_pdf_percentages)

    def run(model, request, rotate, compare_pdf_percentages):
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
            if compare_pdf_percentages:
                if not isinstance(model, MMev):
                    raise ValueError("PDF calculations require a general MMev engine")
                return model.predict(request, compare_pdf_percentages=True)
            return model.predict(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app
