"""Loopback HTTP interface for a single resident model."""

from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .schema import DecisionRequest, Result


def create_app(model) -> FastAPI:
    app = FastAPI(title="MMev")
    lock = Lock()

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
