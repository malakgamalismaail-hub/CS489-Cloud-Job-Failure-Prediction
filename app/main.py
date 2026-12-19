"""CS489 prediction API and dashboard."""
import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator
from starlette.concurrency import run_in_threadpool

from app.inference import Inference, ROOT

logger = logging.getLogger("uvicorn.error")


class Workload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    requested_cpu: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    requested_ram: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    priority: Annotated[StrictInt, Field(ge=-(2**63), le=2**63 - 1)]
    scheduling_class: Literal[0, 1, 2, 3]

    @field_validator("scheduling_class", mode="before")
    @classmethod
    def integer_class(cls, value):
        if type(value) is not int:
            raise ValueError("Scheduling class must be an integer")
        return value


@asynccontextmanager
async def lifespan(app):
    app.state.inference = None
    try:
        app.state.inference = await run_in_threadpool(Inference.load)
        logger.info("Verified frozen model release loaded")
    except Exception:
        logger.exception("Model initialization failed; inference unavailable")
    yield
    app.state.inference = None


app = FastAPI(title="CS489 Cloud Failure Prediction", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "app/static"), name="static")
app.mount("/figures", StaticFiles(directory=ROOT / "results/figures"), name="figures")
templates = Jinja2Templates(directory=ROOT / "app/templates")


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    # Avoid echoing raw inputs, which may contain NaN or Infinity.
    return JSONResponse(status_code=422, content={"detail": "Invalid workload features",
                        "errors": [{"field": list(e["loc"]), "message": e["msg"]} for e in exc.errors()]})


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    metrics = json.loads((ROOT / "results/metrics.json").read_text())
    return templates.TemplateResponse(request=request, name="index.html", context={"metrics": metrics})


@app.get("/live")
def live():
    return {"status": "alive"}


@app.get("/health")
def health(request: Request):
    ready = getattr(request.app.state, "inference", None) is not None
    return JSONResponse(status_code=200 if ready else 503,
                        content={"status": "ready" if ready else "unavailable",
                                 "models_loaded": ready})


def service(request):
    inference = getattr(request.app.state, "inference", None)
    if inference is None:
        raise HTTPException(503, "Verified model artifacts unavailable")
    return inference


@app.post("/predict")
def predict(workload: Workload, request: Request):
    inference = service(request)
    try:
        return inference.predict(workload.model_dump())
    except Exception:
        logger.exception("Inference failed")
        raise HTTPException(500, "Model inference failed")


@app.post("/explain")
def explain(workload: Workload, request: Request):
    inference = service(request)
    try:
        return {"model": "proposed", "unit": "log-odds", "contributions": inference.explain(workload.model_dump())}
    except Exception:
        logger.exception("SHAP calculation failed")
        raise HTTPException(500, "Explanation unavailable")
