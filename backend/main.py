from fastapi import FastAPI
from backend.routes.architecture_routes import router as architecture_router
from backend.routes.prediction_routes import router as prediction_router
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from fastapi.exceptions import RequestValidationError

from backend.utils.exception_handler import (
    validation_exception_handler,
    general_exception_handler
)

app = FastAPI(
    title="Healthcare AI - Chest X-ray Pneumonia Detection",
    description=(
        "API for pneumonia classification from chest X-ray images "
        "using deep learning models."
    ),
    version="1.0.0"
)

VISUALIZATION_DIR = Path(
    "artifacts/explainability/predictions"
)

VISUALIZATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)

app.mount(
    "/static",
    StaticFiles(directory=str(VISUALIZATION_DIR)),
    name="static"
)

@app.get("/")
async def root():
    return {
        "message": "Healthcare AI Backend is running!",
        "status": "success"
    }

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "Healthcare AI Backend",
        "message": "API is operational"
    }

app.include_router(architecture_router)
app.include_router(prediction_router)

app.add_exception_handler(
    RequestValidationError,
    validation_exception_handler
)

app.add_exception_handler(
    Exception,
    general_exception_handler
)