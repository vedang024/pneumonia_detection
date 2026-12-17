from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

from backend.services.prediction_service import PredictionService
from backend.schemas.prediction_schema import (
    PredictionResponse,
    ErrorResponse
)
from PIL import Image, UnidentifiedImageError
from io import BytesIO

import os
import uuid
from pathlib import Path

MAX_FILE_SIZE = 10 * 1024 * 1024

router = APIRouter(
    prefix="/api",
    tags=["Prediction"]
)

# One service instance shared by requests handled by this process
prediction_service = PredictionService()

UPLOAD_DIR = Path("artifacts/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    }
)
async def predict(
    file: UploadFile = File(...),
    architecture: str = Form(...)
):

    # Validate architecture
    if architecture.lower().strip() not in (
        prediction_service.SUPPORTED_ARCHITECTURES
    ):
        raise HTTPException(
            status_code=400,
            detail="Unsupported architecture"
        )

    # Validate file extension
    allowed_extensions = {".jpg", ".jpeg", ".png"}

    file_extension = Path(file.filename or "").suffix.lower()

    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG and PNG images are supported"
        )

    # Save uploaded image using a unique filename
    image_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{file_extension}"

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Image size exceeds the 10 MB limit"
            )

        # Verify that the uploaded content is actually an image
        try:
            image = Image.open(BytesIO(contents))
            image.verify()

        except (UnidentifiedImageError, OSError):
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is not a valid image"
            )

        # Save only after validation
        image_path.write_bytes(contents)

        result = prediction_service.predict(image_path=str(image_path),architecture=architecture)

        result["architecture"] = architecture.lower().strip()

        # Convert the saved visualization path into an API URL
        visualization_path = result.get("visualization_path")

        if visualization_path:
            visualization_file = Path(visualization_path).resolve()
            visualization_dir = UPLOAD_DIR.parent / "explainability" / "predictions"
            visualization_dir = visualization_dir.resolve()

            # Ensure the file belongs to the permitted visualization directory
            try:
                visualization_file.relative_to(visualization_dir)
            except ValueError:
                raise HTTPException(
                    status_code=500,
                    detail="Invalid visualization path"
                )

            if not visualization_file.is_file():
                raise HTTPException(
                    status_code=500,
                    detail="Generated visualization file was not found"
                )

            result["visualization_url"] = (
                f"/static/{visualization_file.name}"
            )

        return result

    except HTTPException:
        raise

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="The selected model checkpoint is unavailable"
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception:
        from src.logger import logging

        logging.exception("Prediction API failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed"
        )

    finally:
        if image_path.exists():
            image_path.unlink(missing_ok=True)

        await file.close()
