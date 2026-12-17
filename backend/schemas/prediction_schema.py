from pydantic import BaseModel, Field
from typing import Optional, Literal

class PredictionResponse(BaseModel):
    status: Literal["success"] = "success"
    predicted_class: Literal["NORMAL", "PNEUMONIA"]
    pneumonia_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Probability of pneumonia"
    )

    normal_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Probability of normal classification"
    )
    architecture: str
    visualization_url: Optional[str] = None

class ErrorResponse(BaseModel):
    status: Literal["error"] = "error"
    message: str
    detail: Optional[str] = None
