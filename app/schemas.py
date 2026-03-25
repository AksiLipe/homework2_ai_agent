from pydantic import BaseModel, Field


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0)
    sepal_width: float = Field(..., gt=0)
    petal_length: float = Field(..., gt=0)
    petal_width: float = Field(..., gt=0)


class PredictionResponse(BaseModel):
    class_id: int
    class_name: str
    probabilities: list[float]


class LLMRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: str = Field(default="llama3.2:1b")


class LLMResponse(BaseModel):
    model: str
    response: str
