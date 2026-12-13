from pydantic import BaseModel, ConfigDict, Field

EXAMPLE = {"fund_return_2017": 0.15, "fund_return_2018": -0.05, "fund_return_2019": 0.20}


class Fund(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              json_schema_extra={"examples": [EXAMPLE]})
    fund_return_2017: float | None = Field(..., description="Decimal return; null = training median")
    fund_return_2018: float | None = Field(..., description="Decimal return; null = training median")
    fund_return_2019: float | None = Field(..., description="Decimal return; null = training median")


class Prediction(BaseModel):
    predicted_return: float
    model_version: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    funds: list[Fund] = Field(min_length=1, max_length=100)


class BatchPrediction(BaseModel):
    model_version: str
    count: int
    predictions: list[Prediction]
