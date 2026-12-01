"""Additive API request fields kept separate from the frozen blind protocol."""
from typing import Annotated

from pydantic import Field, StringConstraints, model_validator

from .schema import EvaluationRequest, PredictionRequest


class LivePredictionRequest(PredictionRequest):
    personal_test: bool = False
    physical_board_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)] | None = None
    manufacturing_source_key: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def missing_matches_unknown(self):
        if len(self.missing) != len(self.unknown):
            raise ValueError("Missing numbers must match unknown cells")
        return self


class EvidenceEvaluationRequest(EvaluationRequest):
    max_folds: int = Field(default=8, ge=1, le=100)
    manufacturing_source_key: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
