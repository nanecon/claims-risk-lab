"""FastAPI service for the stop-loss model. Request bodies are never logged."""

import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from claims_risk import artifact

NOTICE = "Research demo trained on survey data. Not for actual pricing or underwriting."
Money = Annotated[float, Field(ge=0, le=5_000_000, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0, le=1_000)]


class Member(BaseModel):
    """Past-year information on one person, in 2023 dollars."""

    model_config = ConfigDict(extra="forbid")

    age: Annotated[int, Field(ge=0, le=64)]
    sex: Literal["female", "male"]
    total_spending: Money
    drug_spending: Money = 0
    office_visits: Count = 0
    er_visits: Count = 0
    hospital_stays: Count = 0
    fair_or_poor_health: bool = False
    diabetes: bool = False
    hypertension: bool = False
    heart_disease: bool = False
    stroke: bool = False
    emphysema: bool = False
    arthritis: bool = False

    @model_validator(mode="after")
    def drugs_are_part_of_total(self):
        if self.drug_spending > self.total_spending:
            raise ValueError("drug_spending is part of total_spending and cannot exceed it")
        return self


class QuoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    members: Annotated[list[Member], Field(min_length=1, max_length=5_000)]
    level: Annotated[float, Field(ge=artifact.MIN_LEVEL, le=artifact.MAX_LEVEL)] = 50_000
    load: Annotated[float, Field(ge=0, le=1)] = 0.25


class MemberScore(BaseModel):
    probability_above_level: float
    expected_dollars_above_level: float


class QuoteResponse(BaseModel):
    model_version: str
    level: float
    members: int
    expected_claims: float
    expected_claims_per_member: float
    premium: float
    expected_members_above_level: float
    scores: list[MemberScore]
    notice: str = NOTICE


def to_survey_rows(members):
    """Recode API input to MEPS variables so make_features can be reused."""
    yes_no = lambda flag: 1 if flag else 2
    return pd.DataFrame([{
        "AGEY1X": m.age, "SEX": 2 if m.sex == "female" else 1,
        "TOTEXPY1": m.total_spending, "RXEXPY1": m.drug_spending,
        "OBTOTVY1": m.office_visits, "ERTOTY1": m.er_visits, "IPDISY1": m.hospital_stays,
        "RTHLTH2": 4 if m.fair_or_poor_health else 3,
        "PRVEVY1": 1, "INSCOVY1": 1,
        "DIABDXY1_M18": yes_no(m.diabetes), "HIBPDXY1": yes_no(m.hypertension),
        "CHDDXY1": yes_no(m.heart_disease), "STRKDXY1": yes_no(m.stroke),
        "EMPHDXY1": yes_no(m.emphysema), "ARTHDXY1": yes_no(m.arthritis),
    } for m in members])


def create_app(model_path=None):
    model_path = model_path or os.environ.get("MODEL_PATH", "models/stop_loss.joblib")

    @asynccontextmanager
    async def lifespan(app):
        app.state.bundle = artifact.load(model_path)
        yield

    app = FastAPI(title="Stop-loss risk API", description=NOTICE, version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError):
        # the default handler echoes the input, which may contain health data
        problems = [{"field": ".".join(map(str, e["loc"])), "problem": e["msg"]} for e in error.errors()]
        return JSONResponse(status_code=422, content={"detail": problems})

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": app.state.bundle["info"]["version"]}

    @app.get("/model")
    def model_info():
        return {**app.state.bundle["info"], "levels_served": [artifact.MIN_LEVEL, artifact.MAX_LEVEL],
                "notice": NOTICE}

    @app.post("/quote", response_model=QuoteResponse)
    def quote(request: QuoteRequest):
        p, dollars = artifact.score(app.state.bundle, to_survey_rows(request.members), request.level)
        if not (np.isfinite(p).all() and np.isfinite(dollars).all()):
            raise HTTPException(status_code=500, detail="The model returned an invalid number.")
        total = float(dollars.sum())
        return QuoteResponse(
            model_version=app.state.bundle["info"]["version"],
            level=request.level,
            members=len(p),
            expected_claims=round(total, 2),
            expected_claims_per_member=round(total / len(p), 2),
            premium=round(total * (1 + request.load), 2),
            expected_members_above_level=round(float(p.sum()), 4),
            scores=[MemberScore(probability_above_level=round(float(a), 6),
                                expected_dollars_above_level=round(float(b), 2)) for a, b in zip(p, dollars)],
        )

    return app
