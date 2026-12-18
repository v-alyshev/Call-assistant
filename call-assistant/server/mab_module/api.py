from typing import Literal
from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel, Field

from mab_core import CallCenterBandit


bandit = CallCenterBandit()
router = APIRouter(prefix="/mab", tags=["MAB"])


class PadCoords(BaseModel):
    P: float = Field(..., ge=-1.0, le=1.0, examples=[-0.75])
    A: float = Field(..., ge=-1.0, le=1.0, examples=[0.80])
    D: float = Field(..., ge=-1.0, le=1.0, examples=[0.65])


class RecommendRequest(BaseModel):
    intent: str = Field(..., examples=["delivery_delay"])
    pad: PadCoords
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, examples=[0.85])
    candidate_scripts: list[str] | None = None
    top_k: int = Field(default=3, ge=1, le=10)


class FeedbackRequest(BaseModel):
    decision_id: str
    chosen_script: str
    after_pad: PadCoords
    after_confidence: float = Field(default=1.0, ge=0.0, le=1.0, examples=[0.85])
    outcome: Literal["resolved", "escalated"] | None = None


@router.post("/recommend")
def recommend_scripts(req: RecommendRequest):
    try:
        return bandit.recommend(
            intent=req.intent,
            pad=req.pad.model_dump(),
            confidence=req.confidence,
            candidate_scripts=req.candidate_scripts,
            top_k=req.top_k,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/feedback")
def send_feedback(req: FeedbackRequest):
    try:
        return bandit.feedback(
            decision_id=req.decision_id,
            chosen_script=req.chosen_script,
            after_pad=req.after_pad.model_dump(),
            after_confidence=req.after_confidence,
            outcome=req.outcome,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/stats")
def get_stats():
    return bandit.get_all_stats()


@router.post("/scripts/reload")
def reload_scripts():
    return {"status": "reloaded", "intents": bandit.reload_scripts()}


app = FastAPI(title="Call Center MAB Service (PAD)")
app.include_router(router)