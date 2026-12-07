"""Pydantic models: the typed contract between every node in the graph."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class EntityType(StrEnum):
    LIMITED_COMPANY = "limited_company"
    PARTNERSHIP = "partnership"
    SOLE_TRADER = "sole_trader"
    TRUST = "trust"


class Person(BaseModel):
    full_name: str = Field(min_length=2)
    role: Literal["director", "psc", "partner", "trustee", "owner"]
    nationality: str = Field(min_length=2, max_length=2, description="ISO 3166-1 alpha-2")

    @field_validator("nationality")
    @classmethod
    def upper(cls, v: str) -> str:
        return v.upper()


class CaseInput(BaseModel):
    """What the onboarding team hands the agent."""

    case_id: str = Field(pattern=r"^[A-Z]{2,5}-\d{3,6}$", examples=["KYC-00123"])
    entity_name: str = Field(min_length=2)
    entity_type: EntityType
    jurisdiction: str = Field(min_length=2, max_length=2, description="ISO 3166-1 alpha-2")
    registration_number: str | None = None
    people: list[Person] = Field(min_length=1)
    documents_provided: list[str] = Field(default_factory=list)
    expected_annual_volume_gbp: float = Field(ge=0)
    onboarding_date: date = Field(default_factory=date.today)

    @field_validator("jurisdiction")
    @classmethod
    def upper(cls, v: str) -> str:
        return v.upper()


class SanctionsHit(BaseModel):
    name: str
    list: str
    programme: str
    match_score: float = Field(ge=0, le=1)


class SanctionsResult(BaseModel):
    query: str
    hits: list[SanctionsHit] = Field(default_factory=list)

    @property
    def is_hit(self) -> bool:
        return any(h.match_score >= 0.85 for h in self.hits)


class CompanyRecord(BaseModel):
    registration_number: str
    found: bool
    name: str | None = None
    status: str | None = None
    incorporated: date | None = None
    jurisdiction: str | None = None
    officers: list[str] = Field(default_factory=list)
    psc: list[str] = Field(default_factory=list)


class DocumentChecklist(BaseModel):
    required: list[str]
    provided: list[str]

    @property
    def missing(self) -> list[str]:
        return [d for d in self.required if d not in self.provided]


class RiskFactor(BaseModel):
    code: str
    description: str
    weight: int = Field(ge=1, le=50)


class RiskAssessment(BaseModel):
    """Produced by deterministic rules, never by the LLM."""

    score: int = Field(ge=0, le=100)
    rating: Literal["low", "medium", "high"]
    factors: list[RiskFactor]
    recommended_action: Literal["approve", "enhanced_due_diligence", "decline"]

    @classmethod
    def from_factors(cls, factors: list[RiskFactor]) -> RiskAssessment:
        score = min(100, sum(f.weight for f in factors))
        if score >= 60:
            rating, action = "high", "decline"
        elif score >= 25:
            rating, action = "medium", "enhanced_due_diligence"
        else:
            rating, action = "low", "approve"
        return cls(score=score, rating=rating, factors=factors, recommended_action=action)


class ReviewDecision(BaseModel):
    """What the human reviewer sends back when the graph resumes."""

    approved: bool
    reviewer: str = Field(min_length=2)
    comments: str = ""
