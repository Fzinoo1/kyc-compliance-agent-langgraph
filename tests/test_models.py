import pytest
from pydantic import ValidationError

from kyc_agent.models import CaseInput, RiskAssessment, RiskFactor


def test_case_input_validates_and_normalises(low_risk_case):
    low_risk_case["jurisdiction"] = "gb"
    case = CaseInput.model_validate(low_risk_case)
    assert case.jurisdiction == "GB"
    assert case.entity_type.value == "limited_company"


@pytest.mark.parametrize(
    "field,value",
    [
        ("case_id", "not-an-id"),
        ("people", []),
        ("expected_annual_volume_gbp", -1),
        ("jurisdiction", "GBR"),
    ],
)
def test_case_input_rejects_bad_values(low_risk_case, field, value):
    low_risk_case[field] = value
    with pytest.raises(ValidationError):
        CaseInput.model_validate(low_risk_case)


def test_risk_bands():
    assert RiskAssessment.from_factors([]).rating == "low"
    medium = RiskAssessment.from_factors([RiskFactor(code="X", description="x", weight=30)])
    assert medium.rating == "medium"
    assert medium.recommended_action == "enhanced_due_diligence"
    high = RiskAssessment.from_factors([RiskFactor(code="X", description="x", weight=50)] * 3)
    assert high.score == 100  # capped
    assert high.rating == "high"
    assert high.recommended_action == "decline"
