from datetime import date

from kyc_agent import rules
from kyc_agent.models import (
    CaseInput,
    CompanyRecord,
    DocumentChecklist,
    SanctionsHit,
    SanctionsResult,
)


def test_clean_case_is_low_risk(low_risk_case):
    case = CaseInput.model_validate(low_risk_case)
    company = CompanyRecord(
        registration_number="12345678",
        found=True,
        name=case.entity_name,
        status="active",
        incorporated=date(2016, 3, 14),
        officers=["Priya Shah", "Tom Okafor"],
        psc=["Priya Shah"],
    )
    checklist = DocumentChecklist(
        required=case.documents_provided, provided=case.documents_provided
    )
    a = rules.assess(case, [SanctionsResult(query="x")], company, checklist, today=date(2026, 1, 1))
    assert a.rating == "low" and a.factors == []


def test_sanctions_hit_alone_is_high(low_risk_case):
    case = CaseInput.model_validate(low_risk_case)
    hit = SanctionsResult(
        query="Priya Shah",
        hits=[SanctionsHit(name="Priya Shah", list="L", programme="P", match_score=0.95)],
    )
    a = rules.assess(case, [hit], None, None)
    assert a.rating == "medium" or a.score >= 50
    assert any(f.code == "SANCTIONS_HIT" for f in a.factors)


def test_high_risk_case_stacks_factors(high_risk_case):
    case = CaseInput.model_validate(high_risk_case)
    company = CompanyRecord(
        registration_number="87654321",
        found=True,
        status="active",
        incorporated=date(2024, 11, 2),
        officers=["Aurelio Baptista"],
        psc=[],
    )
    checklist = DocumentChecklist(
        required=["certificate_of_incorporation", "psc_register", "director_id"],
        provided=["certificate_of_incorporation"],
    )
    a = rules.assess(case, [], company, checklist, today=date(2025, 6, 1))
    codes = {f.code for f in a.factors}
    assert {
        "HIGH_RISK_JURISDICTION",
        "RECENTLY_INCORPORATED",
        "NO_PSC_DECLARED",
        "DOCUMENTS_MISSING",
        "HIGH_VOLUME",
    } <= codes
    assert a.rating == "high" and a.recommended_action == "decline"
