"""Deterministic risk rules.

The LLM researches and writes; it never decides risk. Keeping the scoring here
means every rating is reproducible, auditable and unit-testable without a model.
"""

from __future__ import annotations

from datetime import date

from kyc_agent.models import (
    CaseInput,
    CompanyRecord,
    DocumentChecklist,
    RiskAssessment,
    RiskFactor,
    SanctionsResult,
)

HIGH_RISK_JURISDICTIONS = {"IR", "KP", "SY", "RU", "BY", "MM", "VG", "KY", "PA"}


def assess(
    case: CaseInput,
    sanctions: list[SanctionsResult],
    company: CompanyRecord | None,
    checklist: DocumentChecklist | None,
    today: date | None = None,
) -> RiskAssessment:
    today = today or date.today()
    factors: list[RiskFactor] = []

    for result in sanctions:
        if result.is_hit:
            best = max(result.hits, key=lambda h: h.match_score)
            factors.append(
                RiskFactor(
                    code="SANCTIONS_HIT",
                    description=f"'{result.query}' matched {best.name} on {best.list} "
                    f"({best.match_score:.0%})",
                    weight=50,
                )
            )
        elif result.hits:
            best = max(result.hits, key=lambda h: h.match_score)
            factors.append(
                RiskFactor(
                    code="SANCTIONS_NEAR_MATCH",
                    description=f"'{result.query}' is a partial match to {best.name} "
                    f"({best.match_score:.0%}); manual review needed",
                    weight=15,
                )
            )

    if case.jurisdiction in HIGH_RISK_JURISDICTIONS:
        factors.append(
            RiskFactor(
                code="HIGH_RISK_JURISDICTION",
                description=f"Entity registered in {case.jurisdiction}",
                weight=20,
            )
        )
    for p in case.people:
        if p.nationality in HIGH_RISK_JURISDICTIONS:
            factors.append(
                RiskFactor(
                    code="HIGH_RISK_NATIONALITY",
                    description=f"{p.full_name} ({p.role}) is a national of {p.nationality}",
                    weight=10,
                )
            )

    if company is not None:
        if not company.found:
            factors.append(
                RiskFactor(
                    code="COMPANY_NOT_FOUND",
                    description=f"Registration {company.registration_number} not on registry",
                    weight=30,
                )
            )
        else:
            if company.status != "active":
                factors.append(
                    RiskFactor(
                        code="COMPANY_NOT_ACTIVE",
                        description=f"Registry status is '{company.status}'",
                        weight=30,
                    )
                )
            if company.incorporated and (today - company.incorporated).days < 365:
                factors.append(
                    RiskFactor(
                        code="RECENTLY_INCORPORATED",
                        description=f"Incorporated {company.incorporated.isoformat()} "
                        "(under 12 months)",
                        weight=10,
                    )
                )
            if company.found and not company.psc:
                factors.append(
                    RiskFactor(
                        code="NO_PSC_DECLARED",
                        description="No person with significant control on registry",
                        weight=15,
                    )
                )
            declared = {p.full_name.lower() for p in case.people}
            registry = {n.lower() for n in company.officers + company.psc}
            if registry and not declared & registry:
                factors.append(
                    RiskFactor(
                        code="OFFICER_MISMATCH",
                        description="None of the declared people appear on the registry record",
                        weight=20,
                    )
                )

    if checklist is not None and checklist.missing:
        factors.append(
            RiskFactor(
                code="DOCUMENTS_MISSING",
                description="Missing: " + ", ".join(checklist.missing),
                weight=min(25, 5 * len(checklist.missing)),
            )
        )

    if case.expected_annual_volume_gbp >= 5_000_000:
        factors.append(
            RiskFactor(
                code="HIGH_VOLUME",
                description=f"Expected volume £{case.expected_annual_volume_gbp:,.0f} per year",
                weight=10,
            )
        )

    return RiskAssessment.from_factors(factors)
