"""Tools the research node can call.

Each one is a thin, deterministic wrapper over synthetic data so the graph is
testable offline. Swap the body for a real API (OFSI, Companies House, your DMS)
and the rest of the graph is unchanged.
"""

from __future__ import annotations

import json
from difflib import SequenceMatcher
from importlib import resources

from langchain_core.tools import tool

from kyc_agent.models import (
    CompanyRecord,
    DocumentChecklist,
    EntityType,
    SanctionsHit,
    SanctionsResult,
)


def _load(name: str) -> dict:
    with resources.files("kyc_agent.data").joinpath(name).open() as f:
        return json.load(f)


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


@tool
def screen_sanctions(name: str) -> str:
    """Screen a person or entity name against sanctions lists. Returns JSON with any hits
    scored 0-1 by name similarity. Call once per director, PSC and the entity itself."""
    entries = _load("sanctions.json")["entries"]
    hits = [
        SanctionsHit(name=e["name"], list=e["list"], programme=e["programme"], match_score=s)
        for e in entries
        if (s := round(_similarity(name, e["name"]), 2)) >= 0.6
    ]
    return SanctionsResult(query=name, hits=hits).model_dump_json()


@tool
def lookup_company(registration_number: str) -> str:
    """Fetch a company's registry record (status, incorporation date, officers, PSCs) by
    registration number. Returns JSON. found=false if the number is unknown."""
    companies = _load("companies.json")["companies"]
    rec = companies.get(registration_number)
    if not rec:
        return CompanyRecord(registration_number=registration_number, found=False).model_dump_json()
    return CompanyRecord(
        registration_number=registration_number,
        found=True,
        name=rec["name"],
        status=rec["status"],
        incorporated=rec["incorporated"],
        jurisdiction=rec["jurisdiction"],
        officers=rec["officers"],
        psc=rec["psc"],
    ).model_dump_json()


_REQUIRED_DOCS: dict[EntityType, list[str]] = {
    EntityType.LIMITED_COMPANY: [
        "certificate_of_incorporation",
        "register_of_directors",
        "psc_register",
        "proof_of_address",
        "director_id",
    ],
    EntityType.PARTNERSHIP: ["partnership_agreement", "partner_id", "proof_of_address"],
    EntityType.SOLE_TRADER: ["owner_id", "proof_of_address", "proof_of_trading"],
    EntityType.TRUST: ["trust_deed", "trustee_id", "beneficiary_schedule", "proof_of_address"],
}


@tool
def required_documents(entity_type: str, documents_provided: list[str]) -> str:
    """Return the document checklist for an entity type and which required documents are
    still missing. entity_type is one of: limited_company, partnership, sole_trader, trust."""
    required = _REQUIRED_DOCS[EntityType(entity_type)]
    return DocumentChecklist(required=required, provided=documents_provided).model_dump_json()


TOOLS = [screen_sanctions, lookup_company, required_documents]
