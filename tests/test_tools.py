import json

from kyc_agent.tools import lookup_company, required_documents, screen_sanctions


def test_sanctions_exact_hit():
    out = json.loads(screen_sanctions.invoke({"name": "Meridian Shell Holdings"}))
    assert out["hits"] and out["hits"][0]["match_score"] == 1.0


def test_sanctions_clean_name():
    out = json.loads(screen_sanctions.invoke({"name": "Priya Shah"}))
    assert out["hits"] == []


def test_company_found_and_not_found():
    found = json.loads(lookup_company.invoke({"registration_number": "12345678"}))
    assert found["found"] and found["status"] == "active"
    missing = json.loads(lookup_company.invoke({"registration_number": "00000000"}))
    assert missing["found"] is False


def test_required_documents_reports_missing():
    out = json.loads(
        required_documents.invoke(
            {"entity_type": "limited_company", "documents_provided": ["director_id"]}
        )
    )
    assert "director_id" in out["provided"]
    assert "psc_register" in out["required"]
