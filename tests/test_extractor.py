"""Unit tests for Phase 3 extraction, verification, auto-retry, and evaluation metrics."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Optional

import docx
import pytest

from scripts.eval_extraction import (
    compute_consistency_rate,
    compute_skill_prf,
    main as eval_main,
)
from src.extractor.baseline_parser import extract_cv_baseline
from src.extractor.llm_parser import (
    CV_SYSTEM_PROMPT,
    ExtractionError,
    GeminiClient,
    _build_gemini_config,
    _build_sanitized_gemini_schema,
    extract_cv,
    extract_cv_pipeline,
    extract_jd,
)
from src.extractor.verifier import (
    calculate_total_experience,
    normalize_and_cross_check_skills,
    verify_and_enrich_cv,
    verify_evidence,
)
from src.schemas import CVExtracted, DegreeLevel, Education, SkillItem, WorkExperience


def test_calculate_total_experience_sequential_overlapping_present_and_missing() -> None:
    ref = date(2026, 6, 1)

    # Empty list
    assert calculate_total_experience([], reference_date=ref) == 0.0

    # Missing start_date or end_date entries are ignored
    missing_dates = [
        WorkExperience(role_title="Intern", start_date=None, end_date="2023-05", evidence_quote="Intern"),
        WorkExperience(role_title="Dev", start_date="2023-06", end_date=None, evidence_quote="Dev"),
    ]
    assert calculate_total_experience(missing_dates, reference_date=ref) == 0.0

    # Sequential: 2022-01..2022-12 (12m) + 2023-01..2023-06 (6m) = 18m = 1.5 years
    sequential = [
        WorkExperience(role_title="Role A", start_date="2022-01", end_date="2022-12", evidence_quote="A"),
        WorkExperience(role_title="Role B", start_date="2023-01", end_date="2023-06", evidence_quote="B"),
    ]
    assert calculate_total_experience(sequential, reference_date=ref) == 1.5

    # Overlapping: 2022-01..2023-12 (24m) + 2023-01..2024-06 (overlaps 12m, total union = 30m = 2.5 years)
    overlapping = [
        WorkExperience(role_title="Full-time", start_date="2022-01", end_date="2023-12", evidence_quote="FT"),
        WorkExperience(role_title="Part-time", start_date="2023-01", end_date="2024-06", evidence_quote="PT"),
    ]
    assert calculate_total_experience(overlapping, reference_date=ref) == 2.5

    # "Present" with fixed reference_date (2025-07..2026-06 = 12 months = 1.0 year)
    present_exp = [
        WorkExperience(role_title="Current", start_date="2025-07", end_date="Present", evidence_quote="Now"),
    ]
    assert calculate_total_experience(present_exp, reference_date=ref) == 1.0


def test_verify_evidence_filters_hallucinations_and_handles_empty_source() -> None:
    source_text = (
        "Senior ML Engineer at TechCorp (2022-01 - Present).\n"
        "Core skills: Python, FastAPI, PostgreSQL.\n"
        "B.S. in Computer Science, GPA 3.7/4.0."
    )
    cv = CVExtracted(
        cv_id="cv_test",
        skills=[
            SkillItem(
                name="Python",
                category="hard_skill",
                evidence_quote="Core skills: Python, FastAPI, PostgreSQL.",
            ),
            SkillItem(
                name="FastAPI",
                category="tool_framework",
                # Slight whitespace / case difference should still score >= 85
                evidence_quote="core skills:  python, fastapi, postgresql",
            ),
            SkillItem(
                name="Kubernetes",
                category="tool_framework",
                evidence_quote="Architected multi-region Kubernetes cluster on bare metal",
            ),
        ],
        work_experience=[
            WorkExperience(
                role_title="Senior ML Engineer",
                start_date="2022-01",
                end_date="Present",
                evidence_quote="Senior ML Engineer at TechCorp (2022-01 - Present).",
            )
        ],
        education=[
            Education(
                degree=DegreeLevel.BACHELOR,
                evidence_quote="B.S. in Computer Science, GPA 3.7/4.0.",
            )
        ],
    )

    verified_cv, report = verify_evidence(cv, source_text, threshold=85, drop_unverified=True)
    assert [s.name for s in verified_cv.skills] == ["Python", "FastAPI"]
    assert report.total_items_checked == 5
    assert report.verified_items == 4
    assert len(report.flagged_hallucinations) == 1
    assert "Kubernetes" in report.flagged_hallucinations[0]
    assert report.hallucination_rate == pytest.approx(0.2)

    # Empty source_text (scanned PDF image path) must NOT delete items
    scanned_cv, scanned_report = verify_evidence(cv, source_text="", threshold=85, drop_unverified=True)
    assert len(scanned_cv.skills) == 3
    assert scanned_report.evidence_check_skipped is True
    assert scanned_report.hallucination_rate == 0.0
    assert scanned_report.notes


def test_normalize_and_cross_check_skills_dedups_and_recovers_safely() -> None:
    source_text = (
        "Experienced in ReactJS, React.js, Docker, and PostgreSQL.\n"
        "Collaborated on R&D research and Scrum ceremonies to grow revenue."
    )
    cv = CVExtracted(
        cv_id="cv_norm",
        skills=[
            SkillItem(name="ReactJS", category="tool_framework", evidence_quote="Experienced in ReactJS"),
            SkillItem(name="React.js", category="tool_framework", evidence_quote="React.js"),
        ],
    )

    updated_cv, recovered = normalize_and_cross_check_skills(cv, source_text)
    skill_names = [s.name for s in updated_cv.skills]

    # ReactJS + React.js merged into a single canonical "React"
    assert skill_names.count("React") == 1
    # Missed skills recovered with exact evidence lines
    assert "Docker" in recovered
    assert "PostgreSQL" in recovered
    assert "Scrum" in recovered
    # Single-letter R / C must NOT false-match inside "R&D", "React", "Scrum", "revenue"
    assert "R" not in skill_names
    assert "C" not in skill_names


class _RetryMockClient:
    """Mock client returning schema-invalid JSON on call 1 and valid JSON on call 2."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.recorded_messages: list[list[dict[str, str]]] = []

    def generate_json(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema_cls,
        images_png: Optional[list[bytes]] = None,
    ) -> str:
        self.recorded_messages.append([dict(m) for m in messages])
        idx = min(len(self.recorded_messages) - 1, len(self._responses) - 1)
        return self._responses[idx]


def test_llm_parser_auto_retry_recovers_from_schema_error() -> None:
    invalid_json = json.dumps(
        {
            "cv_id": "cv_retry",
            "skills": [],
            "work_experience": [
                {
                    "role_title": "Backend Engineer",
                    "start_date": "2024/05",  # Invalid YYYY/MM format
                    "end_date": "Present",
                    "evidence_quote": "Backend Engineer (2024/05 - Present)",
                }
            ],
        }
    )
    valid_json = json.dumps(
        {
            "cv_id": "cv_retry",
            "skills": [
                {
                    "name": "Python",
                    "category": "hard_skill",
                    "evidence_quote": "Skills: Python",
                }
            ],
            "work_experience": [
                {
                    "role_title": "Backend Engineer",
                    "start_date": "2024-05",
                    "end_date": "Present",
                    "evidence_quote": "Backend Engineer (2024/05 - Present)",
                }
            ],
            "total_experience_years": 99.0,  # Must be reset to None by extract_cv
        }
    )

    mock_client = _RetryMockClient([invalid_json, valid_json])
    cv = extract_cv(
        anonymized_text="Skills: Python\nBackend Engineer (2024/05 - Present)",
        cv_id="cv_retry",
        client=mock_client,
        max_retries=2,
    )

    assert len(mock_client.recorded_messages) == 2
    retry_prompt = mock_client.recorded_messages[1][-1]["content"]
    assert "start_date" in retry_prompt
    assert cv.work_experience[0].start_date == "2024-05"
    assert cv.total_experience_years is None

    # Exhausting retries raises ExtractionError
    always_bad = _RetryMockClient(["{not valid json", "{still bad", "{still bad"])
    with pytest.raises(ExtractionError):
        extract_cv("text", cv_id="cv_fail", client=always_bad, max_retries=2)


def test_extract_jd_and_full_pipeline_integration(tmp_path: Path) -> None:
    docx_path = tmp_path / "cv_001.docx"
    doc = docx.Document()
    doc.add_paragraph("Nguyen Van A")
    doc.add_paragraph("Email: test@example.com")
    doc.add_paragraph("Skills: Python, FastAPI, Docker")
    doc.add_paragraph("Backend Engineer at Acme (2023-01 - 2024-12)")
    doc.save(str(docx_path))

    mock_cv_json = json.dumps(
        {
            "cv_id": "cv_001",
            "skills": [
                {"name": "py", "category": "hard_skill", "evidence_quote": "Skills: Python, FastAPI, Docker"}
            ],
            "work_experience": [
                {
                    "role_title": "Backend Engineer",
                    "company": "Acme",
                    "start_date": "2023-01",
                    "end_date": "2024-12",
                    "evidence_quote": "Backend Engineer at Acme (2023-01 - 2024-12)",
                }
            ],
        }
    )
    mock_client = _RetryMockClient([mock_cv_json])
    final_cv, report = extract_cv_pipeline(docx_path, use_verifier=True, client=mock_client)

    assert report is not None
    assert final_cv.cv_id == "cv_001"
    assert final_cv.total_experience_years == 2.0
    skill_names = {s.name for s in final_cv.skills}
    assert {"Python", "FastAPI", "Docker"}.issubset(skill_names)
    assert "FastAPI" in report.recovered_skills

    # Also test JD extraction with mock
    mock_jd_json = json.dumps(
        {
            "jd_id": "jd_001",
            "role_title": "Backend Engineer",
            "must_have_skills": ["Python", "FastAPI"],
            "nice_to_have_skills": ["Docker"],
            "min_years_exp": 2.0,
            "required_education": "bachelor",
        }
    )
    jd = extract_jd("Looking for Python FastAPI engineer", jd_id="jd_001", client=_RetryMockClient([mock_jd_json]))
    assert jd.role_title == "Backend Engineer"
    assert jd.required_education == DegreeLevel.BACHELOR


def test_baseline_parser_and_eval_metrics() -> None:
    text = (
        "Skills: Python, ReactJS, PostgreSQL, Docker\n"
        "Software Engineer at TechCorp (2022-01 - 2023-12)\n"
        "Bachelor of Computer Science, GPA: 3.5/4.0\n"
    )
    base_cv = extract_cv_baseline(text, cv_id="cv_base")
    assert {s.name for s in base_cv.skills} == {"Python", "React", "PostgreSQL", "Docker"}
    assert base_cv.work_experience[0].end_date == "2023-12"
    assert base_cv.total_experience_years == 2.0
    assert base_cv.education[0].degree == DegreeLevel.BACHELOR
    assert base_cv.education[0].gpa == 3.5

    gt_cv = CVExtracted(
        cv_id="cv_base",
        skills=[
            SkillItem(name="Python", evidence_quote="Skills"),
            SkillItem(name="React", evidence_quote="Skills"),
            SkillItem(name="Docker", evidence_quote="Skills"),
        ],
        total_experience_years=2.0,
    )
    p, r, f1 = compute_skill_prf(base_cv, gt_cv)
    assert p == pytest.approx(0.75)
    assert r == pytest.approx(1.0)
    assert f1 == pytest.approx(6.0 / 7.0)

    assert compute_consistency_rate([[base_cv, base_cv], [gt_cv, gt_cv]]) == 1.0
    assert compute_consistency_rate([[base_cv, gt_cv]]) == 0.0

    # Verify offline demo script executes cleanly
    assert eval_main(["--offline-demo", "--runs", "2"]) == 0


def test_gemini_config_handles_float_literal_gpa_scale_without_validation_error(monkeypatch) -> None:
    # 1. Primary path: response_json_schema preserves full JSON schema including float Literal
    cfg_primary = _build_gemini_config(CV_SYSTEM_PROMPT, CVExtracted, prefer_json_schema=True)
    assert cfg_primary.response_json_schema is not None
    gpa_prop_primary = cfg_primary.response_json_schema["$defs"]["Education"]["properties"]["gpa_scale"]
    assert any(branch.get("enum") == [4.0, 10.0] for branch in gpa_prop_primary["anyOf"])

    # 2. Fallback path: sanitized schema strips non-string enum and builds response_schema cleanly
    sanitized = _build_sanitized_gemini_schema(CVExtracted)
    gpa_prop_sanitized = sanitized["$defs"]["Education"]["properties"]["gpa_scale"]
    number_branch = next(b for b in gpa_prop_sanitized["anyOf"] if b.get("type") == "number")
    assert "enum" not in number_branch
    assert "Allowed values: 4.0 or 10.0" in number_branch["description"]

    cfg_fallback = _build_gemini_config(CV_SYSTEM_PROMPT, CVExtracted, prefer_json_schema=False)
    assert cfg_fallback.response_schema is not None

    # 3. End-to-end GeminiClient fallback when API rejects response_json_schema
    import google.genai as genai

    calls: list[dict] = []

    class _FakeModels:
        def generate_content(self, model, contents, config):
            calls.append({"model": model, "config": config})
            if len(calls) == 1 and getattr(config, "response_json_schema", None) is not None:
                raise RuntimeError("400 INVALID_ARGUMENT: response_json_schema not supported")
            return type("Resp", (), {"text": '{"cv_id": "cv_1"}'})()

    class _FakeGenaiClient:
        def __init__(self, api_key):
            self.models = _FakeModels()

    monkeypatch.setattr(genai, "Client", _FakeGenaiClient)
    gemini = GeminiClient(api_key="fake-key", model="gemini-2.5-flash")
    out = gemini.generate_json(
        system_prompt=CV_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": "test"}],
        schema_cls=CVExtracted,
    )
    assert out == '{"cv_id": "cv_1"}'
    assert len(calls) == 2
    assert calls[0]["config"].response_json_schema is not None
    assert calls[1]["config"].response_schema is not None
