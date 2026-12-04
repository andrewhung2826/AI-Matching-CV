"""Unit tests for Pydantic v2 schemas in `src/schemas.py`."""

import pytest
from pydantic import ValidationError

from src.schemas import (
    CVExtracted,
    DegreeLevel,
    Education,
    JDExtracted,
    MatchResult,
    ProjectItem,
    ShapFactor,
    SkillItem,
    WorkExperience,
)


def test_valid_work_experience_with_dates_and_present() -> None:
    exp_past = WorkExperience(
        role_title="Machine Learning Engineer",
        company="TechCorp",
        start_date="2022-01",
        end_date="2024-05",
        responsibilities=["Built CV-JD matching pipeline"],
        evidence_quote="Machine Learning Engineer at TechCorp (2022-01 - 2024-05)",
    )
    assert exp_past.start_date == "2022-01"
    assert exp_past.end_date == "2024-05"

    exp_current = WorkExperience(
        role_title="Senior AI Engineer",
        company="FutureLab",
        start_date="2024-06",
        end_date="Present",
        evidence_quote="Senior AI Engineer at FutureLab (2024-06 - Present)",
    )
    assert exp_current.end_date == "Present"

    exp_same_month = WorkExperience(
        role_title="Intern",
        start_date="2021-07",
        end_date="2021-07",
        evidence_quote="Intern (2021-07)",
    )
    assert exp_same_month.end_date == "2021-07"


@pytest.mark.parametrize(
    "bad_start",
    ["2024/05", "2024-13", "2024-00", "24-05", "2024", "May 2024"],
)
def test_invalid_start_date_format(bad_start: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        WorkExperience(
            role_title="Backend Developer",
            start_date=bad_start,
            end_date="Present",
            evidence_quote="Backend Developer",
        )
    assert "start_date" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_end",
    ["2024/05", "2024-13", "2024-00", "Now", "current"],
)
def test_invalid_end_date_format(bad_end: str) -> None:
    with pytest.raises(ValidationError) as exc_info:
        WorkExperience(
            role_title="Backend Developer",
            start_date="2022-01",
            end_date=bad_end,
            evidence_quote="Backend Developer",
        )
    assert "end_date" in str(exc_info.value)


def test_end_date_before_start_date_raises_error() -> None:
    with pytest.raises(ValidationError) as exc_info:
        WorkExperience(
            role_title="Data Scientist",
            start_date="2024-05",
            end_date="2023-12",
            evidence_quote="Data Scientist 2024-05 to 2023-12",
        )
    assert "end_date không được nhỏ hơn start_date" in str(exc_info.value)


@pytest.mark.parametrize("bad_quote", ["", "   "])
def test_missing_or_blank_evidence_quote_rejected(bad_quote: str) -> None:
    with pytest.raises(ValidationError):
        SkillItem(name="Python", category="hard_skill", evidence_quote=bad_quote)

    with pytest.raises(ValidationError):
        WorkExperience(role_title="Engineer", evidence_quote=bad_quote)

    with pytest.raises(ValidationError):
        Education(degree=DegreeLevel.BACHELOR, evidence_quote=bad_quote)

    with pytest.raises(ValidationError):
        ProjectItem(name="Matcher", evidence_quote=bad_quote)


def test_missing_evidence_quote_field_rejected() -> None:
    with pytest.raises(ValidationError):
        SkillItem.model_validate({"name": "Python"})

    with pytest.raises(ValidationError):
        WorkExperience.model_validate({"role_title": "Engineer"})

    with pytest.raises(ValidationError):
        Education.model_validate({"degree": "bachelor"})

    with pytest.raises(ValidationError):
        ProjectItem.model_validate({"name": "Matcher"})


def test_cv_extracted_defaults_and_full_payload() -> None:
    cv = CVExtracted(
        cv_id="cv_001",
        layout_type="single_column",
        skills=[
            SkillItem(
                name="Python",
                category="hard_skill",
                evidence_quote="3 years of experience with Python and FastAPI",
            )
        ],
        work_experience=[
            WorkExperience(
                role_title="ML Engineer",
                company="ABC Corp",
                start_date="2022-03",
                end_date="Present",
                responsibilities=["Trained XGBoost matching model"],
                evidence_quote="ML Engineer at ABC Corp since 03/2022",
            )
        ],
        education=[
            Education(
                degree=DegreeLevel.BACHELOR,
                major="Computer Science",
                institution="HUST",
                gpa=3.6,
                gpa_scale=4.0,
                evidence_quote="B.S. in Computer Science, HUST, GPA: 3.6/4.0",
            )
        ],
        projects=[
            ProjectItem(
                name="CV Parser",
                technologies=["Python", "Pydantic"],
                description="Structured extraction pipeline",
                evidence_quote="Built CV Parser using Python and Pydantic",
            )
        ],
        certifications=["AWS Certified Machine Learning - Specialty"],
    )
    assert cv.total_experience_years is None
    assert cv.education[0].degree == DegreeLevel.BACHELOR


def test_education_gpa_bounds() -> None:
    with pytest.raises(ValidationError):
        Education(
            degree=DegreeLevel.BACHELOR,
            gpa=4.5,
            gpa_scale=4.0,
            evidence_quote="GPA 4.5/4.0",
        )

    with pytest.raises(ValidationError):
        Education(
            degree=DegreeLevel.BACHELOR,
            gpa=-0.1,
            evidence_quote="GPA -0.1",
        )


def test_jd_extracted_valid() -> None:
    jd = JDExtracted(
        jd_id="jd_001",
        role_title="Senior ML Engineer",
        must_have_skills=["Python", "Scikit-learn", "XGBoost"],
        nice_to_have_skills=["SHAP", "Docker"],
        min_years_exp=3.0,
        required_education=DegreeLevel.BACHELOR,
        responsibilities=["Build and deploy CV matching models"],
    )
    assert jd.min_years_exp == 3.0


@pytest.mark.parametrize("score", [0.0, 55.5, 100.0])
def test_match_result_valid_score_boundaries(score: float) -> None:
    result = MatchResult(
        cv_id="cv_001",
        jd_id="jd_001",
        match_score=score,
        match_label="Potential",
        missing_must_have_skills=["Docker"],
        top_positive_factors=[ShapFactor(feature_name="skill_match_ratio", impact_score=0.42)],
        top_negative_factors=[ShapFactor(feature_name="missing_must_have", impact_score=-0.18)],
        explanation="Strong Python background; missing Docker requirement.",
    )
    assert result.match_score == score


@pytest.mark.parametrize("bad_score", [-0.01, -10.0, 100.01, 150.0])
def test_match_result_out_of_range_score_rejected(bad_score: float) -> None:
    with pytest.raises(ValidationError) as exc_info:
        MatchResult(
            cv_id="cv_001",
            jd_id="jd_001",
            match_score=bad_score,
            match_label="Not Matched",
        )
    assert "match_score" in str(exc_info.value)
