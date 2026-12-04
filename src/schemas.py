"""Pydantic v2 data schemas for CV extraction, JD parsing, and matching results."""

import re
from enum import Enum
from typing import Annotated, Literal, Optional

from pydantic import AfterValidator, BaseModel, Field, field_validator, model_validator

DATE_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _require_non_blank(value: str) -> str:
    """Ensure required text fields contain non-whitespace characters."""
    if not value.strip():
        raise ValueError("Trường văn bản bắt buộc không được chỉ chứa khoảng trắng")
    return value


NonBlankStr = Annotated[str, AfterValidator(_require_non_blank)]


class DegreeLevel(str, Enum):
    """Standardized academic degree levels."""

    HIGH_SCHOOL = "high_school"
    ASSOCIATE = "associate"
    BACHELOR = "bachelor"
    MASTER = "master"
    PHD = "phd"
    OTHER = "other"
    UNKNOWN = "unknown"


class SkillItem(BaseModel):
    """Extracted candidate skill grounded by an exact quote from the CV."""

    name: NonBlankStr = Field(
        ...,
        min_length=1,
        description="Tên kỹ năng đã trích xuất (VD: Python, SQL, IELTS 7.0)",
    )
    category: Literal["hard_skill", "tool_framework", "language", "soft_skill"] = "hard_skill"
    evidence_quote: NonBlankStr = Field(
        ...,
        min_length=1,
        description="Trích dẫn nguyên văn từ CV chứa kỹ năng này",
    )


class WorkExperience(BaseModel):
    """Extracted work experience entry with validated YYYY-MM date bounds."""

    role_title: NonBlankStr = Field(..., min_length=1, description="Chức danh đảm nhận")
    company: Optional[str] = Field(None, description="Tên công ty hoặc tổ chức")
    start_date: Optional[str] = Field(None, description="Định dạng YYYY-MM")
    end_date: Optional[str] = Field(None, description="Định dạng YYYY-MM hoặc 'Present'")
    responsibilities: list[str] = Field(default_factory=list, description="Các đầu việc chính")
    evidence_quote: NonBlankStr = Field(..., min_length=1, description="Đoạn trích gốc từ CV")

    @field_validator("start_date")
    @classmethod
    def validate_start_date(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not DATE_PATTERN.match(v):
            raise ValueError("start_date phải có định dạng YYYY-MM")
        return v

    @field_validator("end_date")
    @classmethod
    def validate_end_date(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v != "Present" and not DATE_PATTERN.match(v):
            raise ValueError("end_date phải có định dạng YYYY-MM hoặc 'Present'")
        return v

    @model_validator(mode="after")
    def check_date_order(self) -> "WorkExperience":
        if self.start_date and self.end_date and self.end_date != "Present":
            if self.end_date < self.start_date:
                raise ValueError("end_date không được nhỏ hơn start_date")
        return self


class Education(BaseModel):
    """Extracted education entry grounded by an evidence quote."""

    degree: DegreeLevel = DegreeLevel.UNKNOWN
    major: Optional[str] = Field(None, description="Chuyên ngành đào tạo")
    institution: Optional[str] = Field(None, description="Tên trường đại học/cơ sở đào tạo")
    gpa: Optional[float] = Field(None, ge=0.0, le=10.0)
    gpa_scale: Optional[Literal[4.0, 10.0]] = None
    evidence_quote: NonBlankStr = Field(..., min_length=1, description="Đoạn trích gốc từ CV")

    @model_validator(mode="after")
    def check_gpa_against_scale(self) -> "Education":
        if self.gpa is not None and self.gpa_scale is not None and self.gpa > self.gpa_scale:
            raise ValueError("gpa không được vượt quá gpa_scale")
        return self


class ProjectItem(BaseModel):
    """Extracted project entry grounded by an evidence quote."""

    name: NonBlankStr = Field(..., min_length=1)
    technologies: list[str] = Field(default_factory=list)
    description: Optional[str] = None
    evidence_quote: NonBlankStr = Field(..., min_length=1)


class CVExtracted(BaseModel):
    """Structured representation of a parsed CV."""

    cv_id: NonBlankStr = Field(..., min_length=1)
    layout_type: Optional[Literal["single_column", "two_column", "table_graphic", "scanned"]] = None
    skills: list[SkillItem] = Field(default_factory=list)
    work_experience: list[WorkExperience] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    # Để None khi LLM trích xuất; hàm Python ở Phase 3 sẽ tính toán và điền trường này
    total_experience_years: Optional[float] = Field(None, ge=0.0)


class JDExtracted(BaseModel):
    """Structured representation of a parsed Job Description."""

    jd_id: NonBlankStr = Field(..., min_length=1)
    role_title: NonBlankStr = Field(..., min_length=1)
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_years_exp: float = Field(0.0, ge=0.0)
    required_education: DegreeLevel = DegreeLevel.UNKNOWN
    responsibilities: list[str] = Field(default_factory=list)


class ShapFactor(BaseModel):
    """Single SHAP feature contribution to the match score."""

    feature_name: NonBlankStr = Field(..., min_length=1)
    impact_score: float = Field(..., description="Dương là cộng điểm, âm là trừ điểm")


class MatchResult(BaseModel):
    """Final CV-JD match score, decision label, and SHAP-based explanation."""

    cv_id: NonBlankStr = Field(..., min_length=1)
    jd_id: NonBlankStr = Field(..., min_length=1)
    match_score: float = Field(..., ge=0.0, le=100.0)
    match_label: Literal["Not Matched", "Potential", "Strong Match"]
    missing_must_have_skills: list[str] = Field(default_factory=list)
    top_positive_factors: list[ShapFactor] = Field(default_factory=list)
    top_negative_factors: list[ShapFactor] = Field(default_factory=list)
    explanation: str = ""
