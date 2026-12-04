"""Rule-based Regex + taxonomy baseline CV extractor for Ablation Study comparison."""

from __future__ import annotations

import re
from datetime import date
from typing import Literal, Optional

from src.extractor.skill_taxonomy import find_skills_in_text, infer_skill_category
from src.extractor.verifier import calculate_total_experience
from src.schemas import CVExtracted, DegreeLevel, Education, SkillItem, WorkExperience

# Matches YYYY-MM, MM/YYYY, or YYYY range against YYYY-MM, MM/YYYY, YYYY, or Present/Now
_DATE_TOKEN = r"(?:\d{4}[-/](?:1[0-2]|0?[1-9])|(?:1[0-2]|0?[1-9])[-/]\d{4}|(?:19|20)\d{2})"
_END_TOKEN = rf"(?:{_DATE_TOKEN}|Present|Current|Now|Hiện\s*tại)"
DATE_RANGE_PATTERN = re.compile(
    rf"(?<!\d)(?P<start>{_DATE_TOKEN})\s*(?:[-–—~]|to|đến)\s*(?P<end>{_END_TOKEN})(?!\d)",
    re.IGNORECASE,
)

DEGREE_PATTERNS: list[tuple[DegreeLevel, re.Pattern[str]]] = [
    (DegreeLevel.PHD, re.compile(r"\b(?:Ph\.?D\.?|Doctorate|Tiến\s*sĩ)\b", re.IGNORECASE)),
    (DegreeLevel.MASTER, re.compile(r"\b(?:M\.?S\.?|M\.?Sc\.?|Master(?:'s)?|MBA|Thạc\s*sĩ)\b", re.IGNORECASE)),
    (
        DegreeLevel.BACHELOR,
        re.compile(
            r"\b(?:B\.?S\.?|B\.?Sc\.?|B\.?Eng\.?|Bachelor(?:'s)?|Cử\s*nhân|Kỹ\s*sư)\b",
            re.IGNORECASE,
        ),
    ),
    (DegreeLevel.ASSOCIATE, re.compile(r"\b(?:Associate(?:'s)?|Cao\s*đẳng)\b", re.IGNORECASE)),
    (DegreeLevel.HIGH_SCHOOL, re.compile(r"\b(?:High\s*School|THPT|Trung\s*học\s*phổ\s*thông)\b", re.IGNORECASE)),
]

GPA_PATTERN = re.compile(r"GPA\s*[:\-]?\s*(\d+(?:\.\d+)?)(?:\s*/\s*(4(?:\.0)?|10(?:\.0)?))?", re.IGNORECASE)


def _normalize_date_token(token: str, is_end: bool = False) -> Optional[str]:
    cleaned = token.strip()
    if re.fullmatch(r"Present|Current|Now|Hiện\s*tại", cleaned, re.IGNORECASE):
        return "Present"
    ym_match = re.fullmatch(r"(\d{4})[-/](1[0-2]|0?[1-9])", cleaned)
    if ym_match:
        return f"{ym_match.group(1)}-{int(ym_match.group(2)):02d}"
    my_match = re.fullmatch(r"(1[0-2]|0?[1-9])[-/](\d{4})", cleaned)
    if my_match:
        return f"{my_match.group(2)}-{int(my_match.group(1)):02d}"
    y_match = re.fullmatch(r"(19|20)\d{2}", cleaned)
    if y_match:
        return f"{cleaned}-12" if is_end else f"{cleaned}-01"
    return None


def _clean_role_title(line: str, match_span: tuple[int, int]) -> str:
    prefix = line[: match_span[0]].strip(" -–—|•:,()")
    if prefix:
        return prefix[:120]
    suffix = line[match_span[1] :].strip(" -–—|•:,()")
    return suffix[:120] if suffix else "Unknown Role"


def extract_cv_baseline(
    text: str,
    cv_id: str = "cv_baseline",
    layout_type: Optional[Literal["single_column", "two_column", "table_graphic", "scanned"]] = None,
    reference_date: Optional[date] = None,
) -> CVExtracted:
    """Extract structured CV fields deterministically using Regex and SKILL_SYNONYMS."""
    skills = [
        SkillItem(
            name=canonical,
            category=infer_skill_category(canonical),
            evidence_quote=evidence_line,
        )
        for canonical, evidence_line in find_skills_in_text(text)
    ]

    work_experiences: list[WorkExperience] = []
    educations: list[Education] = []
    seen_edu_lines: set[str] = set()

    for raw_line in text.splitlines():
        line = " ".join(raw_line.strip().split())
        if not line:
            continue

        # Education detection
        matched_degree: Optional[DegreeLevel] = None
        for deg_level, deg_pat in DEGREE_PATTERNS:
            if deg_pat.search(line):
                matched_degree = deg_level
                break

        gpa_val: Optional[float] = None
        gpa_scale: Optional[Literal[4.0, 10.0]] = None
        gpa_match = GPA_PATTERN.search(line)
        if gpa_match:
            parsed_gpa = float(gpa_match.group(1))
            if parsed_gpa <= 10.0:
                gpa_val = parsed_gpa
                if gpa_match.group(2):
                    scale_num = float(gpa_match.group(2))
                    if scale_num in (4.0, 10.0) and parsed_gpa <= scale_num:
                        gpa_scale = 4.0 if scale_num == 4.0 else 10.0

        if matched_degree is not None and line not in seen_edu_lines:
            seen_edu_lines.add(line)
            educations.append(
                Education(
                    degree=matched_degree,
                    gpa=gpa_val,
                    gpa_scale=gpa_scale,
                    evidence_quote=line,
                )
            )
            continue

        # Work experience date-range detection (skip obvious education lines)
        date_match = DATE_RANGE_PATTERN.search(line)
        if date_match and matched_degree is None:
            start_ym = _normalize_date_token(date_match.group("start"), is_end=False)
            end_ym = _normalize_date_token(date_match.group("end"), is_end=True)
            if start_ym and end_ym and (end_ym == "Present" or end_ym >= start_ym):
                work_experiences.append(
                    WorkExperience(
                        role_title=_clean_role_title(line, date_match.span()),
                        start_date=start_ym,
                        end_date=end_ym,
                        evidence_quote=line,
                    )
                )

    total_years = calculate_total_experience(
        work_experiences,
        reference_date=reference_date,
    )

    return CVExtracted(
        cv_id=cv_id,
        layout_type=layout_type,
        skills=skills,
        work_experience=work_experiences,
        education=educations,
        projects=[],
        certifications=[],
        total_experience_years=total_years,
    )
