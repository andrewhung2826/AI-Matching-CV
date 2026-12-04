"""Deterministic Python verification and enrichment layer for extracted CV data."""

from __future__ import annotations

from datetime import date
from typing import Optional, Sequence

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from src.config import settings
from src.extractor.skill_taxonomy import (
    find_skills_in_text,
    infer_skill_category,
    normalize_skill_name,
)
from src.schemas import CVExtracted, SkillItem, WorkExperience


class VerificationReport(BaseModel):
    """Audit report describing evidence checks, recovered skills, and experience computation."""

    total_items_checked: int = Field(0, ge=0)
    verified_items: int = Field(0, ge=0)
    flagged_hallucinations: list[str] = Field(default_factory=list)
    hallucination_rate: float = Field(0.0, ge=0.0, le=1.0)
    recovered_skills: list[str] = Field(default_factory=list)
    computed_experience_years: float = Field(0.0, ge=0.0)
    evidence_check_skipped: bool = False
    notes: list[str] = Field(default_factory=list)


def _normalize_ws(text: str) -> str:
    return " ".join(text.lower().split())


def verify_evidence(
    cv: CVExtracted,
    source_text: str,
    threshold: int = settings.evidence_fuzzy_threshold,
    drop_unverified: bool = True,
) -> tuple[CVExtracted, VerificationReport]:
    """Verify every CV item's `evidence_quote` against `source_text` via fuzzy partial matching."""
    norm_source = _normalize_ws(source_text)
    total_items = (
        len(cv.skills)
        + len(cv.work_experience)
        + len(cv.education)
        + len(cv.projects)
    )

    if not norm_source:
        report = VerificationReport(
            total_items_checked=total_items,
            verified_items=total_items,
            flagged_hallucinations=[],
            hallucination_rate=0.0,
            evidence_check_skipped=True,
            notes=[
                "source_text rỗng (trường hợp tài liệu scan đọc qua ảnh); bỏ qua bước lọc chuỗi evidence_quote."
            ],
        )
        return cv.model_copy(deep=True), report

    flagged: list[str] = []
    verified_count = 0

    def _filter_section(items: Sequence, section_name: str, label_fn) -> list:
        nonlocal verified_count
        kept: list = []
        for item in items:
            norm_quote = _normalize_ws(item.evidence_quote)
            score = fuzz.partial_ratio(norm_quote, norm_source) if norm_quote else 0.0
            if score >= threshold:
                verified_count += 1
                kept.append(item)
            else:
                flagged.append(
                    f"[{section_name}] '{label_fn(item)}' (score={score:.1f} < {threshold}): "
                    f"quote='{item.evidence_quote}'"
                )
                if not drop_unverified:
                    kept.append(item)
        return kept

    verified_skills = _filter_section(cv.skills, "skills", lambda s: s.name)
    verified_work = _filter_section(cv.work_experience, "work_experience", lambda w: w.role_title)
    verified_edu = _filter_section(cv.education, "education", lambda e: e.degree.value)
    verified_projects = _filter_section(cv.projects, "projects", lambda p: p.name)

    hallucination_rate = round(len(flagged) / total_items, 4) if total_items > 0 else 0.0
    updated_cv = cv.model_copy(
        update={
            "skills": verified_skills,
            "work_experience": verified_work,
            "education": verified_edu,
            "projects": verified_projects,
        }
    )
    report = VerificationReport(
        total_items_checked=total_items,
        verified_items=verified_count,
        flagged_hallucinations=flagged,
        hallucination_rate=hallucination_rate,
    )
    return updated_cv, report


def normalize_and_cross_check_skills(
    cv: CVExtracted,
    source_text: str,
) -> tuple[CVExtracted, list[str]]:
    """Normalize skill names via SKILL_SYNONYMS, deduplicate, and recover missed skills."""
    deduped_skills: list[SkillItem] = []
    seen_lower: set[str] = set()

    for skill in cv.skills:
        canonical = normalize_skill_name(skill.name)
        key = canonical.lower()
        if not key or key in seen_lower:
            continue
        seen_lower.add(key)
        deduped_skills.append(
            skill.model_copy(update={"name": canonical})
        )

    recovered_skills: list[str] = []
    if source_text.strip():
        for canonical, evidence_line in find_skills_in_text(source_text):
            key = canonical.lower()
            if key in seen_lower:
                continue
            seen_lower.add(key)
            recovered_skills.append(canonical)
            deduped_skills.append(
                SkillItem(
                    name=canonical,
                    category=infer_skill_category(canonical),
                    evidence_quote=evidence_line,
                )
            )

    updated_cv = cv.model_copy(update={"skills": deduped_skills})
    return updated_cv, recovered_skills


def _ym_to_month_index(ym: str) -> int:
    year_str, month_str = ym.split("-")
    return int(year_str) * 12 + (int(month_str) - 1)


def calculate_total_experience(
    work_experiences: list[WorkExperience],
    reference_date: Optional[date] = None,
) -> float:
    """Compute total years of experience by merging overlapping inclusive YYYY-MM intervals."""
    if not work_experiences:
        return 0.0

    ref = reference_date or date.today()
    ref_month = ref.year * 12 + (ref.month - 1)

    intervals: list[tuple[int, int]] = []
    for exp in work_experiences:
        if not exp.start_date or not exp.end_date:
            continue
        start_m = _ym_to_month_index(exp.start_date)
        end_m = ref_month if exp.end_date == "Present" else _ym_to_month_index(exp.end_date)
        if end_m < start_m:
            continue
        intervals.append((start_m, end_m))

    if not intervals:
        return 0.0

    intervals.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    for start_m, end_m in intervals[1:]:
        last = merged[-1]
        if start_m <= last[1] + 1:
            last[1] = max(last[1], end_m)
        else:
            merged.append([start_m, end_m])

    total_months = sum((end_m - start_m + 1) for start_m, end_m in merged)
    return round(total_months / 12.0, 2)


def verify_and_enrich_cv(
    cv: CVExtracted,
    source_text: str,
    threshold: int = settings.evidence_fuzzy_threshold,
    drop_unverified: bool = True,
    reference_date: Optional[date] = None,
) -> tuple[CVExtracted, VerificationReport]:
    """Run evidence verification, skill normalization/recovery, and experience calculation."""
    verified_cv, evidence_report = verify_evidence(
        cv,
        source_text=source_text,
        threshold=threshold,
        drop_unverified=drop_unverified,
    )
    enriched_cv, recovered = normalize_and_cross_check_skills(verified_cv, source_text)
    total_years = calculate_total_experience(
        enriched_cv.work_experience,
        reference_date=reference_date,
    )
    final_cv = enriched_cv.model_copy(update={"total_experience_years": total_years})

    report = evidence_report.model_copy(
        update={
            "recovered_skills": recovered,
            "computed_experience_years": total_years,
        }
    )
    return final_cv, report
