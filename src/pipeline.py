"""End-to-end CV-JD matching pipeline uniting Phase 2 (PII), Phase 3 (Extraction), and Phase 4 (ML+SHAP+Explainer)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from src.explainer.llm_explainer import (
    TextGenClient,
    _deterministic_template_explanation,
    attach_explanation,
)
from src.extractor.baseline_parser import extract_cv_baseline
from src.extractor.llm_parser import LLMClient, extract_cv
from src.extractor.verifier import VerificationReport, verify_and_enrich_cv
from src.features.embedder import TextEmbedder
from src.matcher.predictor import CVJDMatcher
from src.pii.anonymizer import read_and_anonymize
from src.schemas import CVExtracted, JDExtracted, MatchResult

logger = logging.getLogger(__name__)


class EndToEndResult(BaseModel):
    """Complete output of running a CV file through PII, extraction, verification, ML scoring, and explanation."""

    cv_id: str
    jd_id: str
    layout_type: str
    pii_counts: dict[str, int]
    cv_extracted: CVExtracted
    verification_report: VerificationReport
    match_result: MatchResult
    used_extraction_fallback: bool = False
    used_explanation_fallback: bool = False
    processing_time_sec: float = Field(..., ge=0.0)


def _cv_text_fallback(cv: CVExtracted) -> str:
    """Construct compact fallback text when a scanned CV has no OCR text."""
    parts = [s.name for s in cv.skills if s.name.strip()]
    parts.extend(w.role_title for w in cv.work_experience if w.role_title.strip())
    return ", ".join(parts)


class RecruitmentPipeline:
    """Stateful orchestrator pre-loading CVJDMatcher once for low-latency scoring."""

    def __init__(
        self,
        bundle_path: Optional[Path] = None,
        embedder: Optional[TextEmbedder] = None,
        matcher: Optional[CVJDMatcher] = None,
        llm_client: Optional[LLMClient] = None,
        explainer_client: Optional[TextGenClient] = None,
    ) -> None:
        self.matcher = matcher or CVJDMatcher(bundle_path=bundle_path, embedder=embedder)
        self.llm_client = llm_client
        self.explainer_client = explainer_client

    def process_cv_against_jd(
        self,
        file_path: str | Path,
        jd: JDExtracted,
        jd_text: str,
        use_llm_extractor: bool = True,
        use_llm_explainer: bool = True,
        language: Literal["en", "vi"] = "en",
    ) -> EndToEndResult:
        """Run full Phase 2 -> Phase 3 -> Phase 4 pipeline for a single CV file against a JD."""
        start_time = time.perf_counter()
        path = Path(file_path)
        cv_id = path.stem or "cv_unknown"

        # Phase 2: Layout-aware reading & PII anonymization
        doc, anon = read_and_anonymize(path)

        # Phase 3: LLM extraction with automatic fallback to regex baseline
        used_extraction_fallback = False
        if use_llm_extractor:
            try:
                images = doc.page_images_png if doc.is_scanned else None
                raw_cv = extract_cv(
                    anonymized_text=anon.anonymized_text,
                    cv_id=cv_id,
                    layout_type=doc.detected_layout,
                    page_images_png=images,
                    client=self.llm_client,
                )
            except Exception as exc:
                used_extraction_fallback = True
                logger.warning(
                    "LLM extraction failed for cv_id=%s (%s); falling back to baseline_parser.",
                    cv_id,
                    type(exc).__name__,
                )
                raw_cv = extract_cv_baseline(
                    anon.anonymized_text,
                    cv_id=cv_id,
                    layout_type=doc.detected_layout,
                )
        else:
            raw_cv = extract_cv_baseline(
                anon.anonymized_text,
                cv_id=cv_id,
                layout_type=doc.detected_layout,
            )

        verified_cv, verification_report = verify_and_enrich_cv(
            raw_cv,
            source_text=anon.anonymized_text,
        )

        # Phase 4: ML scoring + SHAP + HR explanation
        cv_text_for_match = anon.anonymized_text or _cv_text_fallback(verified_cv)
        match_result = self.matcher.predict_match(
            cv=verified_cv,
            jd=jd,
            cv_text=cv_text_for_match,
            jd_text=jd_text,
        )

        template_preview = _deterministic_template_explanation(match_result, language=language)
        explained_result = attach_explanation(
            match_result,
            language=language,
            use_llm=use_llm_explainer,
            client=self.explainer_client,
        )
        used_explanation_fallback = use_llm_explainer and (
            explained_result.explanation == template_preview
        )

        elapsed = round(max(0.0, time.perf_counter() - start_time), 4)
        return EndToEndResult(
            cv_id=verified_cv.cv_id,
            jd_id=jd.jd_id,
            layout_type=doc.detected_layout,
            pii_counts=anon.pii_counts,
            cv_extracted=verified_cv,
            verification_report=verification_report,
            match_result=explained_result,
            used_extraction_fallback=used_extraction_fallback,
            used_explanation_fallback=used_explanation_fallback,
            processing_time_sec=elapsed,
        )

    def rescore_from_edited_cv(
        self,
        cv_edited: CVExtracted,
        cv_text: str,
        jd: JDExtracted,
        jd_text: str,
        use_llm_explainer: bool = False,
        language: Literal["en", "vi"] = "en",
    ) -> MatchResult:
        """Re-score immediately after HR edits extracted skills or experience (Human-in-the-loop)."""
        match_result = self.matcher.predict_match(
            cv=cv_edited,
            jd=jd,
            cv_text=cv_text or _cv_text_fallback(cv_edited),
            jd_text=jd_text,
        )
        return attach_explanation(
            match_result,
            language=language,
            use_llm=use_llm_explainer,
            client=self.explainer_client,
        )

    @staticmethod
    def rank_candidates(results: list[EndToEndResult]) -> list[EndToEndResult]:
        """Rank candidates descending by match_score, then fewer missing skills, then higher experience."""
        return sorted(
            results,
            key=lambda res: (
                res.match_result.match_score,
                -len(res.match_result.missing_must_have_skills),
                res.cv_extracted.total_experience_years or 0.0,
            ),
            reverse=True,
        )
