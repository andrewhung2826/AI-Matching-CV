"""Fast end-to-end integration tests for Phase 5 pipeline and sensitivity evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import pymupdf
import pytest

from scripts.eval_sensitivity import (
    SensitivityPairOutcome,
    compute_sensitivity_summary,
    perturb_cv,
)
from src.features.embedder import LightweightHashEmbedder
from src.matcher.predictor import CVJDMatcher
from src.matcher.train import train_and_evaluate
from src.pipeline import EndToEndResult, RecruitmentPipeline
from src.schemas import (
    CVExtracted,
    DegreeLevel,
    Education,
    JDExtracted,
    MatchResult,
    ShapFactor,
    SkillItem,
    WorkExperience,
)


def _create_two_column_cv_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(
        pymupdf.Rect(40, 30, 555, 65),
        "NGUYEN VAN AN - CURRICULUM VITAE\nEmail: nguyen.an@example.com | Phone: 0912345678",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(40, 95, 250, 260),
        "SKILLS\nPython\nFastAPI\nPostgreSQL\nGit",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(310, 95, 555, 290),
        "WORK EXPERIENCE\nBackend Engineer at TechCorp\n2021-01 - 2024-12\nBuilt scalable APIs.\n\nEDUCATION\nBachelor of Computer Science, GPA: 3.6/4.0",
        fontsize=11,
    )
    doc.save(pdf_path)
    doc.close()


def _train_temp_bundle(tmp_path: Path) -> tuple[Path, LightweightHashEmbedder]:
    embedder = LightweightHashEmbedder()
    rows = []
    domains = [
        ("Python FastAPI PostgreSQL Docker", "Backend Engineer Python FastAPI PostgreSQL Docker 2 years"),
        ("React TypeScript Next.js CSS", "Frontend Engineer React TypeScript Next.js 2 years"),
        ("PyTorch XGBoost Scikit-learn Python", "ML Engineer PyTorch XGBoost Python 3 years"),
        ("Java Spring Boot Kafka Kubernetes", "Java Engineer Spring Boot Kafka 3 years"),
        ("SQL Tableau Power BI Excel", "Data Analyst SQL Tableau Power BI 1 year"),
    ]
    idx = 0
    for j_i, (skills, jd_text) in enumerate(domains):
        jd_id = f"jd_{j_i + 1:02d}"
        samples = [
            (f"cv_{j_i}_1", f"Skills: {skills}\nExperience (2021-01 - 2024-12)\nBachelor", "Strong Match", 88.0),
            (f"cv_{j_i}_2", f"Skills: {skills.split()[0]}, Git\nExperience (2023-01 - 2024-06)", "Potential", 60.0),
            (f"cv_{j_i}_3", "Skills: Photoshop\nExperience (2024-01 - 2024-06)", "Not Matched", 20.0),
        ]
        for cv_id, cv_text, label, score in samples:
            idx += 1
            rows.append(
                {
                    "pair_id": f"p_{idx:03d}",
                    "jd_id": jd_id,
                    "cv_id": cv_id,
                    "cv_text": cv_text,
                    "jd_text": jd_text,
                    "label": label,
                    "score": score,
                }
            )

    bundle_path = tmp_path / "matcher_bundle.joblib"
    report_path = tmp_path / "bench.md"
    train_and_evaluate(
        df=pd.DataFrame(rows),
        embedder=embedder,
        bundle_path=bundle_path,
        report_path=report_path,
        n_splits=5,
        seed=42,
    )
    return bundle_path, embedder


class _Fail503LLMClient:
    """Mock client raising 503 UNAVAILABLE for both extractor and explainer."""

    def generate_json(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema_cls,
        images_png: Optional[list[bytes]] = None,
    ) -> str:
        raise RuntimeError("503 UNAVAILABLE: Model overloaded")

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        raise RuntimeError("503 UNAVAILABLE: Model overloaded")


def test_end_to_end_pipeline_with_503_fallback_and_rescore(tmp_path: Path) -> None:
    bundle_path, embedder = _train_temp_bundle(tmp_path)
    pdf_path = tmp_path / "candidate_hung.pdf"
    _create_two_column_cv_pdf(pdf_path)

    failing_client = _Fail503LLMClient()
    pipeline = RecruitmentPipeline(
        bundle_path=bundle_path,
        embedder=embedder,
        llm_client=failing_client,
        explainer_client=failing_client,
    )

    jd = JDExtracted(
        jd_id="jd_backend",
        role_title="Backend Engineer",
        must_have_skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
        min_years_exp=2.0,
        required_education=DegreeLevel.BACHELOR,
        responsibilities=["Build scalable backend REST APIs"],
    )
    jd_text = "Backend Engineer: Python, FastAPI, PostgreSQL, Docker, 2+ years experience, Bachelor."

    result = pipeline.process_cv_against_jd(
        file_path=pdf_path,
        jd=jd,
        jd_text=jd_text,
        use_llm_extractor=True,
        use_llm_explainer=True,
        language="vi",
    )

    assert isinstance(result, EndToEndResult)
    assert result.cv_id == "candidate_hung"
    assert result.jd_id == "jd_backend"
    assert result.layout_type == "two_column"
    assert result.pii_counts["email"] == 1
    assert result.pii_counts["phone"] == 1
    assert result.used_extraction_fallback is True
    assert result.used_explanation_fallback is True
    assert result.processing_time_sec >= 0.0
    assert 0.0 <= result.match_result.match_score <= 100.0
    assert "Docker" in result.match_result.missing_must_have_skills
    assert result.match_result.explanation

    # Human-in-the-loop rescore: HR adds missing "Docker" skill manually
    edited_skills = list(result.cv_extracted.skills) + [
        SkillItem(name="Docker", category="tool_framework", evidence_quote="Added by HR verification")
    ]
    edited_cv = result.cv_extracted.model_copy(update={"skills": edited_skills})

    rescored = pipeline.rescore_from_edited_cv(
        cv_edited=edited_cv,
        cv_text="Python FastAPI PostgreSQL Docker Git Backend Engineer",
        jd=jd,
        jd_text=jd_text,
        use_llm_explainer=False,
        language="vi",
    )
    assert "Docker" not in rescored.missing_must_have_skills
    assert len(rescored.missing_must_have_skills) < len(result.match_result.missing_must_have_skills)
    assert 0.0 <= rescored.match_score <= 100.0
    assert rescored.explanation


def test_rank_candidates_tie_breaking_and_sensitivity_metrics(tmp_path: Path) -> None:
    bundle_path, embedder = _train_temp_bundle(tmp_path)
    matcher = CVJDMatcher(bundle_path=bundle_path, embedder=embedder)
    assert matcher is not None

    from src.extractor.verifier import VerificationReport

    def _make_result(
        cv_id: str,
        score: float,
        missing: list[str],
        exp_years: float,
    ) -> EndToEndResult:
        return EndToEndResult(
            cv_id=cv_id,
            jd_id="jd_1",
            layout_type="single_column",
            pii_counts={"email": 0, "phone": 0, "url": 0, "id_number": 0, "dob": 0, "address": 0, "name": 0},
            cv_extracted=CVExtracted(cv_id=cv_id, total_experience_years=exp_years),
            verification_report=VerificationReport(),
            match_result=MatchResult(
                cv_id=cv_id,
                jd_id="jd_1",
                match_score=score,
                match_label="Potential" if score >= 50 else "Not Matched",
                missing_must_have_skills=missing,
                top_positive_factors=[ShapFactor(feature_name="emb_sim_full", impact_score=2.0)],
            ),
            processing_time_sec=0.05,
        )

    r_low = _make_result("cv_low", 60.0, [], 5.0)
    r_tie_many_missing = _make_result("cv_tie_many_missing", 80.0, ["Docker", "AWS"], 6.0)
    r_tie_low_exp = _make_result("cv_tie_low_exp", 80.0, ["Docker"], 2.0)
    r_tie_best = _make_result("cv_tie_best", 80.0, ["Docker"], 4.0)

    ranked = RecruitmentPipeline.rank_candidates([r_low, r_tie_many_missing, r_tie_low_exp, r_tie_best])
    assert [r.cv_id for r in ranked] == [
        "cv_tie_best",
        "cv_tie_low_exp",
        "cv_tie_many_missing",
        "cv_low",
    ]

    # Test perturb_cv and compute_sensitivity_summary
    sample_cv = CVExtracted(
        cv_id="cv_p",
        skills=[SkillItem(name=f"Skill{i}", evidence_quote="Skills") for i in range(10)],
        total_experience_years=3.0,
    )
    noisy_cv, dropped, exp_delta = perturb_cv(sample_cv, drop_skill_rate=0.10, exp_noise_years=0.2)
    assert len(noisy_cv.skills) == 9
    assert len(dropped) == 1
    assert abs(exp_delta) == pytest.approx(0.2)

    outcomes = [
        SensitivityPairOutcome("jd_1", "cv_1", 80.0, 78.5, "Strong Match", "Strong Match", 1.5, ["Docker"], -0.2),
        SensitivityPairOutcome("jd_1", "cv_2", 62.0, 61.0, "Potential", "Potential", 1.0, [], 0.2),
        SensitivityPairOutcome("jd_1", "cv_3", 30.0, 31.0, "Not Matched", "Not Matched", 1.0, [], 0.2),
    ]
    summary = compute_sensitivity_summary(outcomes)
    assert summary.total_pairs == 3
    assert summary.unique_jds == 1
    assert summary.mean_spearman_rho == pytest.approx(1.0)
    assert summary.score_mae == pytest.approx(3.5 / 3.0, abs=1e-3)
    assert summary.label_agreement_rate == pytest.approx(1.0)
    assert summary.top_errors[0].cv_id == "cv_1"
