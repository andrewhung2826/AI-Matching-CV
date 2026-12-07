"""FastAPI REST API with background batch CV processing and Human-in-the-loop rescoring."""

from __future__ import annotations

import logging
import re
import tempfile
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

import pymupdf
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.database import RecruitmentDB
from src.config import settings
from src.extractor.llm_parser import extract_jd
from src.features.feature_builder import extract_jd_heuristics
from src.pii.anonymizer import read_and_anonymize
from src.pipeline import RecruitmentPipeline
from src.schemas import CVExtracted, JDExtracted, MatchResult

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK"


class CreateJDRequest(BaseModel):
    """Payload to create and parse a new Job Description."""

    title: str = Field(..., min_length=1, max_length=200)
    raw_text: str = Field(..., min_length=1)
    use_llm: bool = False


def _sanitize_filename(raw_name: Optional[str]) -> str:
    base = Path(raw_name or "uploaded_cv").name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\s]+", "_", base).strip()
    return cleaned or "uploaded_cv"


def _validate_upload_bytes(filename: str, content: bytes, max_bytes: int) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{suffix}'. Only .pdf and .docx are accepted.",
        )
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes).")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the maximum upload limit of {settings.max_upload_size_mb}MB.",
        )
    if suffix == ".pdf" and PDF_MAGIC not in content[:1024]:
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file (missing %PDF- signature in first 1024 bytes).",
        )
    if suffix == ".docx" and not content.startswith(ZIP_MAGIC):
        raise HTTPException(
            status_code=400,
            detail="Invalid DOCX file (invalid ZIP container signature).",
        )
    return suffix


def _process_cv_task(
    db: RecruitmentDB,
    pipeline: RecruitmentPipeline,
    candidate_id: str,
    temp_path: Path,
    jd_obj: JDExtracted,
    jd_raw_text: str,
    use_llm_extractor: bool,
    use_llm_explainer: bool,
) -> None:
    """Process one CV in background and always remove temporary file afterwards."""
    try:
        _, anon = read_and_anonymize(temp_path)
        result = pipeline.process_cv_against_jd(
            file_path=temp_path,
            jd=jd_obj,
            jd_text=jd_raw_text,
            use_llm_extractor=use_llm_extractor,
            use_llm_explainer=use_llm_explainer,
            language="en",
        )
        db.complete_candidate_processing(
            candidate_id=candidate_id,
            jd_id=jd_obj.jd_id,
            result=result,
            anonymized_text=anon.anonymized_text,
        )
    except Exception as exc:
        print(f"[ERROR] Background processing failed for candidate_id={candidate_id}: {exc}")
        traceback.print_exc()
        logger.exception("Background processing failed for candidate_id=%s", candidate_id)
        try:
            db.fail_candidate_processing(candidate_id, f"{type(exc).__name__}: {exc}")
        except Exception:
            traceback.print_exc()
    finally:
        temp_path.unlink(missing_ok=True)


def _generate_demo_pdfs(temp_dir: Path) -> list[tuple[str, Path]]:
    """Generate 3 realistic demo PDFs (Strong, Potential 2-col, Not Matched) dynamically."""
    specs: list[tuple[str, str, bool]] = [
        (
            "demo_strong_ml_backend.pdf",
            (
                "NGUYEN MINH KHOA\n"
                "Email: khoa.nguyen@example.com | Phone: 0912345678\n"
                "Senior Machine Learning & Python Backend Engineer\n"
                "Skills: Python, FastAPI, PostgreSQL, Docker, Scikit-learn, XGBoost, SHAP, Git, AWS\n"
                "Work Experience:\n"
                "- ML & Backend Engineer at FinTechVN (2022-01 - 2025-12)\n"
                "  Built recruitment matching engine with FastAPI, PostgreSQL, Scikit-learn, SHAP, Docker.\n"
                "Education: Bachelor of Computer Science, HUST, GPA: 3.7/4.0\n"
            ),
            False,
        ),
        (
            "demo_potential_two_col.pdf",
            "",
            True,
        ),
        (
            "demo_not_matched_marketing.pdf",
            (
                "TRAN LAN ANH\n"
                "Email: lananh.mkt@example.com | Phone: 0987654321\n"
                "Digital Marketing Executive\n"
                "Skills: Communication, Teamwork, Excel, Canva, SEO Content\n"
                "Work Experience:\n"
                "- Marketing Intern at MediaAgency (2024-06 - 2024-12)\n"
                "  Managed social media campaigns and weekly analytics sheets.\n"
                "Education: Bachelor of Marketing\n"
            ),
            False,
        ),
    ]

    generated: list[tuple[str, Path]] = []
    for fname, body_text, is_two_col in specs:
        out_path = temp_dir / f"seed_{uuid4().hex[:8]}_{fname}"
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        if is_two_col:
            page.insert_textbox(
                pymupdf.Rect(40, 30, 555, 70),
                "LE HOANG NAM - PYTHON BACKEND DEVELOPER\nEmail: nam.le@example.com | Phone: 0909111222",
                fontsize=12,
            )
            page.insert_textbox(
                pymupdf.Rect(40, 95, 250, 260),
                "SKILLS\nPython\nFastAPI\nPostgreSQL\nGit\nREST API",
                fontsize=11,
            )
            page.insert_textbox(
                pymupdf.Rect(310, 95, 555, 300),
                "WORK EXPERIENCE\nBackend Developer at CloudSoft\n2023-01 - 2024-12\nDeveloped REST APIs with FastAPI and PostgreSQL.\n\nEDUCATION\nBachelor of Information Technology",
                fontsize=11,
            )
        else:
            page.insert_textbox(
                pymupdf.Rect(40, 40, 555, 760),
                body_text,
                fontsize=11,
            )
        doc.save(out_path)
        doc.close()
        generated.append((fname, out_path))
    return generated


DEMO_JD_ID = "jd_demo_ml_backend"


def _seed_demo_workspace(
    active_db: RecruitmentDB,
    active_pipeline: RecruitmentPipeline,
    temp_dir: Path,
) -> dict[str, Any]:
    """Seed one demo JD and three sample CVs idempotently (reopening existing demo data if present)."""
    existing_demo = next(
        (
            jd
            for jd in active_db.list_jds()
            if str(jd["id"]).startswith("jd_demo_") or str(jd["id"]) == DEMO_JD_ID
        ),
        None,
    )
    if existing_demo is not None:
        existing_candidates = active_db.list_candidates_ranked(jd_id=existing_demo["id"])
        return {
            "jd": existing_demo,
            "seeded_candidates": [c["candidate_id"] for c in existing_candidates],
            "candidates": existing_candidates,
            "already_seeded": True,
        }

    temp_dir.mkdir(parents=True, exist_ok=True)
    jd_id = DEMO_JD_ID
    jd_title = "Machine Learning / Python Backend Engineer"
    jd_raw_text = (
        "Job Title: Machine Learning / Python Backend Engineer\n"
        "Requirements:\n"
        "- Must have: Python, FastAPI, PostgreSQL, Docker, Scikit-learn\n"
        "- Nice to have: SHAP, Kubernetes, XGBoost\n"
        "- At least 2+ years of experience in backend or ML engineering\n"
        "- Bachelor's degree in Computer Science or related field\n"
        "Responsibilities:\n"
        "- Build scalable REST APIs and ML inference services.\n"
    )
    jd_obj = extract_jd_heuristics(jd_raw_text, jd_id=jd_id).model_copy(
        update={"role_title": jd_title}
    )
    jd_record = active_db.create_jd(
        jd_id=jd_id,
        title=jd_title,
        raw_text=jd_raw_text,
        extracted=jd_obj,
    )

    demo_pdfs = _generate_demo_pdfs(temp_dir)
    seeded_ids: list[str] = []
    try:
        for display_name, pdf_path in demo_pdfs:
            candidate_id = f"cand_{uuid4().hex[:10]}"
            active_db.create_candidate_processing(
                candidate_id=candidate_id,
                jd_id=jd_id,
                file_name=display_name,
            )
            _process_cv_task(
                db=active_db,
                pipeline=active_pipeline,
                candidate_id=candidate_id,
                temp_path=pdf_path,
                jd_obj=jd_obj,
                jd_raw_text=jd_raw_text,
                use_llm_extractor=False,
                use_llm_explainer=False,
            )
            seeded_ids.append(candidate_id)
    finally:
        for _, pdf_path in demo_pdfs:
            pdf_path.unlink(missing_ok=True)

    return {
        "jd": jd_record,
        "seeded_candidates": seeded_ids,
        "candidates": active_db.list_candidates_ranked(jd_id=jd_id),
        "already_seeded": False,
    }


def create_app(
    db: Optional[RecruitmentDB] = None,
    pipeline: Optional[RecruitmentPipeline] = None,
    temp_dir: Optional[Path] = None,
    auto_seed: Optional[bool] = None,
) -> FastAPI:
    """Create and configure the FastAPI application with injectable DB and pipeline."""
    resolved_temp_dir = Path(temp_dir or (Path(tempfile.gettempdir()) / "ml_llm_matching_uploads"))
    resolved_temp_dir.mkdir(parents=True, exist_ok=True)
    if db is None:
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    should_auto_seed = (db is None) if auto_seed is None else auto_seed

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if getattr(app_instance.state, "db", None) is None:
            app_instance.state.db = db or RecruitmentDB()
        if getattr(app_instance.state, "pipeline", None) is None:
            app_instance.state.pipeline = pipeline or RecruitmentPipeline()
        app_instance.state.temp_dir = resolved_temp_dir

        if should_auto_seed:
            try:
                if app_instance.state.db.get_counts().get("jds", 0) == 0:
                    logger.info("Empty database on startup; seeding demo JD and 3 sample CVs.")
                    _seed_demo_workspace(
                        active_db=app_instance.state.db,
                        active_pipeline=app_instance.state.pipeline,
                        temp_dir=resolved_temp_dir,
                    )
            except Exception as exc:
                logger.warning("Startup demo auto-seed skipped: %s", exc)
        yield

    app = FastAPI(
        title="Intelligent Recruitment CV-JD Matching API",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Pre-attach injected dependencies so TestClient works with or without lifespan context
    app.state.db = db
    app.state.pipeline = pipeline
    app.state.temp_dir = resolved_temp_dir

    raw_origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
    allowed_origins = raw_origins or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials="*" not in allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_db() -> RecruitmentDB:
        if app.state.db is None:
            app.state.db = RecruitmentDB()
        return app.state.db

    def _get_pipeline() -> RecruitmentPipeline:
        if app.state.pipeline is None:
            app.state.pipeline = RecruitmentPipeline()
        return app.state.pipeline

    @app.get("/api/health")
    def health_check() -> dict[str, Any]:
        active_db = _get_db()
        active_pipeline = _get_pipeline()
        return {
            "status": "ok",
            "model_name": active_pipeline.matcher.model_name,
            "embedding_model": active_pipeline.matcher.embedder.model_name,
            "counts": active_db.get_counts(),
        }

    @app.post("/api/jds", status_code=201)
    def create_jd(payload: CreateJDRequest) -> dict[str, Any]:
        active_db = _get_db()
        jd_id = f"jd_{uuid4().hex[:10]}"
        title = payload.title.strip()
        raw_text = payload.raw_text.strip()

        if payload.use_llm:
            try:
                extracted = extract_jd(raw_text, jd_id=jd_id)
            except Exception as exc:
                logger.warning("JD LLM extraction failed (%s); falling back to heuristics.", type(exc).__name__)
                extracted = extract_jd_heuristics(raw_text, jd_id=jd_id)
        else:
            extracted = extract_jd_heuristics(raw_text, jd_id=jd_id)

        extracted = extracted.model_copy(update={"jd_id": jd_id, "role_title": title})
        return active_db.create_jd(jd_id=jd_id, title=title, raw_text=raw_text, extracted=extracted)

    @app.get("/api/jds")
    def list_jds() -> list[dict[str, Any]]:
        return _get_db().list_jds()

    @app.get("/api/jds/{jd_id}")
    def get_jd(jd_id: str) -> dict[str, Any]:
        jd_row = _get_db().get_jd(jd_id)
        if jd_row is None:
            raise HTTPException(status_code=404, detail="Job Description not found.")
        return jd_row

    @app.delete("/api/jds/{jd_id}")
    def delete_jd(jd_id: str) -> dict[str, str]:
        deleted = _get_db().delete_jd(jd_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Job Description not found.")
        return {"status": "deleted", "jd_id": jd_id}

    @app.post("/api/jds/{jd_id}/upload-cvs", status_code=202)
    async def upload_cvs(
        jd_id: str,
        files: list[UploadFile],
        background_tasks: BackgroundTasks,
        use_llm: Optional[bool] = Query(default=None),
    ) -> dict[str, Any]:
        active_db = _get_db()
        active_pipeline = _get_pipeline()
        jd_row = active_db.get_jd(jd_id)
        if jd_row is None:
            raise HTTPException(status_code=404, detail="Job Description not found.")

        if not files:
            raise HTTPException(status_code=400, detail="Please upload at least one CV file.")

        max_bytes = settings.max_upload_size_mb * 1024 * 1024
        jd_obj = JDExtracted.model_validate(jd_row["extracted"])

        llm_enabled = (
            use_llm
            if use_llm is not None
            else bool(settings.gemini_api_key or settings.llm_provider == "ollama")
        )

        # Validate all uploaded files upfront before mutating DB / queuing tasks
        staged_files: list[tuple[str, Path, str]] = []
        for upload in files:
            safe_name = _sanitize_filename(upload.filename)
            content = await upload.read()
            suffix = _validate_upload_bytes(safe_name, content, max_bytes=max_bytes)

            candidate_id = f"cand_{uuid4().hex[:10]}"
            temp_path = resolved_temp_dir / f"{candidate_id}{suffix}"
            staged_files.append((candidate_id, temp_path, safe_name))
            temp_path.write_bytes(content)

        queued: list[dict[str, Any]] = []
        for candidate_id, temp_path, safe_name in staged_files:
            created = active_db.create_candidate_processing(
                candidate_id=candidate_id,
                jd_id=jd_id,
                file_name=safe_name,
            )
            queued.append(created)
            try:
                background_tasks.add_task(
                    _process_cv_task,
                    active_db,
                    active_pipeline,
                    candidate_id,
                    temp_path,
                    jd_obj,
                    jd_row["raw_text"],
                    llm_enabled,
                    llm_enabled,
                )
            except Exception as exc:
                traceback.print_exc()
                active_db.fail_candidate_processing(candidate_id, str(exc))
                temp_path.unlink(missing_ok=True)

        return {"jd_id": jd_id, "queued_count": len(queued), "candidates": queued}

    @app.get("/api/jds/{jd_id}/candidates")
    def list_candidates(
        jd_id: str,
        min_score: Optional[float] = Query(default=None, ge=0.0, le=100.0),
        match_label: Optional[str] = Query(default=None),
        search: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        active_db = _get_db()
        if active_db.get_jd(jd_id) is None:
            raise HTTPException(status_code=404, detail="Job Description not found.")
        candidates = active_db.list_candidates_ranked(
            jd_id=jd_id,
            min_score=min_score,
            match_label=match_label,
            search=search,
        )
        return {"jd_id": jd_id, "candidates": candidates}

    @app.get("/api/candidates/{candidate_id}")
    def get_candidate(candidate_id: str) -> dict[str, Any]:
        detail = _get_db().get_candidate_detail(candidate_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Candidate not found.")
        return detail

    @app.put("/api/candidates/{candidate_id}/extracted", response_model=MatchResult)
    def rescore_candidate(candidate_id: str, cv_edited: CVExtracted) -> MatchResult:
        active_db = _get_db()
        active_pipeline = _get_pipeline()

        detail = active_db.get_candidate_detail(candidate_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Candidate not found.")

        jd_row = active_db.get_jd(detail["jd_id"])
        if jd_row is None:
            raise HTTPException(status_code=404, detail="Linked Job Description not found.")

        jd_obj = JDExtracted.model_validate(jd_row["extracted"])
        normalized_cv = cv_edited.model_copy(update={"cv_id": candidate_id})

        new_match_result = active_pipeline.rescore_from_edited_cv(
            cv_edited=normalized_cv,
            cv_text=detail["anonymized_text"] or "",
            jd=jd_obj,
            jd_text=jd_row["raw_text"],
            use_llm_explainer=False,
            language="en",
        )
        active_db.update_candidate_rescore(
            candidate_id=candidate_id,
            cv_edited=normalized_cv,
            match_result=new_match_result,
        )
        return new_match_result

    @app.delete("/api/candidates/{candidate_id}")
    def delete_candidate(candidate_id: str) -> dict[str, str]:
        deleted = _get_db().delete_candidate(candidate_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Candidate not found.")
        return {"status": "deleted", "candidate_id": candidate_id}

    @app.post("/api/demo/seed", status_code=201)
    def seed_demo_data(response: Response) -> dict[str, Any]:
        result = _seed_demo_workspace(
            active_db=_get_db(),
            active_pipeline=_get_pipeline(),
            temp_dir=resolved_temp_dir,
        )
        if result.get("already_seeded"):
            response.status_code = 200
        return result

    frontend_dir = settings.project_root / "frontend"
    if frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()
