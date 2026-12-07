"""FastAPI TestClient integration tests for Phase 6 backend and Human-in-the-loop API."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import pymupdf
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.database import RecruitmentDB
from backend.main import create_app
from src.features.embedder import LightweightHashEmbedder
from src.features.feature_builder import FEATURE_NAMES, build_feature_matrix_from_dataframe
from src.pipeline import RecruitmentPipeline


def _build_two_column_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(
        pymupdf.Rect(40, 30, 555, 65),
        "NGUYEN VAN AN - CURRICULUM VITAE\nEmail: nguyen.an@example.com | Phone: 0912345678",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(40, 95, 250, 260),
        "SKILLS\nPython\nFastAPI\nPostgreSQL",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(310, 95, 555, 290),
        "WORK EXPERIENCE\nBackend Engineer at TechCorp\n2021-01 - 2024-12\nBuilt REST APIs.\n\nEDUCATION\nBachelor of Computer Science",
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class _OfflineFailingLLMClient:
    def generate_json(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema_cls,
        images_png: Optional[list[bytes]] = None,
    ) -> str:
        raise RuntimeError("503 UNAVAILABLE")

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        raise RuntimeError("503 UNAVAILABLE")


def _build_test_client(tmp_path: Path) -> tuple[TestClient, Path]:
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

    df = pd.DataFrame(rows)
    corpus = df["cv_text"].tolist() + df["jd_text"].tolist()
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=2000).fit(corpus)
    X_df = build_feature_matrix_from_dataframe(df, embedder=embedder, tfidf_vectorizer=tfidf)
    y = df["score"].astype(float).to_numpy()

    rf_model = RandomForestRegressor(n_estimators=15, max_depth=5, random_state=42, n_jobs=1)
    rf_model.fit(X_df, y)

    bundle_path = tmp_path / "matcher_bundle.joblib"
    joblib.dump(
        {
            "model": rf_model,
            "model_name": "RandomForestRegressor",
            "feature_names": FEATURE_NAMES,
            "tfidf_vectorizer": tfidf,
            "embedding_model_name": embedder.model_name,
            "background_data": X_df.copy(),
        },
        bundle_path,
    )

    db = RecruitmentDB(db_path=tmp_path / "test_recruitment.db")
    failing_llm = _OfflineFailingLLMClient()
    pipeline = RecruitmentPipeline(
        bundle_path=bundle_path,
        embedder=embedder,
        llm_client=failing_llm,
        explainer_client=failing_llm,
    )
    temp_dir = tmp_path / "temp_uploads"
    app = create_app(db=db, pipeline=pipeline, temp_dir=temp_dir)
    return TestClient(app), temp_dir


def test_health_and_jd_crud(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["counts"]["jds"] == 0

    # Serve frontend dashboard at root
    home = client.get("/")
    assert home.status_code == 200
    assert "Intelligent Recruitment" in home.text

    # Create JD
    create_res = client.post(
        "/api/jds",
        json={
            "title": "Python Backend Engineer",
            "raw_text": "Must have Python, FastAPI, PostgreSQL, Docker. 2+ years experience. Bachelor.",
            "use_llm": False,
        },
    )
    assert create_res.status_code == 201
    jd_data = create_res.json()
    jd_id = jd_data["id"]
    assert "Python" in jd_data["extracted"]["must_have_skills"]

    # List & Get JD
    assert len(client.get("/api/jds").json()) == 1
    assert client.get(f"/api/jds/{jd_id}").status_code == 200

    # Delete JD
    del_res = client.delete(f"/api/jds/{jd_id}")
    assert del_res.status_code == 200
    missing_jd = client.get(f"/api/jds/{jd_id}")
    assert missing_jd.status_code == 404
    assert missing_jd.json()["detail"] == "Job Description not found."


def test_upload_validation_background_processing_cleanup_and_hitl(tmp_path: Path) -> None:
    client, temp_dir = _build_test_client(tmp_path)

    jd_res = client.post(
        "/api/jds",
        json={
            "title": "Backend Engineer",
            "raw_text": "Must have: Python, FastAPI, PostgreSQL, Docker. At least 2 years experience. Bachelor.",
            "use_llm": False,
        },
    )
    jd_id = jd_res.json()["id"]

    # 1. Invalid extension (.txt) -> 400
    bad_ext = client.post(
        f"/api/jds/{jd_id}/upload-cvs",
        files=[("files", ("resume.txt", b"plain text", "text/plain"))],
    )
    assert bad_ext.status_code == 400
    assert "Unsupported file format" in bad_ext.json()["detail"]

    # 2. Fake PDF without %PDF- magic bytes -> 400
    fake_pdf = client.post(
        f"/api/jds/{jd_id}/upload-cvs",
        files=[("files", ("fake.pdf", b"NOT_A_PDF_HEADER", "application/pdf"))],
    )
    assert fake_pdf.status_code == 400
    assert "Invalid PDF file" in fake_pdf.json()["detail"]

    # 3. Oversized PDF (> 5MB) -> 413
    oversized_bytes = b"%PDF-1.4\n" + (b"0" * (5 * 1024 * 1024 + 100))
    too_big = client.post(
        f"/api/jds/{jd_id}/upload-cvs",
        files=[("files", ("huge.pdf", oversized_bytes, "application/pdf"))],
    )
    assert too_big.status_code == 413
    assert "maximum upload limit" in too_big.json()["detail"]

    # Server remains healthy and no temp files left behind
    assert client.get("/api/health").status_code == 200
    assert list(temp_dir.iterdir()) == []

    # 4. Upload valid 2-column PDF (TestClient executes BackgroundTasks before returning)
    pdf_bytes = _build_two_column_pdf_bytes()
    up_res = client.post(
        f"/api/jds/{jd_id}/upload-cvs?use_llm=true",
        files=[("files", ("nguyen_van_an.pdf", pdf_bytes, "application/pdf"))],
    )
    assert up_res.status_code == 202
    cand_id = up_res.json()["candidates"][0]["id"]

    # Confirm zero leftover temp files on disk
    assert list(temp_dir.iterdir()) == []

    # Leaderboard check
    board_res = client.get(f"/api/jds/{jd_id}/candidates")
    assert board_res.status_code == 200
    board_cands = board_res.json()["candidates"]
    assert len(board_cands) == 1
    assert board_cands[0]["status"] == "done"
    assert board_cands[0]["layout_type"] == "two_column"
    assert "Docker" in board_cands[0]["missing_must_have_skills"]

    # Search filter check
    filtered = client.get(f"/api/jds/{jd_id}/candidates?search=nguyen")
    assert len(filtered.json()["candidates"]) == 1
    filtered_empty = client.get(f"/api/jds/{jd_id}/candidates?search=nonexistent_xyz")
    assert len(filtered_empty.json()["candidates"]) == 0

    # Detail check
    detail_res = client.get(f"/api/candidates/{cand_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["used_extraction_fallback"] is True
    assert detail["used_explanation_fallback"] is True
    assert detail["match_result"]["explanation"]
    assert len(detail["match_result"]["top_positive_factors"]) <= 3

    # 5. Human-in-the-loop rescore: add missing "Docker" skill
    edited_cv = detail["cv_extracted"]
    edited_cv["skills"].append(
        {
            "name": "Docker",
            "category": "tool_framework",
            "evidence_quote": "Added by HR",
        }
    )
    rescore_res = client.put(f"/api/candidates/{cand_id}/extracted", json=edited_cv)
    assert rescore_res.status_code == 200
    updated_match = rescore_res.json()
    assert "Docker" not in updated_match["missing_must_have_skills"]
    assert 0.0 <= updated_match["match_score"] <= 100.0

    # Verify persisted in SQLite
    refreshed_detail = client.get(f"/api/candidates/{cand_id}").json()
    assert "Docker" not in refreshed_detail["match_result"]["missing_must_have_skills"]
    assert refreshed_detail["match_result"]["match_score"] == updated_match["match_score"]


def test_demo_seed_endpoint(tmp_path: Path) -> None:
    client, temp_dir = _build_test_client(tmp_path)

    seed_res = client.post("/api/demo/seed")
    assert seed_res.status_code == 201
    payload = seed_res.json()
    assert len(payload["candidates"]) == 3
    assert all(c["status"] == "done" for c in payload["candidates"])
    # Ranked descending by match_score
    scores = [c["match_score"] for c in payload["candidates"]]
    assert scores == sorted(scores, reverse=True)
    # Zero leftover temp PDFs
    assert list(temp_dir.iterdir()) == []

    # Second click on "Load Demo Data" reopens existing demo set without duplicating JD/CVs
    second_res = client.post("/api/demo/seed")
    assert second_res.status_code == 200
    second_payload = second_res.json()
    assert second_payload["already_seeded"] is True
    assert second_payload["jd"]["id"] == payload["jd"]["id"]
    assert len(second_payload["candidates"]) == 3
    assert len(client.get("/api/jds").json()) == 1
    assert client.get("/api/health").json()["counts"] == {
        "jds": 1,
        "candidates": 3,
        "match_results": 3,
    }


def test_startup_auto_seed_when_empty(tmp_path: Path) -> None:
    embedder = LightweightHashEmbedder()
    rows = []
    for j_i, (skills, jd_text) in enumerate(
        [
            ("Python FastAPI PostgreSQL Docker", "Backend Engineer Python FastAPI PostgreSQL Docker 2 years"),
            ("React TypeScript Next.js CSS", "Frontend Engineer React TypeScript Next.js 2 years"),
        ]
    ):
        for cv_id, cv_text, score in [
            (f"cv_{j_i}_1", f"Skills: {skills}\nExperience (2021-01 - 2024-12)\nBachelor", 85.0),
            (f"cv_{j_i}_2", "Skills: Canva, SEO\nExperience (2024-01 - 2024-06)", 25.0),
        ]:
            rows.append(
                {
                    "jd_id": f"jd_seed_{j_i}",
                    "cv_id": cv_id,
                    "cv_text": cv_text,
                    "jd_text": jd_text,
                    "score": score,
                }
            )
    df = pd.DataFrame(rows)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=2000).fit(
        df["cv_text"].tolist() + df["jd_text"].tolist()
    )
    X_df = build_feature_matrix_from_dataframe(df, embedder=embedder, tfidf_vectorizer=tfidf)
    rf = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=42, n_jobs=1).fit(
        X_df, df["score"].astype(float).to_numpy()
    )
    bundle_path = tmp_path / "seed_bundle.joblib"
    joblib.dump(
        {
            "model": rf,
            "model_name": "RandomForestRegressor",
            "feature_names": FEATURE_NAMES,
            "tfidf_vectorizer": tfidf,
            "embedding_model_name": embedder.model_name,
            "background_data": X_df.copy(),
        },
        bundle_path,
    )

    db = RecruitmentDB(db_path=tmp_path / "nested_data" / "recruitment.db")
    failing_llm = _OfflineFailingLLMClient()
    pipeline = RecruitmentPipeline(
        bundle_path=bundle_path,
        embedder=embedder,
        llm_client=failing_llm,
        explainer_client=failing_llm,
    )
    temp_dir = tmp_path / "temp_auto_seed"
    app = create_app(db=db, pipeline=pipeline, temp_dir=temp_dir, auto_seed=True)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["counts"]["jds"] == 1
        assert health.json()["counts"]["candidates"] == 3
        home = client.get("/")
        assert home.status_code == 200
        cfg_res = client.get("/config.js")
        assert cfg_res.status_code == 200
        assert "APP_CONFIG" in cfg_res.text
        cors_res = client.get(
            "/api/health",
            headers={"Origin": "https://recruitment-ui.vercel.app"},
        )
        assert cors_res.headers.get("access-control-allow-origin") == "*"
    assert list(temp_dir.iterdir()) == []
