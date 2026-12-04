"""SQLite persistence layer using parameterized queries and atomic transactions."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional
from uuid import uuid4

from src.config import settings
from src.pipeline import EndToEndResult
from src.schemas import CVExtracted, JDExtracted, MatchResult


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RecruitmentDB:
    """Thread-safe SQLite repository for JDs, candidates, and match results."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path or settings.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create database tables if they do not already exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS job_descriptions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    extracted_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS candidates (
                    id TEXT PRIMARY KEY,
                    jd_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    layout_type TEXT,
                    anonymized_text TEXT,
                    extracted_json TEXT,
                    verification_json TEXT,
                    pii_counts_json TEXT,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    used_extraction_fallback INTEGER NOT NULL DEFAULT 0,
                    used_explanation_fallback INTEGER NOT NULL DEFAULT 0,
                    processing_time_sec REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (jd_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS match_results (
                    id TEXT PRIMARY KEY,
                    candidate_id TEXT NOT NULL UNIQUE,
                    jd_id TEXT NOT NULL,
                    match_score REAL NOT NULL,
                    match_label TEXT NOT NULL,
                    missing_skills_json TEXT NOT NULL,
                    shap_pos_json TEXT NOT NULL,
                    shap_neg_json TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (candidate_id) REFERENCES candidates(id) ON DELETE CASCADE,
                    FOREIGN KEY (jd_id) REFERENCES job_descriptions(id) ON DELETE CASCADE
                );
                """
            )

    def create_jd(
        self,
        jd_id: str,
        title: str,
        raw_text: str,
        extracted: JDExtracted,
    ) -> dict[str, Any]:
        created_at = _utc_now_iso()
        extracted_json = extracted.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO job_descriptions (id, title, raw_text, extracted_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (jd_id, title, raw_text, extracted_json, created_at),
            )
        return {
            "id": jd_id,
            "title": title,
            "raw_text": raw_text,
            "extracted": extracted.model_dump(),
            "created_at": created_at,
            "candidate_count": 0,
        }

    def list_jds(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    jd.id,
                    jd.title,
                    jd.raw_text,
                    jd.extracted_json,
                    jd.created_at,
                    COUNT(c.id) AS candidate_count
                FROM job_descriptions jd
                LEFT JOIN candidates c ON c.jd_id = jd.id
                GROUP BY jd.id
                ORDER BY jd.created_at DESC
                """
            ).fetchall()

        return [
            {
                "id": row["id"],
                "title": row["title"],
                "raw_text": row["raw_text"],
                "extracted": json.loads(row["extracted_json"]),
                "created_at": row["created_at"],
                "candidate_count": int(row["candidate_count"]),
            }
            for row in rows
        ]

    def get_jd(self, jd_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    jd.id,
                    jd.title,
                    jd.raw_text,
                    jd.extracted_json,
                    jd.created_at,
                    COUNT(c.id) AS candidate_count
                FROM job_descriptions jd
                LEFT JOIN candidates c ON c.jd_id = jd.id
                WHERE jd.id = ?
                GROUP BY jd.id
                """,
                (jd_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "title": row["title"],
            "raw_text": row["raw_text"],
            "extracted": json.loads(row["extracted_json"]),
            "created_at": row["created_at"],
            "candidate_count": int(row["candidate_count"]),
        }

    def delete_jd(self, jd_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM match_results WHERE jd_id = ?", (jd_id,))
            conn.execute("DELETE FROM candidates WHERE jd_id = ?", (jd_id,))
            cursor = conn.execute("DELETE FROM job_descriptions WHERE id = ?", (jd_id,))
            return cursor.rowcount > 0

    def create_candidate_processing(
        self,
        candidate_id: str,
        jd_id: str,
        file_name: str,
    ) -> dict[str, Any]:
        created_at = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO candidates (
                    id, jd_id, file_name, status,
                    used_extraction_fallback, used_explanation_fallback, created_at
                )
                VALUES (?, ?, ?, ?, 0, 0, ?)
                """,
                (candidate_id, jd_id, file_name, "processing", created_at),
            )
        return {
            "id": candidate_id,
            "jd_id": jd_id,
            "file_name": file_name,
            "status": "processing",
            "created_at": created_at,
        }

    def complete_candidate_processing(
        self,
        candidate_id: str,
        jd_id: str,
        result: EndToEndResult,
        anonymized_text: str,
    ) -> None:
        updated_at = _utc_now_iso()
        mr = result.match_result
        match_id = f"mr_{uuid4().hex[:10]}"

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE candidates
                SET
                    layout_type = ?,
                    anonymized_text = ?,
                    extracted_json = ?,
                    verification_json = ?,
                    pii_counts_json = ?,
                    status = ?,
                    error_message = NULL,
                    used_extraction_fallback = ?,
                    used_explanation_fallback = ?,
                    processing_time_sec = ?
                WHERE id = ?
                """,
                (
                    result.layout_type,
                    anonymized_text,
                    result.cv_extracted.model_dump_json(),
                    result.verification_report.model_dump_json(),
                    json.dumps(result.pii_counts),
                    "done",
                    int(result.used_extraction_fallback),
                    int(result.used_explanation_fallback),
                    float(result.processing_time_sec),
                    candidate_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO match_results (
                    id, candidate_id, jd_id, match_score, match_label,
                    missing_skills_json, shap_pos_json, shap_neg_json,
                    explanation, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(candidate_id) DO UPDATE SET
                    match_score = excluded.match_score,
                    match_label = excluded.match_label,
                    missing_skills_json = excluded.missing_skills_json,
                    shap_pos_json = excluded.shap_pos_json,
                    shap_neg_json = excluded.shap_neg_json,
                    explanation = excluded.explanation,
                    updated_at = excluded.updated_at
                """,
                (
                    match_id,
                    candidate_id,
                    jd_id,
                    float(mr.match_score),
                    mr.match_label,
                    json.dumps(mr.missing_must_have_skills),
                    json.dumps([f.model_dump() for f in mr.top_positive_factors]),
                    json.dumps([f.model_dump() for f in mr.top_negative_factors]),
                    mr.explanation,
                    updated_at,
                ),
            )

    def fail_candidate_processing(self, candidate_id: str, error_message: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE candidates
                SET status = ?, error_message = ?
                WHERE id = ?
                """,
                ("error", error_message, candidate_id),
            )

    def list_candidates_ranked(
        self,
        jd_id: str,
        min_score: Optional[float] = None,
        match_label: Optional[str] = None,
        search: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT
                c.id AS candidate_id,
                c.jd_id,
                c.file_name,
                c.layout_type,
                c.extracted_json,
                c.status,
                c.error_message,
                c.used_extraction_fallback,
                c.used_explanation_fallback,
                c.processing_time_sec,
                c.created_at,
                mr.match_score,
                mr.match_label,
                mr.missing_skills_json
            FROM candidates c
            LEFT JOIN match_results mr ON mr.candidate_id = c.id
            WHERE c.jd_id = ?
        """
        params: list[Any] = [jd_id]

        if min_score is not None:
            query += " AND mr.match_score IS NOT NULL AND mr.match_score >= ?"
            params.append(float(min_score))

        if match_label and match_label.lower() != "all":
            query += " AND mr.match_label = ?"
            params.append(match_label)

        if search and search.strip():
            like_term = f"%{search.strip().lower()}%"
            query += " AND (LOWER(c.file_name) LIKE ? OR LOWER(COALESCE(c.extracted_json, '')) LIKE ?)"
            params.extend([like_term, like_term])

        query += " ORDER BY COALESCE(mr.match_score, -1.0) DESC, c.created_at ASC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        items: list[dict[str, Any]] = []
        for row in rows:
            missing = json.loads(row["missing_skills_json"]) if row["missing_skills_json"] else []
            extracted = json.loads(row["extracted_json"]) if row["extracted_json"] else None
            exp_years = (
                extracted.get("total_experience_years") or 0.0
                if isinstance(extracted, dict)
                else 0.0
            )
            items.append(
                {
                    "candidate_id": row["candidate_id"],
                    "jd_id": row["jd_id"],
                    "file_name": row["file_name"],
                    "layout_type": row["layout_type"],
                    "status": row["status"],
                    "error_message": row["error_message"],
                    "match_score": row["match_score"],
                    "match_label": row["match_label"],
                    "missing_must_have_skills": missing,
                    "total_experience_years": exp_years,
                    "used_extraction_fallback": bool(row["used_extraction_fallback"]),
                    "used_explanation_fallback": bool(row["used_explanation_fallback"]),
                    "processing_time_sec": row["processing_time_sec"],
                    "created_at": row["created_at"],
                }
            )

        status_priority = {"done": 2, "processing": 1, "error": 0}
        items.sort(
            key=lambda item: (
                status_priority.get(item["status"], 0),
                item["match_score"] if item["match_score"] is not None else -1.0,
                -len(item["missing_must_have_skills"]),
                item["total_experience_years"] or 0.0,
            ),
            reverse=True,
        )
        return items

    def get_candidate_detail(self, candidate_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    c.*,
                    mr.match_score,
                    mr.match_label,
                    mr.missing_skills_json,
                    mr.shap_pos_json,
                    mr.shap_neg_json,
                    mr.explanation,
                    mr.updated_at
                FROM candidates c
                LEFT JOIN match_results mr ON mr.candidate_id = c.id
                WHERE c.id = ?
                """,
                (candidate_id,),
            ).fetchone()

        if row is None:
            return None

        match_result = None
        if row["match_score"] is not None:
            match_result = {
                "cv_id": row["id"],
                "jd_id": row["jd_id"],
                "match_score": float(row["match_score"]),
                "match_label": row["match_label"],
                "missing_must_have_skills": json.loads(row["missing_skills_json"]),
                "top_positive_factors": json.loads(row["shap_pos_json"]),
                "top_negative_factors": json.loads(row["shap_neg_json"]),
                "explanation": row["explanation"],
                "updated_at": row["updated_at"],
            }

        return {
            "candidate_id": row["id"],
            "jd_id": row["jd_id"],
            "file_name": row["file_name"],
            "layout_type": row["layout_type"],
            "anonymized_text": row["anonymized_text"] or "",
            "cv_extracted": json.loads(row["extracted_json"]) if row["extracted_json"] else None,
            "verification_report": json.loads(row["verification_json"]) if row["verification_json"] else None,
            "pii_counts": json.loads(row["pii_counts_json"]) if row["pii_counts_json"] else {},
            "status": row["status"],
            "error_message": row["error_message"],
            "used_extraction_fallback": bool(row["used_extraction_fallback"]),
            "used_explanation_fallback": bool(row["used_explanation_fallback"]),
            "processing_time_sec": row["processing_time_sec"],
            "created_at": row["created_at"],
            "match_result": match_result,
        }

    def update_candidate_rescore(
        self,
        candidate_id: str,
        cv_edited: CVExtracted,
        match_result: MatchResult,
    ) -> bool:
        updated_at = _utc_now_iso()
        with self._connect() as conn:
            cand_cur = conn.execute(
                """
                UPDATE candidates
                SET extracted_json = ?
                WHERE id = ?
                """,
                (cv_edited.model_dump_json(), candidate_id),
            )
            if cand_cur.rowcount == 0:
                return False

            conn.execute(
                """
                UPDATE match_results
                SET
                    match_score = ?,
                    match_label = ?,
                    missing_skills_json = ?,
                    shap_pos_json = ?,
                    shap_neg_json = ?,
                    explanation = ?,
                    updated_at = ?
                WHERE candidate_id = ?
                """,
                (
                    float(match_result.match_score),
                    match_result.match_label,
                    json.dumps(match_result.missing_must_have_skills),
                    json.dumps([f.model_dump() for f in match_result.top_positive_factors]),
                    json.dumps([f.model_dump() for f in match_result.top_negative_factors]),
                    match_result.explanation,
                    updated_at,
                    candidate_id,
                ),
            )
        return True

    def delete_candidate(self, candidate_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM match_results WHERE candidate_id = ?", (candidate_id,))
            cursor = conn.execute("DELETE FROM candidates WHERE id = ?", (candidate_id,))
            return cursor.rowcount > 0

    def get_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            jds = conn.execute("SELECT COUNT(*) FROM job_descriptions").fetchone()[0]
            cands = conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
            matches = conn.execute("SELECT COUNT(*) FROM match_results").fetchone()[0]
        return {"jds": int(jds), "candidates": int(cands), "match_results": int(matches)}
