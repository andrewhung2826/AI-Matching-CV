"""Hybrid 13-feature engineering and heuristic JD parser for CV-JD matching."""

from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.extractor.baseline_parser import DEGREE_PATTERNS, extract_cv_baseline
from src.extractor.skill_taxonomy import find_skills_in_text, normalize_skill_name
from src.features.embedder import TextEmbedder
from src.schemas import CVExtracted, DegreeLevel, JDExtracted

parse_cv_baseline = extract_cv_baseline

FEATURE_NAMES: list[str] = [
    "emb_sim_full",
    "emb_sim_skills",
    "emb_sim_experience",
    "tfidf_cosine",
    "must_have_skill_recall",
    "nice_to_have_skill_recall",
    "skill_jaccard",
    "missing_must_have_count",
    "cv_skill_count",
    "exp_years_cv",
    "exp_gap_years",
    "exp_ratio",
    "education_match",
]

DEGREE_RANK: dict[DegreeLevel, int] = {
    DegreeLevel.UNKNOWN: 0,
    DegreeLevel.OTHER: 0,
    DegreeLevel.HIGH_SCHOOL: 1,
    DegreeLevel.ASSOCIATE: 2,
    DegreeLevel.BACHELOR: 3,
    DegreeLevel.MASTER: 4,
    DegreeLevel.PHD: 5,
}

_ROLE_HEADER_PATTERN = re.compile(
    r"^(?:Job\s*Title|Role|Position|Title|Vị\s*trí(?:\s*tuyển\s*dụng)?|Chức\s*danh)\s*[:\-–]\s*(.+)$",
    re.IGNORECASE,
)
_NICE_TO_HAVE_CUE = re.compile(
    r"\b(?:nice\s+to\s+have|preferred|bonus|plus|optional|advantage|ưu\s*tiên|điểm\s*cộng|lợi\s*thế)\b",
    re.IGNORECASE,
)
_MUST_HAVE_HARD_CUE = re.compile(
    r"\b(?:must\s+have|required|bắt\s*buộc)\b",
    re.IGNORECASE,
)
_SECTION_RESET_CUE = re.compile(
    r"\b(?:must\s+have|required|requirements?|qualifications?|responsibilities|responsibility|duties|benefits?|about\s+us|overview|job\s+description|education|bắt\s*buộc|yêu\s*cầu|mô\s*tả\s+công\s*việc|quyền\s*lợi)\b",
    re.IGNORECASE,
)
_BULLET_LINE_PATTERN = re.compile(r"^(?:[-•*]|\d+[.)])\s+")
_YEARS_EXP_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:\+|(?:\s*(?:[-–—~]|to|đến)\s*\d+(?:\.\d+)?\s*\+?))?\s*(?:years?|yrs?|năm)(?:\s+of)?(?:\s+experience|\s+kinh\s*nghiệm)?",
    re.IGNORECASE,
)
_RESP_CUE_PATTERN = re.compile(
    r"^(?:[-•*]|\d+[.)])\s+(.+)",
)


def _safe_float(value: float) -> float:
    val = float(value)
    return val if math.isfinite(val) else 0.0


def extract_jd_heuristics(jd_text: str, jd_id: str) -> JDExtracted:
    """Heuristically extract JD skills, min experience, degree, and responsibilities without LLM."""
    cleaned_text = (jd_text or "").strip()
    if not cleaned_text:
        return JDExtracted(jd_id=jd_id, role_title="Unknown Role")

    lines = [" ".join(line.strip().split()) for line in cleaned_text.splitlines() if line.strip()]
    role_title = "Technical Role"
    for line in lines[:5]:
        header_match = _ROLE_HEADER_PATTERN.match(line)
        if header_match:
            role_title = header_match.group(1).strip()[:120]
            break
    else:
        if lines:
            role_title = lines[0][:120]

    must_have: list[str] = []
    nice_to_have: list[str] = []
    must_seen: set[str] = set()
    nice_seen: set[str] = set()
    responsibilities: list[str] = []

    required_years: list[float] = []
    in_nice_section = False
    for line in lines:
        # Headings set the default for the following bullets. Inline qualifiers
        # only apply within the current line.
        has_nice_cue = bool(_NICE_TO_HAVE_CUE.search(line))
        is_heading = line.endswith((":", "：")) or (
            not _BULLET_LINE_PATTERN.match(line)
            and not find_skills_in_text(line)
            and not _YEARS_EXP_PATTERN.search(line)
        )
        if is_heading:
            if has_nice_cue and not _MUST_HAVE_HARD_CUE.search(line):
                in_nice_section = True
            elif _SECTION_RESET_CUE.search(line) or line.endswith((":", "：")):
                in_nice_section = False

        for sentence in re.split(r";|(?<=[.!?])\s+", line):
            clauses = [sentence]
            if _NICE_TO_HAVE_CUE.search(sentence) and (
                _SECTION_RESET_CUE.search(sentence)
                or len(_YEARS_EXP_PATTERN.findall(sentence)) > 1
            ):
                clauses = re.split(r",|\s+(?:and|but|và|nhưng)\s+", sentence, flags=re.I)

            preferred = in_nice_section
            for clause in clauses:
                if _NICE_TO_HAVE_CUE.search(clause):
                    preferred = True
                elif _SECTION_RESET_CUE.search(clause):
                    preferred = False

                if not preferred:
                    for match in _YEARS_EXP_PATTERN.finditer(clause):
                        years = float(match.group(1))
                        if 0 <= years <= 30:
                            required_years.append(years)

                for skill, _ in find_skills_in_text(clause):
                    key = skill.lower()
                    if preferred:
                        if key not in nice_seen:
                            nice_seen.add(key)
                            nice_to_have.append(skill)
                    elif key not in must_seen:
                        must_seen.add(key)
                        must_have.append(skill)

        bullet_match = _RESP_CUE_PATTERN.match(line)
        if bullet_match and len(responsibilities) < 15:
            responsibilities.append(bullet_match.group(1).strip())

    # Fallback: scan full text if line-by-line yielded no skills
    if not must_have and not nice_to_have:
        for skill, _ in find_skills_in_text(cleaned_text):
            key = skill.lower()
            if key not in must_seen:
                must_seen.add(key)
                must_have.append(skill)

    min_years_exp = max(required_years, default=0.0)
    nice_to_have = [skill for skill in nice_to_have if skill.lower() not in must_seen]

    # Required education (pick highest mentioned required level)
    required_education = DegreeLevel.UNKNOWN
    for deg_level, deg_pattern in DEGREE_PATTERNS:
        if deg_pattern.search(cleaned_text):
            if DEGREE_RANK[deg_level] > DEGREE_RANK[required_education]:
                required_education = deg_level

    if not responsibilities:
        responsibilities = lines[:5]

    return JDExtracted(
        jd_id=jd_id,
        role_title=role_title or "Technical Role",
        must_have_skills=must_have,
        nice_to_have_skills=nice_to_have,
        min_years_exp=min_years_exp,
        required_education=required_education,
        responsibilities=responsibilities,
    )


def _cosine_dot(embedder: TextEmbedder, text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    vecs = embedder.encode([text_a, text_b])
    sim = float(np.dot(vecs[0], vecs[1]))
    return _safe_float(max(-1.0, min(1.0, sim)))


def _cv_experience_text(cv: CVExtracted) -> str:
    parts: list[str] = []
    for w in cv.work_experience:
        seg = " ".join(
            p for p in [w.role_title, w.company or "", *w.responsibilities] if p
        ).strip()
        if seg:
            parts.append(seg)
    for p in cv.projects:
        seg = " ".join(
            part for part in [p.name, *p.technologies, p.description or ""] if part
        ).strip()
        if seg:
            parts.append(seg)
    return "\n".join(parts)


def get_missing_must_have_skills(cv: CVExtracted, jd: JDExtracted) -> list[str]:
    """Return JD `must_have_skills` not present in CV after synonym normalization."""
    cv_norm = {
        normalize_skill_name(s.name).lower()
        for s in cv.skills
        if s.name.strip()
    }
    missing: list[str] = []
    seen_missing: set[str] = set()
    for skill in jd.must_have_skills:
        norm = normalize_skill_name(skill)
        key = norm.lower()
        if key and key not in cv_norm and key not in seen_missing:
            seen_missing.add(key)
            missing.append(norm)
    return missing


def build_pair_features(
    cv: CVExtracted,
    jd: JDExtracted,
    cv_text: str,
    jd_text: str,
    embedder: TextEmbedder,
    tfidf_vectorizer=None,
) -> dict[str, float]:
    """Compute the 13 hybrid numeric features for a single (CV, JD) pair."""
    cv_skills_list = [normalize_skill_name(s.name) for s in cv.skills if s.name.strip()]
    cv_skill_set = {s.lower() for s in cv_skills_list}

    must_norm = [normalize_skill_name(s) for s in jd.must_have_skills if s.strip()]
    nice_norm = [normalize_skill_name(s) for s in jd.nice_to_have_skills if s.strip()]
    must_set = {s.lower() for s in must_norm}
    nice_set = {s.lower() for s in nice_norm}
    jd_all_set = must_set | nice_set

    # 1-3. Semantic embedding cosine similarities
    emb_sim_full = _cosine_dot(embedder, cv_text, jd_text)

    cv_skills_str = ", ".join(dict.fromkeys(cv_skills_list))
    jd_skills_str = ", ".join(dict.fromkeys(must_norm + nice_norm))
    emb_sim_skills = _cosine_dot(embedder, cv_skills_str, jd_skills_str)

    cv_exp_str = _cv_experience_text(cv)
    jd_resp_str = "\n".join(jd.responsibilities) if jd.responsibilities else jd_text
    emb_sim_experience = _cosine_dot(embedder, cv_exp_str, jd_resp_str)

    # 4. TF-IDF cosine similarity (fit strictly on train fold externally)
    tfidf_cosine = 0.0
    if tfidf_vectorizer is not None and cv_text.strip() and jd_text.strip():
        mat_cv = tfidf_vectorizer.transform([cv_text])
        mat_jd = tfidf_vectorizer.transform([jd_text])
        tfidf_cosine = float(cosine_similarity(mat_cv, mat_jd)[0, 0])

    # 5-9. Exact / taxonomy skill overlap features
    must_have_skill_recall = (
        len(cv_skill_set & must_set) / len(must_set) if must_set else 1.0
    )
    nice_to_have_skill_recall = (
        len(cv_skill_set & nice_set) / len(nice_set) if nice_set else 0.0
    )
    union_skills = cv_skill_set | jd_all_set
    skill_jaccard = (
        len(cv_skill_set & jd_all_set) / len(union_skills) if union_skills else 0.0
    )
    missing_must_have_count = float(len(must_set - cv_skill_set))
    cv_skill_count = float(len(cv_skill_set))

    # 10-12. Experience features
    exp_years_cv = float(cv.total_experience_years) if cv.total_experience_years is not None else 0.0
    min_exp = float(jd.min_years_exp)
    exp_gap_years = exp_years_cv - min_exp
    exp_ratio = 1.0 if min_exp <= 0.0 else min(exp_years_cv / min_exp, 2.0)

    # 13. Education match
    cv_max_edu = max((DEGREE_RANK.get(edu.degree, 0) for edu in cv.education), default=0)
    jd_req_edu = DEGREE_RANK.get(jd.required_education, 0)
    education_match = 1.0 if cv_max_edu >= jd_req_edu else 0.0

    raw_features = {
        "emb_sim_full": emb_sim_full,
        "emb_sim_skills": emb_sim_skills,
        "emb_sim_experience": emb_sim_experience,
        "tfidf_cosine": tfidf_cosine,
        "must_have_skill_recall": must_have_skill_recall,
        "nice_to_have_skill_recall": nice_to_have_skill_recall,
        "skill_jaccard": skill_jaccard,
        "missing_must_have_count": missing_must_have_count,
        "cv_skill_count": cv_skill_count,
        "exp_years_cv": exp_years_cv,
        "exp_gap_years": exp_gap_years,
        "exp_ratio": exp_ratio,
        "education_match": education_match,
    }
    return {name: _safe_float(raw_features[name]) for name in FEATURE_NAMES}


def parse_dataframe_entities(
    df: pd.DataFrame,
) -> tuple[dict[str, CVExtracted], dict[str, JDExtracted]]:
    """Parse unique CVs and JDs from a pair DataFrame once to avoid redundant parsing."""
    cv_cache: dict[str, CVExtracted] = {}
    jd_cache: dict[str, JDExtracted] = {}

    for row in df.itertuples(index=False):
        cv_id = str(getattr(row, "cv_id"))
        jd_id = str(getattr(row, "jd_id"))
        if cv_id not in cv_cache:
            cv_cache[cv_id] = parse_cv_baseline(str(getattr(row, "cv_text")), cv_id=cv_id)
        if jd_id not in jd_cache:
            jd_cache[jd_id] = extract_jd_heuristics(str(getattr(row, "jd_text")), jd_id=jd_id)
    return cv_cache, jd_cache


def build_feature_matrix_from_dataframe(
    df: pd.DataFrame,
    embedder: TextEmbedder,
    tfidf_vectorizer=None,
) -> pd.DataFrame:
    """Build the 13-feature DataFrame for all rows in `df` using batch-warmed embeddings."""
    if df.empty:
        return pd.DataFrame(columns=FEATURE_NAMES)

    cv_cache, jd_cache = parse_dataframe_entities(df)

    # Pre-warm embedder cache in batches so every unique text is encoded once
    texts_to_warm: list[str] = []
    for row in df.itertuples(index=False):
        texts_to_warm.append(str(getattr(row, "cv_text")))
        texts_to_warm.append(str(getattr(row, "jd_text")))
    for cv in cv_cache.values():
        skills_str = ", ".join(dict.fromkeys(normalize_skill_name(s.name) for s in cv.skills if s.name.strip()))
        if skills_str:
            texts_to_warm.append(skills_str)
        exp_str = _cv_experience_text(cv)
        if exp_str:
            texts_to_warm.append(exp_str)
    for jd in jd_cache.values():
        skills_str = ", ".join(
            dict.fromkeys(
                [normalize_skill_name(s) for s in jd.must_have_skills if s.strip()]
                + [normalize_skill_name(s) for s in jd.nice_to_have_skills if s.strip()]
            )
        )
        if skills_str:
            texts_to_warm.append(skills_str)
        if jd.responsibilities:
            texts_to_warm.append("\n".join(jd.responsibilities))

    unique_warm = list(dict.fromkeys(t for t in texts_to_warm if t.strip()))
    if unique_warm:
        embedder.encode(unique_warm)

    feature_rows: list[dict[str, float]] = []
    for row in df.itertuples(index=False):
        cv_id = str(getattr(row, "cv_id"))
        jd_id = str(getattr(row, "jd_id"))
        feature_rows.append(
            build_pair_features(
                cv=cv_cache[cv_id],
                jd=jd_cache[jd_id],
                cv_text=str(getattr(row, "cv_text")),
                jd_text=str(getattr(row, "jd_text")),
                embedder=embedder,
                tfidf_vectorizer=tfidf_vectorizer,
            )
        )

    feat_df = pd.DataFrame(feature_rows, columns=FEATURE_NAMES).astype(float)
    return feat_df
