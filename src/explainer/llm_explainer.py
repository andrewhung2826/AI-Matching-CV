"""SHAP-grounded HR explanation generator with LLM and deterministic template fallback."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal, Optional, Protocol

import httpx

from src.config import settings
from src.schemas import MatchResult

logger = logging.getLogger(__name__)

FEATURE_LABELS_VI: dict[str, str] = {
    "emb_sim_full": "độ tương đồng ngữ nghĩa tổng thể CV–JD",
    "emb_sim_skills": "độ tương đồng ngữ nghĩa nhóm kỹ năng",
    "emb_sim_experience": "độ tương đồng kinh nghiệm và trách nhiệm công việc",
    "tfidf_cosine": "độ trùng khớp từ khóa chuyên môn (TF-IDF)",
    "must_have_skill_recall": "tỷ lệ đáp ứng kỹ năng bắt buộc",
    "nice_to_have_skill_recall": "tỷ lệ đáp ứng kỹ năng ưu tiên",
    "skill_jaccard": "độ giao thoa tập kỹ năng",
    "missing_must_have_count": "số kỹ năng bắt buộc còn thiếu",
    "cv_skill_count": "tổng số kỹ năng của ứng viên",
    "exp_years_cv": "tổng số năm kinh nghiệm",
    "exp_gap_years": "chênh lệch năm kinh nghiệm so với yêu cầu",
    "exp_ratio": "tỷ lệ đáp ứng số năm kinh nghiệm",
    "education_match": "mức độ đáp ứng bằng cấp",
}

FEATURE_LABELS_EN: dict[str, str] = {
    "emb_sim_full": "Overall Semantic Similarity",
    "emb_sim_skills": "Skills Semantic Similarity",
    "emb_sim_experience": "Experience Semantic Similarity",
    "tfidf_cosine": "Keyword Match (TF-IDF)",
    "must_have_skill_recall": "Required Skills Match Rate",
    "nice_to_have_skill_recall": "Preferred Skills Match Rate",
    "skill_jaccard": "Overall Skills Overlap (Jaccard)",
    "missing_must_have_count": "Missing Required Skills Count",
    "cv_skill_count": "Total CV Skills Count",
    "exp_years_cv": "Years of Experience",
    "exp_gap_years": "Years of Experience Gap",
    "exp_ratio": "Years of Experience Ratio",
    "education_match": "Education Level Match",
}

EXPLAINER_SYSTEM_PROMPT = """You are a professional HR recruitment assistant.
Task: Write a concise 3-4 sentence evaluation for HR based STRICTLY on the provided match score and SHAP attribution JSON payload.
MANDATORY rules:
1. Rely ONLY on `match_score`, `match_label`, `missing_must_have_skills`, `top_positive_factors`, and `top_negative_factors` in the payload.
2. NEVER recalculate or change the score, alter the match label, or invent skills and qualifications outside the provided lists.
3. Write clearly and objectively in English, highlighting key strengths, key drawbacks or missing required skills, and a brief next-step recommendation.
4. NEVER output raw snake_case feature variable names (such as `tfidf_cosine`, `emb_sim_experience`, or `education_match`) — always use the human-readable factor labels provided."""


class TextGenClient(Protocol):
    """Protocol for plain-text explanation generation clients."""

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        ...


class _GeminiTextClient:
    def __init__(self) -> None:
        if not settings.gemini_api_key:
            raise RuntimeError("Thiếu GEMINI_API_KEY.")
        self.api_key = settings.gemini_api_key
        self.model = settings.gemini_model

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        response = client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=system_prompt,
            ),
        )
        return (response.text or "").strip()


class _OllamaTextClient:
    def __init__(self, timeout: float = 60.0) -> None:
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.timeout = timeout

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        }
        with httpx.Client(timeout=self.timeout) as http_client:
            resp = http_client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()


def _build_text_client(provider: Optional[str] = None) -> TextGenClient:
    chosen = (provider or settings.llm_provider).lower()
    if chosen == "ollama":
        return _OllamaTextClient()
    return _GeminiTextClient()


def _format_factors(factors: list, labels_map: dict[str, str]) -> str:
    if not factors:
        return ""
    parts = [
        f"{labels_map.get(f.feature_name, f.feature_name)} ({f.impact_score:+.2f})"
        for f in factors
    ]
    return ", ".join(parts)


def _deterministic_template_explanation(
    match_result: MatchResult,
    language: Literal["en", "vi"] = "en",
) -> str:
    """Generate a smooth 3-4 sentence HR summary strictly from MatchResult & SHAP factors."""
    if language == "en":
        pos_str = _format_factors(match_result.top_positive_factors, FEATURE_LABELS_EN)
        neg_str = _format_factors(match_result.top_negative_factors, FEATURE_LABELS_EN)

        sentences = [
            f"The candidate achieved a Match Score of {match_result.match_score:.2f}/100 (Match Label: {match_result.match_label})."
        ]
        if pos_str:
            sentences.append(f"Top positive SHAP drivers include {pos_str}.")
        else:
            sentences.append("No notable positive SHAP drivers were identified above the baseline.")

        if neg_str:
            sentences.append(f"Key negative factors lowering the score are {neg_str}.")
        if match_result.missing_must_have_skills:
            missing_list = ", ".join(match_result.missing_must_have_skills)
            sentences.append(
                f"Missing Required Skills ({missing_list}) should be verified during technical screening."
            )
        else:
            sentences.append("All Required Skills for the position are covered.")
        return " ".join(sentences[:4])

    pos_str = _format_factors(match_result.top_positive_factors, FEATURE_LABELS_VI)
    neg_str = _format_factors(match_result.top_negative_factors, FEATURE_LABELS_VI)

    sentences = [
        f"Ứng viên đạt điểm phù hợp {match_result.match_score:.2f}/100 (mức đánh giá: {match_result.match_label})."
    ]
    if pos_str:
        sentences.append(f"Các yếu tố SHAP đóng góp tích cực nhất gồm: {pos_str}.")
    else:
        sentences.append("Chưa ghi nhận yếu tố SHAP cộng điểm nổi bật so với mức nền.")

    if neg_str:
        sentences.append(f"Các yếu tố làm giảm điểm chính gồm: {neg_str}.")

    if match_result.missing_must_have_skills:
        missing_list = ", ".join(match_result.missing_must_have_skills)
        sentences.append(
            f"Ứng viên hiện còn thiếu kỹ năng bắt buộc ({missing_list}), HR nên kiểm chứng thêm ở vòng phỏng vấn."
        )
    else:
        sentences.append("Ứng viên đã đáp ứng đầy đủ nhóm kỹ năng bắt buộc của vị trí.")

    return " ".join(sentences[:4])


def generate_explanation(
    match_result: MatchResult,
    language: Literal["en", "vi"] = "en",
    use_llm: bool = True,
    client: Optional[TextGenClient] = None,
) -> str:
    """Generate an HR explanation grounded in SHAP factors, falling back cleanly on LLM failure."""
    if not use_llm:
        return _deterministic_template_explanation(match_result, language=language)

    labels_map = FEATURE_LABELS_EN if language == "en" else FEATURE_LABELS_VI
    payload = {
        "match_score": match_result.match_score,
        "match_label": match_result.match_label,
        "missing_must_have_skills": match_result.missing_must_have_skills,
        "top_positive_factors": [
            {
                "factor": labels_map.get(f.feature_name, f.feature_name),
                "impact_score": f.impact_score,
            }
            for f in match_result.top_positive_factors
        ],
        "top_negative_factors": [
            {
                "factor": labels_map.get(f.feature_name, f.feature_name),
                "impact_score": f.impact_score,
            }
            for f in match_result.top_negative_factors
        ],
    }
    if language == "en":
        user_prompt = (
            "Write a concise 3-4 sentence HR evaluation in English based strictly on the following JSON:\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )
    else:
        user_prompt = (
            "Hãy viết nhận xét ngắn gọn 3–4 câu bằng tiếng Việt cho HR dựa trên dữ liệu sau:\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

    try:
        active_client = client or _build_text_client()
        text = active_client.generate_text(
            system_prompt=EXPLAINER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.2,
        )
        if text.strip():
            return text.strip()
        logger.warning("LLM explainer returned empty text; falling back to template.")
    except Exception as exc:
        logger.warning("LLM explainer failed (%s); falling back to deterministic template.", type(exc).__name__)

    return _deterministic_template_explanation(match_result, language=language)


def attach_explanation(
    match_result: MatchResult,
    language: Literal["en", "vi"] = "en",
    use_llm: bool = True,
    client: Optional[TextGenClient] = None,
) -> MatchResult:
    """Return a copy of `match_result` with the generated `explanation` attached."""
    explanation_text = generate_explanation(
        match_result,
        language=language,
        use_llm=use_llm,
        client=client,
    )
    return match_result.model_copy(update={"explanation": explanation_text})
