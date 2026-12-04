"""Structured LLM extractor for CV and JD parsing with schema enforcement and auto-retry."""

from __future__ import annotations

import json
import logging
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional, Protocol, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from src.config import settings
from src.extractor.verifier import VerificationReport, verify_and_enrich_cv
from src.pii.anonymizer import read_and_anonymize
from src.schemas import CVExtracted, JDExtracted

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

CV_SYSTEM_PROMPT = """Bạn là hệ thống trích xuất thông tin CV có cấu trúc.
Quy tắc BẮT BUỘC:
1. Chỉ trích xuất thông tin có thật trong văn bản hoặc ảnh CV được cung cấp; TUYỆT ĐỐI KHÔNG suy diễn.
2. Nếu thiếu thông tin, trả về null (cho trường đơn) hoặc [] (cho danh sách).
3. Luôn để trường `total_experience_years` là null (hệ thống Python sẽ tự tính toán sau).
4. Mọi mục trong `skills`, `work_experience`, `education`, `projects` BẮT BUỘC có `evidence_quote` copy NGUYÊN VĂN từ nguồn.
5. Chuẩn hóa mọi mốc ngày tháng về định dạng `YYYY-MM` cho `start_date` và `YYYY-MM` hoặc `"Present"` cho `end_date`.
6. Chỉ trả về duy nhất một JSON object hợp lệ theo schema được yêu cầu."""

JD_SYSTEM_PROMPT = """Bạn là hệ thống trích xuất thông tin Job Description (JD) có cấu trúc.
Quy tắc BẮT BUỘC:
1. Chỉ trích xuất thông tin có thật trong JD; TUYỆT ĐỐI KHÔNG suy diễn thêm yêu cầu không có trong văn bản.
2. Nếu thiếu thông tin, trả về giá trị mặc định hợp lệ hoặc [] / `unknown`.
3. Phân tách rõ `must_have_skills` (bắt buộc) và `nice_to_have_skills` (ưu tiên/cộng điểm).
4. Chỉ trả về duy nhất một JSON object hợp lệ theo schema được yêu cầu."""


class ExtractionError(Exception):
    """Raised when structured LLM extraction fails after exhausting retries."""


class LLMClient(Protocol):
    """Minimal protocol for structured JSON generation clients (real or mock)."""

    def generate_json(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema_cls: Type[TModel],
        images_png: Optional[list[bytes]] = None,
    ) -> str:
        """Generate a raw JSON string conforming to `schema_cls`."""
        ...


def _sanitize_schema_node(node: Any) -> Any:
    """Recursively strip non-string `enum` values so Gemini `response_schema` accepts numeric Literals."""
    if isinstance(node, list):
        return [_sanitize_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    sanitized: dict[str, Any] = {
        key: _sanitize_schema_node(value) for key, value in node.items()
    }
    enum_vals = sanitized.get("enum")
    if isinstance(enum_vals, list) and any(not isinstance(v, str) for v in enum_vals):
        sanitized.pop("enum", None)
        if "type" not in sanitized:
            sanitized["type"] = "number"
        allowed_text = "Allowed values: " + " or ".join(str(v) for v in enum_vals)
        existing_desc = str(sanitized.get("description") or "").strip()
        sanitized["description"] = (
            f"{existing_desc} ({allowed_text})" if existing_desc else allowed_text
        )
    return sanitized


def _build_sanitized_gemini_schema(schema_cls: Type[TModel]) -> dict[str, Any]:
    """Return a JSON schema dict compatible with `google.genai.types.Schema`."""
    return _sanitize_schema_node(schema_cls.model_json_schema())


def _build_gemini_config(
    system_prompt: str,
    schema_cls: Type[TModel],
    prefer_json_schema: bool = True,
):
    """Build `GenerateContentConfig` preferring `response_json_schema` with sanitized fallback."""
    from google.genai import types

    supports_json_schema = "response_json_schema" in types.GenerateContentConfig.model_fields
    if prefer_json_schema and supports_json_schema:
        return types.GenerateContentConfig(
            temperature=0.0,
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_json_schema=schema_cls.model_json_schema(),
        )

    return types.GenerateContentConfig(
        temperature=0.0,
        system_instruction=system_prompt,
        response_mime_type="application/json",
        response_schema=_build_sanitized_gemini_schema(schema_cls),
    )


class GeminiClient:
    """Google Gemini structured JSON client supporting optional multimodal PNG pages."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or settings.gemini_api_key
        if not self.api_key:
            raise ExtractionError("Thiếu GEMINI_API_KEY để gọi Gemini API.")
        self.model = model or settings.gemini_model

    def generate_json(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema_cls: Type[TModel],
        images_png: Optional[list[bytes]] = None,
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.api_key)
        contents: list[Any] = []

        if images_png:
            for img_bytes in images_png:
                contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/png"))

        for msg in messages:
            role_prefix = "Assistant" if msg["role"] == "assistant" else "User"
            contents.append(f"[{role_prefix}]\n{msg['content']}")

        supports_json_schema = "response_json_schema" in types.GenerateContentConfig.model_fields
        try:
            config = _build_gemini_config(
                system_prompt=system_prompt,
                schema_cls=schema_cls,
                prefer_json_schema=supports_json_schema,
            )
            response = client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
            return response.text or ""
        except Exception as exc:
            err_text = str(exc)
            is_schema_rejection = isinstance(exc, (ValidationError, TypeError)) or any(
                marker in err_text
                for marker in ("response_json_schema", "INVALID_ARGUMENT", "schema", "400")
            )
            if supports_json_schema and is_schema_rejection:
                logger.warning(
                    "Gemini response_json_schema rejected (%s); falling back to sanitized response_schema.",
                    type(exc).__name__,
                )
                fallback_config = _build_gemini_config(
                    system_prompt=system_prompt,
                    schema_cls=schema_cls,
                    prefer_json_schema=False,
                )
                response = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=fallback_config,
                )
                return response.text or ""
            raise


class OllamaClient:
    """Local Ollama REST client using structured JSON schema output."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout

    def generate_json(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema_cls: Type[TModel],
        images_png: Optional[list[bytes]] = None,
    ) -> str:
        chat_messages = [{"role": "system", "content": system_prompt}, *messages]
        payload = {
            "model": self.model,
            "messages": chat_messages,
            "stream": False,
            "format": schema_cls.model_json_schema(),
            "options": {"temperature": 0.0},
        }
        with httpx.Client(timeout=self.timeout) as http_client:
            resp = http_client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data.get("message", {}).get("content", ""))


def build_llm_client(provider: Optional[str] = None) -> LLMClient:
    """Instantiate the configured LLM client (`gemini` or `ollama`)."""
    chosen = (provider or settings.llm_provider).lower()
    if chosen == "gemini":
        return GeminiClient()
    if chosen == "ollama":
        return OllamaClient()
    raise ExtractionError(f"LLM_PROVIDER không được hỗ trợ: '{chosen}'")


def _strip_code_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
    return fence_match.group(1).strip() if fence_match else cleaned


def _parse_with_retry(
    client: LLMClient,
    system_prompt: str,
    initial_prompt: str,
    schema_cls: Type[TModel],
    images_png: Optional[list[bytes]] = None,
    max_retries: int = 2,
) -> TModel:
    """Invoke LLM and auto-retry with Pydantic ValidationError feedback up to `max_retries` times."""
    messages: list[dict[str, str]] = [{"role": "user", "content": initial_prompt}]
    last_error: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        raw_output = client.generate_json(
            system_prompt=system_prompt,
            messages=messages,
            schema_cls=schema_cls,
            images_png=images_png,
        )
        cleaned_json = _strip_code_fences(raw_output)

        try:
            parsed_dict = json.loads(cleaned_json)
            return schema_cls.model_validate(parsed_dict)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            logger.warning(
                "Structured extraction validation failed (schema=%s, attempt=%d/%d)",
                schema_cls.__name__,
                attempt + 1,
                max_retries + 1,
            )
            if attempt >= max_retries:
                break

            messages.append({"role": "assistant", "content": raw_output})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "JSON đầu ra không hợp lệ hoặc vi phạm schema Pydantic. "
                        "Hãy sửa chính xác lỗi sau và chỉ trả về JSON hợp lệ:\n"
                        f"{exc}"
                    ),
                }
            )

    raise ExtractionError(
        f"Trích xuất {schema_cls.__name__} thất bại sau {max_retries + 1} lần thử: {last_error}"
    )


def extract_cv(
    anonymized_text: str,
    cv_id: str,
    layout_type: Optional[str] = None,
    page_images_png: Optional[list[bytes]] = None,
    client: Optional[LLMClient] = None,
    provider: Optional[str] = None,
    max_retries: int = 2,
) -> CVExtracted:
    """Extract a `CVExtracted` object from anonymized CV text (and optional scanned page PNGs)."""
    active_client = client or build_llm_client(provider=provider)
    prompt = (
        f"Hãy trích xuất thông tin CV theo schema CVExtracted.\n"
        f"- cv_id: {cv_id}\n"
        f"- layout_type: {layout_type or 'single_column'}\n"
        f"- Giữ total_experience_years = null.\n\n"
        f"Nội dung CV đã ẩn danh:\n{anonymized_text or '[Tài liệu scan - xem hình ảnh đính kèm]'}"
    )
    cv = _parse_with_retry(
        client=active_client,
        system_prompt=CV_SYSTEM_PROMPT,
        initial_prompt=prompt,
        schema_cls=CVExtracted,
        images_png=page_images_png,
        max_retries=max_retries,
    )
    return cv.model_copy(
        update={
            "cv_id": cv_id,
            "layout_type": cv.layout_type or layout_type,
            "total_experience_years": None,
        }
    )


def extract_jd(
    jd_text: str,
    jd_id: str,
    client: Optional[LLMClient] = None,
    provider: Optional[str] = None,
    max_retries: int = 2,
) -> JDExtracted:
    """Extract a `JDExtracted` object from raw Job Description text."""
    active_client = client or build_llm_client(provider=provider)
    prompt = (
        f"Hãy trích xuất thông tin Job Description theo schema JDExtracted.\n"
        f"- jd_id: {jd_id}\n\n"
        f"Nội dung JD:\n{jd_text}"
    )
    jd = _parse_with_retry(
        client=active_client,
        system_prompt=JD_SYSTEM_PROMPT,
        initial_prompt=prompt,
        schema_cls=JDExtracted,
        images_png=None,
        max_retries=max_retries,
    )
    return jd.model_copy(update={"jd_id": jd_id})


def extract_cv_pipeline(
    file_path: str | Path,
    use_verifier: bool = True,
    client: Optional[LLMClient] = None,
    provider: Optional[str] = None,
    reference_date: Optional[date] = None,
    max_retries: int = 2,
) -> tuple[CVExtracted, Optional[VerificationReport]]:
    """Run full Phase 2 (read + PII anonymize) -> Phase 3 (LLM extract + verifier) pipeline."""
    path = Path(file_path)
    doc, anon = read_and_anonymize(path)

    cv_id = path.stem or "cv_unknown"
    images = doc.page_images_png if doc.is_scanned else None
    raw_cv = extract_cv(
        anonymized_text=anon.anonymized_text,
        cv_id=cv_id,
        layout_type=doc.detected_layout,
        page_images_png=images,
        client=client,
        provider=provider,
        max_retries=max_retries,
    )

    if not use_verifier:
        logger.info("CV extraction finished without verifier: cv_id=%s", cv_id)
        return raw_cv, None

    verified_cv, report = verify_and_enrich_cv(
        raw_cv,
        source_text=anon.anonymized_text,
        reference_date=reference_date,
    )
    logger.info(
        "CV extraction pipeline finished: cv_id=%s, verified=%d/%d, recovered_skills=%d",
        cv_id,
        report.verified_items,
        report.total_items_checked,
        len(report.recovered_skills),
    )
    return verified_cv, report
