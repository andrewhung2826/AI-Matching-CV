"""Multi-layer PII detection and anonymization for Vietnamese and English CVs."""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

from pydantic import BaseModel, Field

from src.pii.reader import DocumentContent, read_document

logger = logging.getLogger(__name__)

# Email addresses
EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Explicit URLs and social/portfolio links (avoid matching tech terms like Node.js, ASP.NET)
URL_SCHEME_PATTERN = re.compile(
    r"https?://[^\s<>()\[\]{}\"']+",
    re.IGNORECASE,
)
URL_WWW_PATTERN = re.compile(
    r"\bwww\.[^\s<>()\[\]{}\"']+",
    re.IGNORECASE,
)
URL_SOCIAL_OR_DOMAIN_PATTERN = re.compile(
    r"\b(?:[a-z0-9\-]+\.)*(?:"
    r"linkedin\.com|github\.com|github\.io|gitlab\.com|bitbucket\.org|"
    r"facebook\.com|fb\.com|behance\.net|dribbble\.com|kaggle\.com|"
    r"instagram\.com|twitter\.com|x\.com|medium\.com|t\.me"
    r")(?:/[^\s<>()\[\]{}\"']*)?"
    r"|"
    r"\b[a-z0-9][a-z0-9\-]{1,61}\.(?:com|vn|com\.vn|net\.vn|org\.vn|edu\.vn|dev|me|site|xyz|info)"
    r"(?:/[^\s<>()\[\]{}\"']*)?",
    re.IGNORECASE,
)

# Labeled Date of Birth
DOB_PATTERN = re.compile(
    r"(?P<label>(?:Ngày\s*sinh|Sinh\s*ngày|Năm\s*sinh|Date\s*of\s*Birth|Birth\s*Date|D\.?O\.?B\.?|Birthday)\s*[:\-–]\s*)"
    r"(?P<value>(?:\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}|\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}))",
    re.IGNORECASE,
)

# Labeled National ID / CCCD / CMND / Passport
ID_NUMBER_PATTERN = re.compile(
    r"(?P<label>(?:Số\s*CCCD|Số\s*CMND|CCCD|CMND|Căn\s*cước\s*công\s*dân|Chứng\s*minh\s*nhân\s*dân|Passport(?:\s*No\.?)?|National\s*ID|ID\s*(?:Number|No\.?))\s*[:\-–#]\s*)"
    r"(?P<value>[A-Z0-9][A-Z0-9\-\s]{5,18}[A-Z0-9]|\d{8,12})",
    re.IGNORECASE,
)

# Broad phone candidate pattern; filtered rigorously by `_is_valid_phone`
PHONE_CANDIDATE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\(\+?\d{1,4}\)|\+\d{1,3}|0\d{1,3}|84|\d{3})"
    r"(?:[\s.\-]?\(?\d{2,4}\)?){1,4}(?!\w)"
    r"|(?<!\w)\+\d{9,14}(?!\w)"
)

# Labeled Address / Location
ADDRESS_PATTERN = re.compile(
    r"(?P<label>(?:Địa\s*chỉ(?:\s*hiện\s*tại|\s*thường\s*trú)?|Chỗ\s*ở\s*hiện\s*tại|Nơi\s*ở|Current\s*Address|Home\s*Address|Permanent\s*Address|Address|Location|Residence)\s*[:\-–]\s*)"
    r"(?P<value>[^\r\n]+)",
    re.IGNORECASE,
)

# Labeled Candidate Name (guard against Company/Project/School Name)
LABELED_NAME_PATTERN = re.compile(
    r"(?<!Company\s)(?<!Project\s)(?<!Product\s)(?<!School\s)(?<!University\s)(?<!Team\s)(?<!File\s)"
    r"(?P<label>(?:Họ\s*và\s*tên|Họ\s*tên|Họ\s*&\s*tên|Full\s*Name|Candidate\s*Name|Applicant\s*Name|Name)\s*[:\-–]\s*)"
    r"(?P<value>[^\r\n|•·]+)",
    re.IGNORECASE,
)

# Non-name CV headers and common job/tech keywords used to avoid false-positive top-line name detection
NON_NAME_HEADINGS = {
    "curriculum vitae",
    "resume",
    "cv",
    "profile",
    "personal profile",
    "summary",
    "professional summary",
    "career objective",
    "objective",
    "about me",
    "contact",
    "contact information",
    "personal information",
    "thông tin cá nhân",
    "thông tin liên hệ",
    "sơ yếu lý lịch",
    "mục tiêu nghề nghiệp",
    "tóm tắt",
    "giới thiệu",
    "kinh nghiệm làm việc",
    "kinh nghiệm",
    "học vấn",
    "kỹ năng",
    "kỹ năng chuyên môn",
    "dự án",
    "chứng chỉ",
    "hoạt động",
    "giải thưởng",
    "mục tiêu",
    "work experience",
    "experience",
    "education",
    "skills",
    "technical skills",
    "projects",
    "certifications",
}

NON_NAME_TOKENS = {
    "engineer",
    "developer",
    "scientist",
    "analyst",
    "manager",
    "director",
    "architect",
    "designer",
    "intern",
    "consultant",
    "specialist",
    "lead",
    "leader",
    "senior",
    "junior",
    "fresher",
    "staff",
    "principal",
    "associate",
    "coordinator",
    "executive",
    "officer",
    "administrator",
    "devops",
    "backend",
    "frontend",
    "fullstack",
    "software",
    "data",
    "machine",
    "learning",
    "artificial",
    "intelligence",
    "cloud",
    "mobile",
    "web",
    "qa",
    "tester",
    "product",
    "project",
    "business",
    "marketing",
    "sales",
    "recruitment",
    "python",
    "java",
    "react",
    "node",
    "curriculum",
    "vitae",
    "resume",
    "kỹ",
    "sư",
    "lập",
    "trình",
    "viên",
    "chuyên",
    "quản",
    "lý",
    "thực",
    "tập",
    "nhân",
    "giám",
    "đốc",
    "trưởng",
    "phòng",
    "nhóm",
    "phần",
    "mềm",
    "dữ",
    "liệu",
}


class AnonymizationResult(BaseModel):
    """Result of PII detection and masking on candidate text."""

    anonymized_text: str
    pii_counts: dict[str, int] = Field(
        default_factory=lambda: {
            "email": 0,
            "phone": 0,
            "url": 0,
            "id_number": 0,
            "dob": 0,
            "address": 0,
            "name": 0,
        }
    )
    has_pii: bool = False


def _strip_trailing_url_punctuation(url: str) -> tuple[str, str]:
    trailing = ""
    while url and url[-1] in ".,;:!?)]}\"'":
        trailing = url[-1] + trailing
        url = url[:-1]
    return url, trailing


def _is_valid_phone(candidate: str) -> bool:
    """Validate candidate phone string while rejecting year ranges, versions, and dates."""
    stripped = candidate.strip()
    if not stripped or "/" in stripped or "," in stripped:
        return False

    # Reject year ranges such as "2021 - 2024" or "2019-2023"
    if re.fullmatch(r"(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}", stripped):
        return False

    # Reject ISO-like dates "2024-05-12" or "2022-05"
    if re.fullmatch(r"(?:19|20)\d{2}[-.](?:0[1-9]|1[0-2])(?:[-.](?:0[1-9]|[12]\d|3[01]))?", stripped):
        return False

    digits = re.sub(r"\D", "", stripped)
    if not (9 <= len(digits) <= 15):
        return False

    # Reject version/IP-like dotted strings unless they start with 0 or + or 84
    if "." in stripped and not (
        stripped.startswith(("0", "+", "(+", "84"))
    ):
        return False

    # Must either start with +, 0, (+, 84, (XXX), or have explicit phone separators (space/hyphen/dot)
    has_prefix = stripped.startswith(("+", "(+", "0", "84", "("))
    has_hyphen_us = bool(re.fullmatch(r"\d{3}[\s\-]\d{3}[\s\-]\d{4}", stripped))
    if not (has_prefix or has_hyphen_us):
        return False

    # Unseparated pure digits must look like VN mobile/landline (0 + 9-10 digits, or 84 + 9 digits)
    if re.fullmatch(r"\d+", stripped):
        is_vn_zero = stripped.startswith("0") and 10 <= len(digits) <= 11
        is_vn_84 = stripped.startswith("84") and len(digits) == 11
        if not (is_vn_zero or is_vn_84):
            return False

    return True


def _is_likely_person_name(text: str) -> bool:
    """Heuristic check for an unlabeled 2-5 word candidate name in top lines of a CV."""
    cleaned = text.strip()
    if not cleaned or any(ch in cleaned for ch in "[]@:/\\|•"):
        return False
    if any(ch.isdigit() for ch in cleaned):
        return False

    lowered = cleaned.lower()
    if lowered in NON_NAME_HEADINGS:
        return False

    words = cleaned.split()
    if not (2 <= len(words) <= 5):
        return False

    for word in words:
        core = word.strip(".,-")
        if not core:
            return False
        if core.lower() in NON_NAME_TOKENS:
            return False
        # Every character in a name token must be a Unicode letter or hyphen/apostrophe
        for ch in core:
            if not (ch.isalpha() or ch in "-'"):
                return False
        # Require capitalized start (Title Case or ALL CAPS)
        if not (core[0].isupper() or unicodedata.category(core[0]) == "Lu"):
            return False

    return True


def anonymize_text(text: str) -> AnonymizationResult:
    """Mask personal identifiable information in CV text across Vietnamese and English."""
    counts: dict[str, int] = {
        "email": 0,
        "phone": 0,
        "url": 0,
        "id_number": 0,
        "dob": 0,
        "address": 0,
        "name": 0,
    }

    if not text:
        return AnonymizationResult(anonymized_text="", pii_counts=counts, has_pii=False)

    masked = text

    # 1. Emails
    def _replace_email(_: re.Match[str]) -> str:
        counts["email"] += 1
        return "[EMAIL]"

    masked = EMAIL_PATTERN.sub(_replace_email, masked)

    # 2. URLs (scheme -> www -> known domains, preserving trailing punctuation)
    def _replace_url(match: re.Match[str]) -> str:
        _, trailing = _strip_trailing_url_punctuation(match.group(0))
        counts["url"] += 1
        return f"[URL]{trailing}"

    masked = URL_SCHEME_PATTERN.sub(_replace_url, masked)
    masked = URL_WWW_PATTERN.sub(_replace_url, masked)
    masked = URL_SOCIAL_OR_DOMAIN_PATTERN.sub(_replace_url, masked)

    # 3. Labeled DOB & National IDs (before phone to prevent CCCD -> [PHONE])
    def _replace_dob(match: re.Match[str]) -> str:
        counts["dob"] += 1
        return f"{match.group('label')}[DOB]"

    masked = DOB_PATTERN.sub(_replace_dob, masked)

    def _replace_id(match: re.Match[str]) -> str:
        counts["id_number"] += 1
        return f"{match.group('label')}[ID_NUMBER]"

    masked = ID_NUMBER_PATTERN.sub(_replace_id, masked)

    # 4. Phone numbers (with strict false-positive guard)
    def _replace_phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _is_valid_phone(raw):
            counts["phone"] += 1
            return "[PHONE]"
        return raw

    masked = PHONE_CANDIDATE_PATTERN.sub(_replace_phone, masked)

    # 5. Labeled addresses (stop before inline '|' / '•' separators so adjacent fields stay intact)
    def _replace_address(match: re.Match[str]) -> str:
        raw_val = match.group("value")
        # Split if inline separator precedes another field or placeholder
        split_match = re.search(r"\s*[|•·]\s*", raw_val)
        if split_match:
            addr_part = raw_val[: split_match.start()].strip()
            rest_part = raw_val[split_match.start() :]
        else:
            addr_part = raw_val.strip()
            rest_part = ""

        if not addr_part or addr_part.startswith("["):
            return match.group(0)

        counts["address"] += 1
        return f"{match.group('label')}[ADDRESS]{rest_part}"

    masked = ADDRESS_PATTERN.sub(_replace_address, masked)

    # 6a. Labeled candidate name
    def _replace_labeled_name(match: re.Match[str]) -> str:
        val = match.group("value").strip()
        if not val or val.startswith("["):
            return match.group(0)
        counts["name"] += 1
        return f"{match.group('label')}[NAME]"

    masked = LABELED_NAME_PATTERN.sub(_replace_labeled_name, masked)

    # 6b. Heuristic unlabeled name in first 3 non-empty lines
    lines = masked.splitlines()
    non_empty_checked = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        non_empty_checked += 1
        if non_empty_checked > 3:
            break

        # Skip if already contains [NAME] or labeled prefix
        if "[NAME]" in stripped:
            continue

        # Strip optional leading numbering prefix such as "27. Nguyễn Quốc Hùng" or "1) John Doe"
        num_match = re.match(r"^(\s*\d+[\.\)]\s+)(.+)$", line)
        num_prefix = num_match.group(1) if num_match else ""
        candidate_line = num_match.group(2) if num_match else line

        # Support inline headers like "Nguyen Van An | [EMAIL]" or "NGUYEN VAN AN - CURRICULUM VITAE"
        sep_match = re.search(r"\s*[|•·]\s*|\s+[-–—]\s+", candidate_line)
        if sep_match:
            prefix = candidate_line[: sep_match.start()]
            suffix = candidate_line[sep_match.start() :]
            if _is_likely_person_name(prefix):
                leading_ws = prefix[: len(prefix) - len(prefix.lstrip())]
                lines[idx] = f"{num_prefix}{leading_ws}[NAME]{suffix}"
                counts["name"] += 1
                break
        elif _is_likely_person_name(candidate_line.strip()):
            leading_ws = candidate_line[: len(candidate_line) - len(candidate_line.lstrip())]
            lines[idx] = f"{num_prefix}{leading_ws}[NAME]"
            counts["name"] += 1
            break

    masked = "\n".join(lines)
    has_pii = any(v > 0 for v in counts.values())

    logger.info(
        "PII anonymization completed: counts=%s, has_pii=%s",
        counts,
        has_pii,
    )

    return AnonymizationResult(
        anonymized_text=masked,
        pii_counts=counts,
        has_pii=has_pii,
    )


def read_and_anonymize(
    file_path: str | Path,
    render_images: bool = False,
) -> tuple[DocumentContent, AnonymizationResult]:
    """Read a PDF/DOCX document and anonymize all detected PII in its extracted text."""
    doc = read_document(file_path, render_images=render_images)
    anon = anonymize_text(doc.raw_text)
    return doc, anon
