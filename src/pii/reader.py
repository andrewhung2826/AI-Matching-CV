"""Layout-aware PDF and DOCX document reader with scanned-page detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import docx
import pymupdf
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

SCANNED_CHAR_THRESHOLD = 50.0
RENDER_DPI = 150


class DocumentReadError(Exception):
    """Raised when a document cannot be read, parsed, or has an unsupported format."""


class DocumentContent(BaseModel):
    """Structured output returned by reading a PDF or DOCX document."""

    source_path: str
    file_type: Literal["pdf", "docx"]
    raw_text: str
    page_count: int = Field(..., ge=0)
    is_scanned: bool
    detected_layout: Literal["single_column", "two_column", "scanned"]
    page_images_png: list[bytes] = Field(default_factory=list)


@dataclass(frozen=True)
class _TextBlock:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


def _find_two_column_gutter(
    blocks: list[_TextBlock],
    page_width: float,
) -> tuple[bool, list[_TextBlock], list[_TextBlock], list[_TextBlock], list[_TextBlock]]:
    """Detect a vertical gutter separating left and right columns on a PDF page.

    Returns:
        (is_two_column, headers, left_col, right_col, footers)
    """
    if page_width <= 0 or len(blocks) < 2:
        return False, [], [], [], []

    total_chars = sum(len(b.text) for b in blocks)
    best_result: tuple[
        float,
        list[_TextBlock],
        list[_TextBlock],
        list[_TextBlock],
        list[_TextBlock],
    ] | None = None

    # Scan candidate vertical gutter positions in the middle 40% of the page
    step = max(4.0, page_width / 80.0)
    x = 0.30 * page_width
    while x <= 0.70 * page_width:
        left = [b for b in blocks if b.x1 <= x + 2.0]
        right = [b for b in blocks if b.x0 >= x - 2.0]
        crossing = [b for b in blocks if b.x0 < x - 2.0 and b.x1 > x + 2.0]

        if left and right:
            col_top = min(b.y0 for b in left + right)
            col_bottom = max(b.y1 for b in left + right)

            # Classify crossing blocks strictly above/below the columns as headers/footers
            headers: list[_TextBlock] = []
            footers: list[_TextBlock] = []
            body_crossing = False
            for blk in crossing:
                if blk.y1 <= col_top + 6.0:
                    headers.append(blk)
                elif blk.y0 >= col_bottom - 6.0:
                    footers.append(blk)
                else:
                    body_crossing = True
                    break

            if not body_crossing:
                left_max_x = max(b.x1 for b in left)
                right_min_x = min(b.x0 for b in right)
                gutter_width = right_min_x - left_max_x

                left_y0, left_y1 = min(b.y0 for b in left), max(b.y1 for b in left)
                right_y0, right_y1 = min(b.y0 for b in right), max(b.y1 for b in right)
                vertical_overlap = min(left_y1, right_y1) - max(left_y0, right_y0)

                col_chars = sum(len(b.text) for b in left + right)
                left_chars = sum(len(b.text) for b in left)
                right_chars = sum(len(b.text) for b in right)
                balanced_columns = (
                    col_chars > 0
                    and left_chars >= 0.15 * col_chars
                    and right_chars >= 0.15 * col_chars
                )
                if (
                    gutter_width >= 6.0
                    and vertical_overlap > 0.0
                    and balanced_columns
                    and (total_chars == 0 or col_chars >= 0.35 * total_chars)
                ):
                    center_penalty = abs(x - 0.5 * page_width) * 0.1
                    score = gutter_width + min(len(left), len(right)) * 10.0 - center_penalty
                    if best_result is None or score > best_result[0]:
                        best_result = (score, headers, left, right, footers)
        x += step

    if best_result is None:
        return False, [], [], [], []

    _, headers, left_col, right_col, footers = best_result
    headers = sorted(headers, key=lambda b: (round(b.y0, 1), b.x0))
    left_col = sorted(left_col, key=lambda b: (round(b.y0, 1), b.x0))
    right_col = sorted(right_col, key=lambda b: (round(b.y0, 1), b.x0))
    footers = sorted(footers, key=lambda b: (round(b.y0, 1), b.x0))
    return True, headers, left_col, right_col, footers


def _extract_pdf_page_text(page: pymupdf.Page) -> tuple[str, bool]:
    """Extract ordered text from a PDF page and report whether it uses 2-column layout."""
    raw_blocks = page.get_text("blocks")
    text_blocks: list[_TextBlock] = []
    for blk in raw_blocks:
        # blk format: (x0, y0, x1, y1, text, block_no, block_type)
        if len(blk) >= 7 and blk[6] == 0:
            cleaned = str(blk[4]).strip()
            if cleaned:
                text_blocks.append(
                    _TextBlock(
                        x0=float(blk[0]),
                        y0=float(blk[1]),
                        x1=float(blk[2]),
                        y1=float(blk[3]),
                        text=cleaned,
                    )
                )

    if not text_blocks:
        return "", False

    is_two_col, headers, left_col, right_col, footers = _find_two_column_gutter(
        text_blocks,
        float(page.rect.width),
    )

    if is_two_col:
        ordered = headers + left_col + right_col + footers
    else:
        ordered = sorted(text_blocks, key=lambda b: (round(b.y0, 1), b.x0))

    page_text = "\n".join(b.text for b in ordered)
    return page_text, is_two_col


def _read_pdf(path: Path, render_images: bool) -> DocumentContent:
    """Read a PDF file preserving two-column reading order and detecting scanned pages."""
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise DocumentReadError(f"Không thể mở file PDF: {exc}") from exc

    try:
        if doc.needs_pass:
            raise DocumentReadError("File PDF được bảo vệ bằng mật khẩu.")

        page_count = doc.page_count
        if page_count == 0:
            raise DocumentReadError("File PDF không có trang nào.")

        page_texts: list[str] = []
        any_two_column = False

        for page in doc:
            txt, is_two_col = _extract_pdf_page_text(page)
            page_texts.append(txt)
            if is_two_col:
                any_two_column = True

        total_chars = sum(len(t.strip()) for t in page_texts)
        avg_chars = total_chars / page_count
        is_scanned = avg_chars < SCANNED_CHAR_THRESHOLD

        if is_scanned:
            detected_layout: Literal["single_column", "two_column", "scanned"] = "scanned"
        elif any_two_column:
            detected_layout = "two_column"
        else:
            detected_layout = "single_column"

        page_images: list[bytes] = []
        if is_scanned or render_images:
            for page in doc:
                pix = page.get_pixmap(dpi=RENDER_DPI)
                page_images.append(pix.tobytes("png"))

        raw_text = "\n\n".join(t for t in page_texts if t).strip()
    except DocumentReadError:
        raise
    except Exception as exc:
        raise DocumentReadError(f"Lỗi khi phân tích nội dung PDF: {exc}") from exc
    finally:
        doc.close()

    logger.info(
        "Read PDF document: pages=%d, layout=%s, is_scanned=%s, images_rendered=%d",
        page_count,
        detected_layout,
        is_scanned,
        len(page_images),
    )

    return DocumentContent(
        source_path=str(path),
        file_type="pdf",
        raw_text=raw_text,
        page_count=page_count,
        is_scanned=is_scanned,
        detected_layout=detected_layout,
        page_images_png=page_images,
    )


def _iter_docx_blocks(doc: DocxDocument) -> list[str]:
    """Yield paragraph and table text in exact document order."""
    chunks: list[str] = []
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            text = Paragraph(child, doc).text.strip()
            if text:
                chunks.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            for row in table.rows:
                seen_cells: set[int] = set()
                row_values: list[str] = []
                for cell in row.cells:
                    cell_id = id(cell._tc)
                    if cell_id in seen_cells:
                        continue
                    seen_cells.add(cell_id)
                    cell_text = " ".join(
                        p.text.strip() for p in cell.paragraphs if p.text.strip()
                    ).strip()
                    if cell_text:
                        row_values.append(cell_text)
                if row_values:
                    chunks.append(" | ".join(row_values))
    return chunks


def _read_docx(path: Path) -> DocumentContent:
    """Read a DOCX file extracting paragraphs and tables in appearance order."""
    try:
        doc = docx.Document(str(path))
        chunks = _iter_docx_blocks(doc)
    except Exception as exc:
        raise DocumentReadError(f"Không thể đọc file DOCX bị hỏng hoặc không hợp lệ: {exc}") from exc

    raw_text = "\n".join(chunks).strip()
    logger.info(
        "Read DOCX document: blocks=%d, layout=single_column",
        len(chunks),
    )

    return DocumentContent(
        source_path=str(path),
        file_type="docx",
        raw_text=raw_text,
        page_count=1,
        is_scanned=False,
        detected_layout="single_column",
        page_images_png=[],
    )


def read_document(
    file_path: str | Path,
    render_images: bool = False,
) -> DocumentContent:
    """Read a PDF or DOCX CV file and return structured layout-aware content."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise DocumentReadError(f"File không tồn tại: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path, render_images=render_images)
    if suffix == ".docx":
        return _read_docx(path)

    raise DocumentReadError(f"Định dạng file không được hỗ trợ: '{suffix}' (chỉ hỗ trợ .pdf, .docx)")
