"""Unit and integration tests for Phase 2 document reader and PII anonymizer."""

from __future__ import annotations

import logging
from pathlib import Path

import docx
import pymupdf
import pytest

from src.pii.anonymizer import anonymize_text, read_and_anonymize
from src.pii.reader import DocumentReadError, read_document


def _create_two_column_pdf(pdf_path: Path) -> None:
    """Create a real two-column PDF with left skills and right work experience."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    # Full-width header
    page.insert_textbox(
        pymupdf.Rect(40, 30, 555, 70),
        "NGUYEN VAN AN - CURRICULUM VITAE",
        fontsize=14,
    )

    # Left column (x: 40..250) -> Skills
    page.insert_textbox(
        pymupdf.Rect(40, 100, 250, 220),
        "SKILLS\nPython\nFastAPI\nPostgreSQL",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(40, 240, 250, 340),
        "CERTIFICATIONS\nAWS Cloud Practitioner",
        fontsize=11,
    )

    # Right column (x: 310..555) -> Experience
    page.insert_textbox(
        pymupdf.Rect(310, 100, 555, 240),
        "WORK EXPERIENCE\nSenior ML Engineer at TechCorp\n2021 - 2024\nBuilt CV-JD matching system",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(310, 260, 555, 360),
        "PROJECTS\nIntelligent Recruitment Pipeline",
        fontsize=11,
    )

    doc.save(pdf_path)
    doc.close()


def _create_scanned_pdf(pdf_path: Path) -> None:
    """Create a PDF containing an embedded raster image and no extractable text."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=500)
    # Create a tiny in-memory PNG pixmap and insert it into the page
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
    pix.clear_with(240)
    page.insert_image(pymupdf.Rect(50, 50, 350, 450), stream=pix.tobytes("png"))
    doc.save(pdf_path)
    doc.close()


def test_read_two_column_pdf_preserves_column_order(tmp_path: Path) -> None:
    pdf_path = tmp_path / "two_col.pdf"
    _create_two_column_pdf(pdf_path)

    doc = read_document(pdf_path)

    assert doc.file_type == "pdf"
    assert doc.page_count == 1
    assert doc.is_scanned is False
    assert doc.detected_layout == "two_column"
    assert doc.page_images_png == []

    # Entire left column must appear before right column
    idx_skills = doc.raw_text.index("SKILLS")
    idx_cert = doc.raw_text.index("AWS Cloud Practitioner")
    idx_exp = doc.raw_text.index("WORK EXPERIENCE")
    idx_proj = doc.raw_text.index("PROJECTS")

    assert idx_skills < idx_cert < idx_exp < idx_proj


def test_read_scanned_pdf_triggers_image_rendering(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scanned.pdf"
    _create_scanned_pdf(pdf_path)

    doc = read_document(pdf_path)

    assert doc.file_type == "pdf"
    assert doc.is_scanned is True
    assert doc.detected_layout == "scanned"
    assert len(doc.page_images_png) == 1
    assert doc.page_images_png[0].startswith(b"\x89PNG")


def test_read_corrupted_unsupported_and_missing_files_raise_error(tmp_path: Path) -> None:
    corrupted_pdf = tmp_path / "broken.pdf"
    corrupted_pdf.write_bytes(b"not a valid pdf header")
    with pytest.raises(DocumentReadError):
        read_document(corrupted_pdf)

    txt_file = tmp_path / "resume.txt"
    txt_file.write_text("Plain text CV", encoding="utf-8")
    with pytest.raises(DocumentReadError):
        read_document(txt_file)

    with pytest.raises(DocumentReadError):
        read_document(tmp_path / "does_not_exist.pdf")


def test_read_docx_extracts_paragraphs_and_tables_in_order(tmp_path: Path) -> None:
    docx_path = tmp_path / "cv_sample.docx"
    document = docx.Document()
    document.add_paragraph("Họ và tên: Trần Thị Bích")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Kỹ năng"
    table.cell(0, 1).text = "Python, SQL"
    table.cell(1, 0).text = "Công cụ"
    table.cell(1, 1).text = "Docker, FastAPI"
    document.add_paragraph("Kinh nghiệm làm việc tại ABC Corp")
    document.save(str(docx_path))

    doc = read_document(docx_path)

    assert doc.file_type == "docx"
    assert doc.is_scanned is False
    assert "Họ và tên: Trần Thị Bích" in doc.raw_text
    assert "Python, SQL" in doc.raw_text
    assert "Docker, FastAPI" in doc.raw_text
    assert "Kinh nghiệm làm việc tại ABC Corp" in doc.raw_text

    # Verify document order: top paragraph -> table -> bottom paragraph
    assert (
        doc.raw_text.index("Trần Thị Bích")
        < doc.raw_text.index("Python, SQL")
        < doc.raw_text.index("ABC Corp")
    )


def test_anonymize_vietnamese_and_english_pii_preserves_tech_traps() -> None:
    raw_cv = (
        "Nguyễn Thị Minh Anh\n"
        "Senior Fullstack Engineer\n"
        "SĐT: +84 912 345 678 | Email: minh.anh@example.vn\n"
        "GitHub: https://github.com/minhanh-dev | LinkedIn: www.linkedin.com/in/minh-anh\n"
        "Địa chỉ: 123 Nguyễn Trãi, Thanh Xuân, Hà Nội\n"
        "Ngày sinh: 15/08/2000 | CCCD: 001200012345\n"
        "Kinh nghiệm:\n"
        "- Software Engineer (2021 - 2024): Xây dựng hệ thống với Node.js, React.js, Next.js, ASP.NET.\n"
        "- Tháng 2022/05 triển khai microservice, GPA: 3.8/4.0\n"
    )

    result = anonymize_text(raw_cv)

    assert result.has_pii is True
    assert result.pii_counts["name"] >= 1
    assert result.pii_counts["phone"] == 1
    assert result.pii_counts["email"] == 1
    assert result.pii_counts["url"] == 2
    assert result.pii_counts["address"] == 1
    assert result.pii_counts["id_number"] == 1
    assert result.pii_counts["dob"] == 1

    # Raw PII must be removed
    for secret in (
        "Nguyễn Thị Minh Anh",
        "+84 912 345 678",
        "minh.anh@example.vn",
        "https://github.com/minhanh-dev",
        "www.linkedin.com/in/minh-anh",
        "123 Nguyễn Trãi, Thanh Xuân, Hà Nội",
        "15/08/2000",
        "001200012345",
    ):
        assert secret not in result.anonymized_text

    # Placeholders and non-PII labels/tech terms must remain intact
    for expected in (
        "[NAME]",
        "Senior Fullstack Engineer",
        "[PHONE]",
        "[EMAIL]",
        "[URL]",
        "Địa chỉ: [ADDRESS]",
        "Ngày sinh: [DOB]",
        "CCCD: [ID_NUMBER]",
        "2021 - 2024",
        "2022/05",
        "Node.js",
        "React.js",
        "Next.js",
        "ASP.NET",
        "GPA: 3.8/4.0",
    ):
        assert expected in result.anonymized_text


def test_read_and_anonymize_never_logs_raw_pii(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    docx_path = tmp_path / "candidate_cv.docx"
    document = docx.Document()
    document.add_paragraph("Phạm Hoàng Nam")
    document.add_paragraph("Email: hoangnam.secret@gmail.com")
    document.add_paragraph("Phone: 0987 654 321")
    document.add_paragraph("Address: 45 Lê Lợi, Quận 1, TP. Hồ Chí Minh")
    document.save(str(docx_path))

    with caplog.at_level(logging.DEBUG, logger="src.pii"):
        doc, anon = read_and_anonymize(docx_path)

    assert doc.file_type == "docx"
    assert anon.has_pii is True
    assert "[NAME]" in anon.anonymized_text
    assert "[EMAIL]" in anon.anonymized_text
    assert "[PHONE]" in anon.anonymized_text
    assert "[ADDRESS]" in anon.anonymized_text

    for secret in (
        "Phạm Hoàng Nam",
        "hoangnam.secret@gmail.com",
        "0987 654 321",
        "45 Lê Lợi, Quận 1, TP. Hồ Chí Minh",
    ):
        assert secret not in caplog.text


def test_anonymize_dash_title_unspaced_84_phone_and_dob_count() -> None:
    cv_en = (
        "NGUYEN VAN AN - CURRICULUM VITAE\n"
        "Phone: 84912345678\n"
        "DOB: 1999-04-20\n"
    )
    res_en = anonymize_text(cv_en)
    assert "[NAME] - CURRICULUM VITAE" in res_en.anonymized_text
    assert "84912345678" not in res_en.anonymized_text
    assert "Phone: [PHONE]" in res_en.anonymized_text
    assert "DOB: [DOB]" in res_en.anonymized_text
    assert res_en.pii_counts["name"] == 1
    assert res_en.pii_counts["phone"] == 1
    assert res_en.pii_counts["dob"] == 1
    assert res_en.has_pii is True

    cv_vi = "Nguyễn Văn An - Backend Developer\nKinh nghiệm làm việc: 3 năm Python"
    res_vi = anonymize_text(cv_vi)
    assert "[NAME] - Backend Developer" in res_vi.anonymized_text
    assert res_vi.pii_counts["name"] == 1

    # Ensure DOB alone sets has_pii=True and increments pii_counts["dob"]
    dob_only = anonymize_text("Ngày sinh: 15/08/2003\nKỹ năng: Python")
    assert dob_only.pii_counts["dob"] == 1
    assert dob_only.has_pii is True


def test_single_column_pdf_with_right_aligned_dates_not_misclassified(tmp_path: Path) -> None:
    pdf_path = tmp_path / "single_col_dates.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    page.insert_textbox(
        pymupdf.Rect(40, 40, 450, 75),
        "WORK EXPERIENCE",
        fontsize=13,
    )
    page.insert_textbox(
        pymupdf.Rect(40, 90, 430, 175),
        "Senior Backend Engineer at Acme Corp\nDesigned microservices with Python, FastAPI, Docker, and PostgreSQL.",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(470, 90, 560, 115),
        "2021 - 2024",
        fontsize=10,
    )
    page.insert_textbox(
        pymupdf.Rect(40, 195, 430, 280),
        "Software Engineer at Beta Studio\nDeveloped REST APIs, automated CI/CD pipelines, and unit test suites.",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(470, 195, 560, 220),
        "2019 - 2021",
        fontsize=10,
    )
    doc.save(pdf_path)
    doc.close()

    parsed = read_document(pdf_path)
    assert parsed.detected_layout == "single_column"
    assert parsed.is_scanned is False


def test_anonymize_numbered_name_prefix_on_top_lines() -> None:
    res_dot = anonymize_text("27. Nguyễn Quốc Hùng\nSenior AI Engineer\nSkills: Python")
    assert "Nguyễn Quốc Hùng" not in res_dot.anonymized_text
    assert "27. [NAME]" in res_dot.anonymized_text
    assert "Senior AI Engineer" in res_dot.anonymized_text
    assert res_dot.pii_counts["name"] == 1

    res_paren = anonymize_text("1) Nguyễn Quốc Hùng - Backend Developer\nSkills: FastAPI")
    assert "Nguyễn Quốc Hùng" not in res_paren.anonymized_text
    assert "1) [NAME] - Backend Developer" in res_paren.anonymized_text
    assert res_paren.pii_counts["name"] == 1

    res_non_name = anonymize_text("1. Software Engineer\nBuilt Python APIs")
    assert "[NAME]" not in res_non_name.anonymized_text
    assert res_non_name.pii_counts["name"] == 0

