"""CLI tool to run Phase 2 (PII) + Phase 3 (LLM extraction & verification) on a single CV file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.extractor.llm_parser import extract_cv_pipeline  # noqa: E402


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trích xuất CV có cấu trúc từ PDF/DOCX qua Phase 2 + Phase 3."
    )
    parser.add_argument(
        "--file",
        type=Path,
        required=True,
        help="Đường dẫn tới file CV (.pdf hoặc .docx).",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        default=None,
        help="Ghi đè LLM_PROVIDER trong .env (gemini hoặc ollama).",
    )
    parser.add_argument(
        "--no-verifier",
        action="store_true",
        help="Tắt lớp kiểm chứng Python (chỉ xuất kết quả Raw LLM).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    cv, report = extract_cv_pipeline(
        file_path=args.file,
        use_verifier=not args.no_verifier,
        provider=args.provider,
    )

    print("=== CVExtracted JSON ===")
    print(cv.model_dump_json(indent=2))

    if report is not None:
        print("\n=== VerificationReport ===")
        print(report.model_dump_json(indent=2))
    else:
        print("\n[INFO] Đã bỏ qua Verifier (--no-verifier).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
