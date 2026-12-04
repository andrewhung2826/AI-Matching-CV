"""Validate golden-test JSON annotations and compute Inter-Annotator Agreement (IAA)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal, Optional

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings  # noqa: E402
from src.schemas import CVExtracted, JDExtracted  # noqa: E402


def _format_validation_error(exc: ValidationError) -> list[str]:
    messages: list[str] = []
    for err in exc.errors():
        loc = " -> ".join(str(part) for part in err.get("loc", ())) or "<root>"
        messages.append(f"  - Trường [{loc}]: {err.get('msg')}")
    return messages


def _select_schema(payload: dict, schema_mode: Literal["cv", "jd", "auto"]):
    if schema_mode == "cv":
        return CVExtracted
    if schema_mode == "jd":
        return JDExtracted
    if "jd_id" in payload and "cv_id" not in payload:
        return JDExtracted
    return CVExtracted


def validate_json_file(
    file_path: Path,
    schema_mode: Literal["cv", "jd", "auto"] = "cv",
) -> tuple[bool, Optional[CVExtracted | JDExtracted], list[str]]:
    """Validate a single JSON file against CVExtracted or JDExtracted."""
    try:
        raw_text = file_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return False, None, [f"  - Lỗi cú pháp JSON (dòng {exc.lineno}, cột {exc.colno}): {exc.msg}"]
    except OSError as exc:
        return False, None, [f"  - Không đọc được file: {exc}"]

    if not isinstance(payload, dict):
        return False, None, ["  - Nội dung JSON gốc phải là một object (dict)."]

    schema_cls = _select_schema(payload, schema_mode)
    try:
        model = schema_cls.model_validate(payload)
        return True, model, []
    except ValidationError as exc:
        return False, None, _format_validation_error(exc)


def validate_directory(
    target_dir: Path,
    schema_mode: Literal["cv", "jd", "auto"] = "cv",
) -> int:
    """Validate every .json file in `target_dir` and print a detailed report."""
    if not target_dir.exists():
        print(f"[ERROR] Thư mục không tồn tại: {target_dir}")
        return 1

    json_files = sorted(target_dir.glob("*.json"))
    if not json_files:
        print(f"[WARN] Không tìm thấy file .json nào trong: {target_dir}")
        return 0

    passed = 0
    failed_items: list[tuple[Path, list[str]]] = []

    for json_path in json_files:
        ok, _, errors = validate_json_file(json_path, schema_mode=schema_mode)
        if ok:
            passed += 1
        else:
            failed_items.append((json_path, errors))

    print(f"\n=== KẾT QUẢ XÁC THỰC GOLDEN SET ({target_dir}) ===")
    print(f"Tổng số file : {len(json_files)}")
    print(f"Hợp lệ       : {passed}")
    print(f"Lỗi          : {len(failed_items)}")

    if failed_items:
        print("\nChi tiết các file bị lỗi:")
        for path, errs in failed_items:
            print(f"* {path.name}:")
            for err_line in errs:
                print(err_line)
        return 1

    print("\n[OK] 100% file đạt chuẩn schema.")
    return 0


def compute_skills_f1(cv_a: CVExtracted, cv_b: CVExtracted) -> float:
    """Compute case-insensitive set F1-score over extracted skill names."""
    skills_a = {s.name.strip().lower() for s in cv_a.skills if s.name.strip()}
    skills_b = {s.name.strip().lower() for s in cv_b.skills if s.name.strip()}

    if not skills_a and not skills_b:
        return 1.0
    if not skills_a or not skills_b:
        return 0.0

    intersection = len(skills_a & skills_b)
    return (2.0 * intersection) / (len(skills_a) + len(skills_b))


def compute_degree_exact_match(cv_a: CVExtracted, cv_b: CVExtracted) -> float:
    """Return 1.0 if normalized sorted degree levels match exactly, else 0.0."""
    degrees_a = sorted(edu.degree.value for edu in cv_a.education)
    degrees_b = sorted(edu.degree.value for edu in cv_b.education)
    return 1.0 if degrees_a == degrees_b else 0.0


def compute_work_dates_exact_match(cv_a: CVExtracted, cv_b: CVExtracted) -> float:
    """Return 1.0 if sorted (start_date, end_date) intervals match exactly, else 0.0."""
    dates_a = sorted((w.start_date or "", w.end_date or "") for w in cv_a.work_experience)
    dates_b = sorted((w.start_date or "", w.end_date or "") for w in cv_b.work_experience)
    return 1.0 if dates_a == dates_b else 0.0


def compare_annotators(
    dir_a: Path,
    dir_b: Path,
    f1_threshold: float = 0.90,
) -> int:
    """Compare same-named CVExtracted JSON files between annotator A and B."""
    if not dir_a.exists() or not dir_b.exists():
        print(f"[ERROR] Thư mục annotator không tồn tại: A={dir_a}, B={dir_b}")
        return 1

    files_a = {p.name: p for p in sorted(dir_a.glob("*.json"))}
    files_b = {p.name: p for p in sorted(dir_b.glob("*.json"))}

    common_names = sorted(set(files_a) & set(files_b))
    only_in_a = sorted(set(files_a) - set(files_b))
    only_in_b = sorted(set(files_b) - set(files_a))

    if only_in_a:
        print(f"[WARN] Chỉ có ở annotator_a ({len(only_in_a)}): {', '.join(only_in_a)}")
    if only_in_b:
        print(f"[WARN] Chỉ có ở annotator_b ({len(only_in_b)}): {', '.join(only_in_b)}")

    if not common_names:
        print("[WARN] Không có cặp file trùng tên nào giữa annotator_a và annotator_b.")
        return 0

    f1_scores: list[float] = []
    degree_matches: list[float] = []
    date_matches: list[float] = []
    review_needed_files: list[tuple[str, float, float, float]] = []
    schema_errors = 0

    print("\n=== SO SÁNH INTER-ANNOTATOR AGREEMENT (A vs B) ===")
    print(f"{'File':<30} | {'Skills F1':>9} | {'Degree EM':>9} | {'WorkDates EM':>12}")
    print("-" * 70)

    for name in common_names:
        ok_a, model_a, errs_a = validate_json_file(files_a[name], schema_mode="cv")
        ok_b, model_b, errs_b = validate_json_file(files_b[name], schema_mode="cv")

        if not ok_a or not ok_b or not isinstance(model_a, CVExtracted) or not isinstance(model_b, CVExtracted):
            schema_errors += 1
            print(f"{name:<30} | LỖI SCHEMA")
            if errs_a:
                print("  [annotator_a]")
                for line in errs_a:
                    print(f"  {line}")
            if errs_b:
                print("  [annotator_b]")
                for line in errs_b:
                    print(f"  {line}")
            continue

        f1 = compute_skills_f1(model_a, model_b)
        deg_em = compute_degree_exact_match(model_a, model_b)
        date_em = compute_work_dates_exact_match(model_a, model_b)

        f1_scores.append(f1)
        degree_matches.append(deg_em)
        date_matches.append(date_em)

        if f1 < f1_threshold or deg_em == 0.0 or date_em == 0.0:
            review_needed_files.append((name, f1, deg_em, date_em))

        print(f"{name:<30} | {f1:>9.4f} | {int(deg_em):>9} | {int(date_em):>12}")

    if f1_scores:
        avg_f1 = sum(f1_scores) / len(f1_scores)
        avg_deg = (sum(degree_matches) / len(degree_matches)) * 100.0
        avg_dates = (sum(date_matches) / len(date_matches)) * 100.0

        print("-" * 70)
        print(f"Số cặp hợp lệ đối chiếu : {len(f1_scores)}")
        print(f"Skills F1 trung bình    : {avg_f1:.4f}")
        print(f"Degree Exact Match      : {avg_deg:.2f}%")
        print(f"Work Dates Exact Match  : {avg_dates:.2f}%")

        if review_needed_files:
            print(
                f"\n[CẦN HỌP CHỐT] Danh sách file lệch chuẩn "
                f"(Skills F1 < {f1_threshold:.2f}, Degree EM == 0 hoặc WorkDates EM == 0):"
            )
            for fname, f1_val, deg_val, date_val in review_needed_files:
                reasons: list[str] = []
                if f1_val < f1_threshold:
                    reasons.append(f"Skills F1 = {f1_val:.4f} (< {f1_threshold:.2f})")
                if deg_val == 0.0:
                    reasons.append("Degree EM = 0")
                if date_val == 0.0:
                    reasons.append("WorkDates EM = 0")
                print(f"  - {fname}: {', '.join(reasons)}")
        else:
            print(
                f"\n[OK] Tất cả các file đều đạt Skills F1 >= {f1_threshold:.2f}, "
                "Degree EM = 1 và WorkDates EM = 1."
            )

    return 1 if schema_errors > 0 else 0


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Xác thực Golden Set JSON và tính Inter-Annotator Agreement."
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=settings.golden_ground_truth_dir,
        help="Thư mục chứa các file .json cần xác thực.",
    )
    parser.add_argument(
        "--schema",
        choices=["cv", "jd", "auto"],
        default="cv",
        help="Schema dùng để xác thực (cv, jd, hoặc auto).",
    )
    parser.add_argument(
        "--compare-annotators",
        action="store_true",
        help="Đối chiếu cặp file cùng tên giữa annotator_a và annotator_b.",
    )
    parser.add_argument(
        "--dir-a",
        type=Path,
        default=settings.golden_annotator_a_dir,
        help="Thư mục dữ liệu của Annotator A.",
    )
    parser.add_argument(
        "--dir-b",
        type=Path,
        default=settings.golden_annotator_b_dir,
        help="Thư mục dữ liệu của Annotator B.",
    )
    parser.add_argument(
        "--f1-threshold",
        type=float,
        default=0.90,
        help="Ngưỡng F1 tối thiểu để cảnh báo cần họp chốt lại (mặc định: 0.90).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.compare_annotators:
        return compare_annotators(
            dir_a=args.dir_a,
            dir_b=args.dir_b,
            f1_threshold=args.f1_threshold,
        )
    return validate_directory(target_dir=args.dir, schema_mode=args.schema)


if __name__ == "__main__":
    raise SystemExit(main())
