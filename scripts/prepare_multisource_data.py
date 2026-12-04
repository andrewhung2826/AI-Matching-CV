"""Tải, chuẩn hóa nhãn 3 lớp, khử trùng lặp chéo nguồn và gộp dữ liệu CV-JD đa nguồn.

Chạy từ thư mục gốc repository:
    python scripts/prepare_multisource_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
import sys
from typing import Any, Optional

import pandas as pd

# Đảm bảo import được `src.*` khi chạy trực tiếp bằng `python scripts/prepare_multisource_data.py`
_ROOT_DIR = Path(__file__).resolve().parents[1]
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from src.config import settings

LABEL_BY_ID: dict[int, str] = {
    0: "Not Matched",
    1: "Potential",
    2: "Strong Match",
}

DEFAULT_SCORE_BY_ID: dict[int, float] = {
    0: 25.0,
    1: 62.5,
    2: 87.5,
}

SOURCE_PRIORITY: dict[str, int] = {
    "netsol": 0,
    "cnamuangtoun": 1,
    "med2425": 2,
}

OUTPUT_COLUMNS: list[str] = [
    "cv_id",
    "jd_id",
    "cv_text",
    "jd_text",
    "label",
    "label_id",
    "score",
    "source",
    "sample_weight",
]


def normalize_text(text: Any) -> str:
    """Chuẩn hóa text để băm so sánh trùng lặp ổn định giữa các nguồn."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def make_jd_id(jd_text: str) -> str:
    """Sinh jd_id SHA-256 độ dài 10 ký tự từ jd_text đã chuẩn hóa."""
    norm = normalize_text(jd_text).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:10]


def make_pair_hash(cv_text: str, jd_text: str) -> str:
    """Sinh SHA-256 trên cặp (cv_text, jd_text) đã chuẩn hóa chữ thường và khoảng trắng."""
    norm_cv = normalize_text(cv_text).lower()
    norm_jd = normalize_text(jd_text).lower()
    payload = f"{norm_cv}\n<<<PAIR>>>\n{norm_jd}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_label(raw_label: Any, raw_score: Any = None) -> tuple[str, int]:
    """Chuẩn hóa nhãn đa nguồn về 3 lớp chuẩn:
    - ('Not Matched', 0)
    - ('Potential', 1)
    - ('Strong Match', 2)
    """
    if raw_label is not None and not (isinstance(raw_label, float) and pd.isna(raw_label)):
        # Xử lý nhãn số nguyên / float dạng 0, 1, 2
        if isinstance(raw_label, (int, float)) and not isinstance(raw_label, bool):
            val = float(raw_label)
            if val in (0.0, 1.0, 2.0):
                lid = int(val)
                return LABEL_BY_ID[lid], lid

        text = re.sub(r"[\s_\-]+", " ", str(raw_label).strip().lower())
        if text in {"0", "not matched", "no fit", "nofit", "poor fit", "bad fit", "mismatch", "not fit", "low", "reject", "rejected", "unmatched"}:
            return LABEL_BY_ID[0], 0
        if text in {"1", "potential", "potential fit", "partial fit", "partial", "moderate", "medium", "fair"}:
            return LABEL_BY_ID[1], 1
        if text in {"2", "strong match", "good fit", "goodfit", "high", "strong fit", "fit", "match", "matched", "strong"}:
            return LABEL_BY_ID[2], 2

        # Nếu raw_label là số thực dạng chuỗi thang 0..100
        try:
            num = float(text)
            if num in (0.0, 1.0, 2.0):
                lid = int(num)
                return LABEL_BY_ID[lid], lid
            if 0.0 <= num <= 100.0:
                if num < 50.0:
                    return LABEL_BY_ID[0], 0
                if num < 75.0:
                    return LABEL_BY_ID[1], 1
                return LABEL_BY_ID[2], 2
        except ValueError:
            pass

    if raw_score is not None and not (isinstance(raw_score, float) and pd.isna(raw_score)):
        try:
            s = float(raw_score)
            if s < 50.0:
                return LABEL_BY_ID[0], 0
            if s < 75.0:
                return LABEL_BY_ID[1], 1
            return LABEL_BY_ID[2], 2
        except (TypeError, ValueError):
            pass

    raise ValueError(f"Không nhận diện được nhãn CV-JD: {raw_label!r}")


def _extract_first_present(row: dict[str, Any], candidates: list[str]) -> Any:
    for key in candidates:
        if key in row and row[key] is not None and str(row[key]).strip() != "":
            return row[key]
    return None


def _normalize_records(
    records: list[dict[str, Any]],
    source: str,
    sample_weight: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        cv_raw = _extract_first_present(
            rec, ["cv_text", "resume_text", "resume", "cv", "Resume_str", "Resume"]
        )
        jd_raw = _extract_first_present(
            rec, ["jd_text", "job_description_text", "job_description", "jd", "Job Description"]
        )
        cv_text = normalize_text(cv_raw)
        jd_text = normalize_text(jd_raw)
        if not cv_text or not jd_text:
            continue

        raw_label = _extract_first_present(
            rec, ["label", "fit", "match_label", "target", "category", "label_id"]
        )
        raw_score = rec.get("score")
        try:
            label_str, label_id = normalize_label(raw_label, raw_score=raw_score)
        except ValueError:
            continue

        if raw_score is not None and not (isinstance(raw_score, float) and pd.isna(raw_score)):
            try:
                score_val = round(float(raw_score), 2)
            except (TypeError, ValueError):
                score_val = DEFAULT_SCORE_BY_ID[label_id]
        else:
            score_val = DEFAULT_SCORE_BY_ID[label_id]

        cv_id_raw = _extract_first_present(rec, ["cv_id", "resume_id", "id"])
        cv_id = str(cv_id_raw).strip() if cv_id_raw is not None else f"{source}_cv_{idx:05d}"

        rows.append(
            {
                "cv_id": cv_id,
                "jd_id": make_jd_id(jd_text),
                "cv_text": cv_text,
                "jd_text": jd_text,
                "label": label_str,
                "label_id": int(label_id),
                "score": float(score_val),
                "source": source,
                "sample_weight": float(sample_weight),
            }
        )

    if not rows:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def load_netsol_source(netsol_path: Path) -> pd.DataFrame:
    """Nạp nguồn chính `netsol/resume-score-details` từ file local `train_pairs.csv`."""
    if not netsol_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu netsol tại: {netsol_path}")
    df = pd.read_csv(netsol_path)
    records = df.to_dict(orient="records")
    return _normalize_records(records, source="netsol", sample_weight=2.0)


def load_hf_source(dataset_name: str, source: str, sample_weight: float = 1.0) -> pd.DataFrame:
    """Nạp tất cả các split của một dataset Hugging Face và chuẩn hóa về schema chung."""
    from datasets import load_dataset

    token = settings.hf_token or None
    ds_dict = load_dataset(dataset_name, token=token)
    records: list[dict[str, Any]] = []
    if hasattr(ds_dict, "keys"):
        for split_name in ds_dict.keys():
            split_ds = ds_dict[split_name]
            records.extend(split_ds.to_list())
    else:
        records.extend(ds_dict.to_list())

    return _normalize_records(records, source=source, sample_weight=sample_weight)


def deduplicate_and_resolve(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Khử trùng lặp theo SHA-256 cặp (cv_text, jd_text):
    - Nếu cùng một nguồn có cùng cặp text nhưng khác label_id -> loại bỏ toàn bộ bản ghi mâu thuẫn đó.
    - Nếu trùng giữa các nguồn -> ưu tiên giữ nguồn `netsol` (SOURCE_PRIORITY thấp hơn).
    """
    if df.empty:
        return df.copy(), {"intra_source_conflicts_dropped": 0, "duplicates_dropped": 0}

    work = df.copy()
    work["_pair_hash"] = [
        make_pair_hash(cv, jd) for cv, jd in zip(work["cv_text"], work["jd_text"])
    ]

    # 1. Loại bỏ các cặp mâu thuẫn nhãn trong cùng 1 nguồn
    label_nunique = work.groupby(["source", "_pair_hash"])["label_id"].transform("nunique")
    conflict_mask = label_nunique > 1
    intra_conflicts = int(conflict_mask.sum())
    work = work.loc[~conflict_mask].copy()

    # 2. Sắp xếp theo độ ưu tiên nguồn để giữ `netsol` khi trùng chéo nguồn
    work["_src_prio"] = work["source"].map(lambda s: SOURCE_PRIORITY.get(str(s), 99))
    work = work.sort_values(["_src_prio", "cv_id"], kind="stable")

    before_dedup = len(work)
    work = work.drop_duplicates(subset=["_pair_hash"], keep="first").copy()
    duplicates_dropped = before_dedup - len(work)

    work = work.drop(columns=["_pair_hash", "_src_prio"]).reset_index(drop=True)
    return work, {
        "intra_source_conflicts_dropped": intra_conflicts,
        "duplicates_dropped": int(duplicates_dropped),
    }


def stratified_downsample_external(
    external_df: pd.DataFrame,
    max_external_rows: int,
    seed: int = settings.random_seed,
) -> pd.DataFrame:
    """Lấy mẫu phân tầng theo (source, label_id) cho các nguồn bổ sung để giữ cân bằng và chống quá tải."""
    if max_external_rows <= 0:
        return external_df.iloc[0:0].copy()
    if len(external_df) <= max_external_rows:
        return external_df.reset_index(drop=True)

    work = external_df.copy()
    work["_strata"] = work["source"].astype(str) + "__" + work["label_id"].astype(str)
    counts = work["_strata"].value_counts()

    # Phân bổ quota tỷ lệ theo từng strata
    if max_external_rows < len(counts):
        sampled = work.sample(n=max_external_rows, random_state=seed).drop(columns=["_strata"])
        return sampled.reset_index(drop=True)

    quotas = (counts / counts.sum() * max_external_rows).astype(int)
    quotas = quotas.clip(lower=1)

    # Điều chỉnh chênh lệch làm tròn để tổng đúng bằng max_external_rows
    diff = int(max_external_rows - quotas.sum())
    if diff > 0:
        for key in counts.index:
            if diff == 0:
                break
            if quotas[key] < counts[key]:
                add = min(diff, int(counts[key] - quotas[key]))
                quotas[key] += add
                diff -= add
    elif diff < 0:
        for key in quotas.sort_values(ascending=False).index:
            if diff == 0:
                break
            if quotas[key] > 1:
                sub = min(-diff, int(quotas[key] - 1))
                quotas[key] -= sub
                diff += sub

    sampled_parts: list[pd.DataFrame] = []
    for idx, (strata_key, n_take) in enumerate(quotas.items()):
        sub_df = work[work["_strata"] == strata_key]
        n_actual = min(int(n_take), len(sub_df))
        if n_actual > 0:
            sampled_parts.append(sub_df.sample(n=n_actual, random_state=seed + idx))

    if not sampled_parts:
        return external_df.iloc[0:0].copy()
    out = pd.concat(sampled_parts, ignore_index=True).drop(columns=["_strata"])
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_multisource_dataset(
    netsol_path: Path = settings.train_pairs_path,
    output_path: Path = settings.processed_data_dir / "train_pairs_multisource.csv",
    max_external_rows: int = 3000,
    seed: int = settings.random_seed,
) -> pd.DataFrame:
    """Thực thi quy trình tải, chuẩn hóa, khử trùng lặp và lưu dữ liệu đa nguồn."""
    loaded_frames: list[pd.DataFrame] = []

    try:
        netsol_df = load_netsol_source(netsol_path)
        print(f"[source=netsol] Nạp thành công {len(netsol_df)} dòng (sample_weight=2.0).")
        loaded_frames.append(netsol_df)
    except Exception as exc:
        print(f"[source=netsol] LỖI nạp nguồn chính: {exc}")

    external_specs = [
        ("cnamuangtoun/resume-job-description-fit", "cnamuangtoun", 1.0),
        ("med2425/resume-job-fit-merged-v1", "med2425", 1.0),
    ]
    for hf_name, src_name, weight in external_specs:
        try:
            ext_df = load_hf_source(hf_name, source=src_name, sample_weight=weight)
            print(f"[source={src_name}] Nạp thành công {len(ext_df)} dòng từ {hf_name} (sample_weight={weight}).")
            loaded_frames.append(ext_df)
        except Exception as exc:
            print(f"[source={src_name}] CẢNH BÁO: Bỏ qua nguồn {hf_name} do lỗi: {type(exc).__name__}: {exc}")

    if not loaded_frames:
        raise RuntimeError("Không nạp được bất kỳ nguồn dữ liệu nào.")

    combined = pd.concat(loaded_frames, ignore_index=True)
    deduped, stats = deduplicate_and_resolve(combined)
    print(
        f"[dedup] Tổng trước lọc: {len(combined)} | Xung đột nội bộ bị loại: {stats['intra_source_conflicts_dropped']} "
        f"| Trùng lặp bị loại: {stats['duplicates_dropped']} | Còn lại: {len(deduped)}"
    )

    netsol_clean = deduped[deduped["source"] == "netsol"].copy()
    ext_clean = deduped[deduped["source"] != "netsol"].copy()
    if len(ext_clean) > max_external_rows:
        ext_clean = stratified_downsample_external(ext_clean, max_external_rows=max_external_rows, seed=seed)
        print(f"[downsample] Lấy mẫu phân tầng external còn {len(ext_clean)} dòng (giới hạn {max_external_rows}).")

    final_df = pd.concat([netsol_clean, ext_clean], ignore_index=True)
    final_df = final_df[OUTPUT_COLUMNS].reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nĐã lưu bộ dữ liệu đa nguồn tới: {output_path} ({len(final_df)} dòng, {final_df['jd_id'].nunique()} JD duy nhất)")

    print("\n--- Thống kê phân bố theo nguồn (source) ---")
    print(final_df["source"].value_counts().to_string())

    print("\n--- Thống kê phân bố 3 lớp (label_id / label) ---")
    class_dist = final_df.groupby(["label_id", "label"]).size().rename("count")
    print(class_dist.to_string())

    print("\n--- Bảng chéo nguồn x lớp ---")
    cross = pd.crosstab(final_df["source"], final_df["label"])
    print(cross.to_string())

    return final_df


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chuẩn bị dữ liệu CV-JD đa nguồn với chuẩn hóa 3 lớp và khử trùng lặp."
    )
    parser.add_argument(
        "--netsol-path",
        type=Path,
        default=settings.train_pairs_path,
        help="Đường dẫn file train_pairs.csv của nguồn chính netsol.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.processed_data_dir / "train_pairs_multisource.csv",
        help="Đường dẫn file CSV đầu ra.",
    )
    parser.add_argument(
        "--max-external-rows",
        type=int,
        default=3000,
        help="Số dòng tối đa giữ lại cho tổng các nguồn external (lấy mẫu phân tầng).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=settings.random_seed,
        help="Random seed cho bước lấy mẫu phân tầng.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    build_multisource_dataset(
        netsol_path=args.netsol_path,
        output_path=args.output,
        max_external_rows=args.max_external_rows,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
