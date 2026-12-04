"""Prepare and clean CV-JD pair training data with optional hard-negative mining."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings  # noqa: E402

OUTPUT_COLUMNS = ["pair_id", "jd_id", "cv_id", "cv_text", "jd_text", "label", "score"]

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "pair_id": ("pair_id", "id"),
    "jd_id": ("jd_id", "job_id", "job_description_id"),
    "cv_id": ("cv_id", "resume_id", "candidate_id"),
    "cv_text": ("cv_text", "resume", "resume_text", "cv", "candidate_resume"),
    "jd_text": ("jd_text", "job_description", "jd", "description", "job_desc"),
    "label": ("label", "match_label", "fit_label", "decision", "status", "target"),
    "score": ("score", "match_score", "fit_score", "rating", "similarity_score"),
}

LABEL_TEXT_MAP = {
    "not matched": "Not Matched",
    "not_matched": "Not Matched",
    "no fit": "Not Matched",
    "no_fit": "Not Matched",
    "unmatched": "Not Matched",
    "reject": "Not Matched",
    "rejected": "Not Matched",
    "negative": "Not Matched",
    "false": "Not Matched",
    "no": "Not Matched",
    "0": "Not Matched",
    "potential": "Potential",
    "potential fit": "Potential",
    "potential_fit": "Potential",
    "partial": "Potential",
    "maybe": "Potential",
    "1": "Potential",
    "strong match": "Strong Match",
    "strong_match": "Strong Match",
    "good fit": "Strong Match",
    "good_fit": "Strong Match",
    "matched": "Strong Match",
    "match": "Strong Match",
    "fit": "Strong Match",
    "positive": "Strong Match",
    "true": "Strong Match",
    "yes": "Strong Match",
    "2": "Strong Match",
}

DEFAULT_SCORE_BY_LABEL = {
    "Not Matched": 20.0,
    "Potential": 60.0,
    "Strong Match": 85.0,
}


def _short_hash(prefix: str, text: str) -> str:
    digest = hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def _parse_json_maybe(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def _collect_numeric_values(obj: Any) -> list[float]:
    """Recursively collect numeric values from nested dicts/lists."""
    values: list[float] = []
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        values.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            values.extend(_collect_numeric_values(v))
    elif isinstance(obj, list):
        for item in obj:
            values.extend(_collect_numeric_values(item))
    return values


def _extract_netsol_score(output_obj: dict[str, Any]) -> Optional[float]:
    """Extract an overall numeric score from a netsol/resume-score-details output payload."""
    scores_obj = output_obj.get("scores")
    if isinstance(scores_obj, dict):
        agg = scores_obj.get("aggregated_scores")
        if agg is not None:
            nums = _collect_numeric_values(agg)
            if nums:
                return float(np.mean(nums))

    top_agg = output_obj.get("aggregated_scores")
    if top_agg is not None:
        nums = _collect_numeric_values(top_agg)
        if nums:
            return float(np.mean(nums))

    if isinstance(scores_obj, dict):
        for sub_key in ("macro_scores", "micro_scores"):
            if sub_key in scores_obj:
                nums = _collect_numeric_values(scores_obj[sub_key])
                if nums:
                    return float(np.mean(nums))

    if "score" in output_obj and isinstance(output_obj["score"], (int, float)):
        return float(output_obj["score"])
    return None


def _parse_netsol_dataframe(
    df: pd.DataFrame,
    stats: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """Flatten `netsol/resume-score-details` nested input/output records."""
    records: list[dict[str, Any]] = []
    invalid_payload_count = 0
    invalid_pair_count = 0
    sample_scores_printed = False

    for idx, row in df.iterrows():
        inp = _parse_json_maybe(row.get("input"))
        out = _parse_json_maybe(row.get("output"))
        if not isinstance(inp, dict):
            invalid_payload_count += 1
            continue
        out_dict = out if isinstance(out, dict) else {}

        if out_dict.get("valid_resume_and_jd") is False:
            invalid_pair_count += 1
            continue

        cv_text = inp.get("resume") or inp.get("cv") or ""
        jd_text = inp.get("job_description") or inp.get("jd") or ""
        score = _extract_netsol_score(out_dict)

        if not sample_scores_printed and "scores" in out_dict:
            sample_scores_printed = True
            if stats is not None:
                stats["sample_scores_json"] = out_dict.get("scores")
                stats["sample_extracted_score"] = score

        records.append(
            {
                "pair_id": row.get("pair_id") or f"pair_{idx + 1:06d}",
                "cv_text": cv_text,
                "jd_text": jd_text,
                "score": score,
                "label": out_dict.get("label"),
            }
        )

    if stats is not None:
        stats["invalid_input_payload"] = invalid_payload_count
        stats["invalid_resume_and_jd"] = invalid_pair_count

    return pd.DataFrame(records)


def _load_hf_snapshot_dataframe(dataset_name: str, hf_token: Optional[str] = None) -> pd.DataFrame:
    """Download raw dataset files via huggingface_hub and parse heterogeneous JSON/CSV files."""
    from huggingface_hub import snapshot_download

    snapshot_dir = Path(
        snapshot_download(
            repo_id=dataset_name,
            repo_type="dataset",
            token=hf_token or None,
        )
    )

    json_files = sorted(snapshot_dir.rglob("*.json"))
    if json_files:
        records: list[dict[str, Any]] = []
        for json_path in json_files:
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(payload, dict):
                records.append(payload)
            elif isinstance(payload, list):
                records.extend(item for item in payload if isinstance(item, dict))
        if records:
            return pd.DataFrame(records)

    jsonl_files = sorted(snapshot_dir.rglob("*.jsonl"))
    if jsonl_files:
        frames = [pd.read_json(p, lines=True) for p in jsonl_files]
        return pd.concat(frames, ignore_index=True)

    csv_files = sorted(snapshot_dir.rglob("*.csv"))
    if csv_files:
        frames = [pd.read_csv(p) for p in csv_files]
        return pd.concat(frames, ignore_index=True)

    raise RuntimeError(f"Không tìm thấy dữ liệu JSON/JSONL/CSV hợp lệ trong snapshot '{dataset_name}'.")


def _find_local_csv(raw_dir: Path, explicit_csv: Optional[Path]) -> Path:
    """Resolve explicit CSV path or auto-detect the first CSV inside `data/raw/`."""
    if explicit_csv is not None:
        if not explicit_csv.exists():
            raise FileNotFoundError(f"Không tìm thấy file CSV cục bộ: {explicit_csv}")
        return explicit_csv

    candidates = sorted(raw_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"Không tìm thấy file .csv nào trong {raw_dir}. "
            "Hãy đặt file dữ liệu vào data/raw/ hoặc truyền --input-csv."
        )
    return candidates[0]


def load_raw_dataset(
    source: str,
    dataset_name: str,
    raw_dir: Path,
    input_csv: Optional[Path] = None,
    hf_token: Optional[str] = None,
) -> pd.DataFrame:
    """Load raw CV-JD dataset from Hugging Face or local CSV fallback."""
    if source in ("auto", "huggingface") and input_csv is None:
        try:
            from datasets import DatasetDict, load_dataset

            print(f"[INFO] Đang tải dataset Hugging Face: {dataset_name} ...")
            try:
                ds = load_dataset(dataset_name, token=hf_token or None)
                if isinstance(ds, DatasetDict):
                    frames = [split_ds.to_pandas() for split_ds in ds.values()]
                    raw_df = pd.concat(frames, ignore_index=True)
                else:
                    raw_df = ds.to_pandas()
            except Exception as ds_exc:
                print(
                    f"[INFO] load_dataset không đọc được trực tiếp ({ds_exc}). "
                    "Đang tải raw files qua huggingface_hub..."
                )
                raw_df = _load_hf_snapshot_dataframe(dataset_name, hf_token=hf_token)

            print(f"[INFO] Đã tải {len(raw_df)} dòng từ Hugging Face.")
            return raw_df
        except Exception as exc:
            if source == "huggingface":
                raise RuntimeError(f"Không thể tải dataset '{dataset_name}': {exc}") from exc
            print(f"[WARN] Không tải được từ Hugging Face ({exc}). Chuyển sang đọc CSV cục bộ...")

    csv_path = _find_local_csv(raw_dir, input_csv)
    print(f"[INFO] Đang đọc dữ liệu cục bộ từ: {csv_path}")
    return pd.read_csv(csv_path)


def _normalize_score_series(scores: pd.Series) -> pd.Series:
    """Normalize numeric scores to a [0, 100] float scale."""
    numeric = pd.to_numeric(scores, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return numeric

    max_val = float(valid.max())
    if max_val <= 1.0:
        numeric = numeric * 100.0
    elif max_val <= 10.0:
        numeric = numeric * 10.0

    return numeric.clip(lower=0.0, upper=100.0).round(2)


def _derive_label_from_score(score: float) -> str:
    if score < 50.0:
        return "Not Matched"
    if score < 75.0:
        return "Potential"
    return "Strong Match"


def _normalize_single_label(raw_label: Any, score: Optional[float], is_binary_01: bool) -> str:
    if raw_label is not None and not pd.isna(raw_label):
        key = str(raw_label).strip().lower()
        if is_binary_01 and key == "1":
            return "Strong Match"
        if key in LABEL_TEXT_MAP:
            return LABEL_TEXT_MAP[key]
    if score is not None and not pd.isna(score):
        return _derive_label_from_score(float(score))
    return "Not Matched"


def clean_and_normalize_dataframe(
    raw_df: pd.DataFrame,
    stats: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """Clean missing/duplicate rows and standardize columns to OUTPUT_COLUMNS."""
    if stats is not None:
        stats.setdefault("raw_total", len(raw_df))
        stats.setdefault("invalid_input_payload", 0)
        stats.setdefault("invalid_resume_and_jd", 0)
        stats.setdefault("empty_text", 0)
        stats.setdefault("duplicates", 0)
        stats.setdefault("kept_clean", 0)

    if raw_df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    if {"input", "output"}.issubset(raw_df.columns):
        df = _parse_netsol_dataframe(raw_df, stats=stats)
    else:
        df = raw_df.copy()

    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    lower_col_map = {str(col).strip().lower(): col for col in df.columns}
    renamed: dict[str, pd.Series] = {}
    for target_col, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower_col_map:
                renamed[target_col] = df[lower_col_map[alias]]
                break

    if "cv_text" not in renamed or "jd_text" not in renamed:
        raise ValueError(
            "Dữ liệu đầu vào thiếu cột văn bản CV hoặc JD "
            f"(các cột hiện có: {list(df.columns)})"
        )

    normalized = pd.DataFrame(renamed)
    normalized["cv_text"] = normalized["cv_text"].fillna("").astype(str).str.strip()
    normalized["jd_text"] = normalized["jd_text"].fillna("").astype(str).str.strip()

    # Drop empty CV or JD text rows and exact (cv_text, jd_text) duplicates
    before_nonempty = len(normalized)
    normalized = normalized[
        (normalized["cv_text"] != "") & (normalized["jd_text"] != "")
    ].copy()
    empty_dropped = before_nonempty - len(normalized)

    before_dedup = len(normalized)
    normalized = normalized.drop_duplicates(subset=["cv_text", "jd_text"], keep="first").reset_index(drop=True)
    duplicate_dropped = before_dedup - len(normalized)

    if stats is not None:
        stats["empty_text"] = empty_dropped
        stats["duplicates"] = duplicate_dropped
        stats["kept_clean"] = len(normalized)

    if "score" in normalized.columns:
        normalized["score"] = _normalize_score_series(normalized["score"])
    else:
        normalized["score"] = np.nan

    if "label" not in normalized.columns:
        normalized["label"] = None

    raw_label_values = {
        str(v).strip().lower()
        for v in normalized["label"].dropna().unique().tolist()
    }
    is_binary_01 = raw_label_values.issubset({"0", "1"}) and len(raw_label_values) > 0

    normalized["label"] = [
        _normalize_single_label(lbl, scr, is_binary_01)
        for lbl, scr in zip(normalized["label"], normalized["score"])
    ]

    # Fill missing scores using normalized label defaults
    fallback_scores = normalized["label"].map(DEFAULT_SCORE_BY_LABEL).astype(float)
    normalized["score"] = normalized["score"].fillna(fallback_scores).astype(float).round(2)

    if "cv_id" not in normalized.columns or normalized["cv_id"].isna().any():
        normalized["cv_id"] = [
            _short_hash("cv", text) for text in normalized["cv_text"]
        ]
    else:
        normalized["cv_id"] = normalized["cv_id"].astype(str).str.strip()

    if "jd_id" not in normalized.columns or normalized["jd_id"].isna().any():
        normalized["jd_id"] = [
            _short_hash("jd", text) for text in normalized["jd_text"]
        ]
    else:
        normalized["jd_id"] = normalized["jd_id"].astype(str).str.strip()

    if "pair_id" not in normalized.columns or normalized["pair_id"].isna().any():
        normalized["pair_id"] = [f"pair_{i + 1:06d}" for i in range(len(normalized))]
    else:
        normalized["pair_id"] = normalized["pair_id"].astype(str).str.strip()

    return normalized[OUTPUT_COLUMNS].reset_index(drop=True)


def generate_hard_negatives(
    df: pd.DataFrame,
    ratio: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Create hard negative CV-JD pairs sharing domain keywords but differing in core requirements."""
    if ratio <= 0 or df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    unique_jds = df[["jd_id", "jd_text"]].drop_duplicates(subset=["jd_id"]).reset_index(drop=True)
    if len(unique_jds) < 2:
        print("[WARN] Cần ít nhất 2 JD duy nhất để sinh Hard Negatives. Bỏ qua bước này.")
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    jd_ids = unique_jds["jd_id"].tolist()
    jd_texts = unique_jds["jd_text"].tolist()
    jd_id_to_idx = {jd_id: idx for idx, jd_id in enumerate(jd_ids)}

    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(jd_texts)
    except ValueError:
        vectorizer = TfidfVectorizer(max_features=5000)
        tfidf_matrix = vectorizer.fit_transform(jd_texts)

    sim_matrix = linear_kernel(tfidf_matrix, tfidf_matrix)

    existing_pairs: set[tuple[str, str]] = set(zip(df["cv_id"], df["jd_id"]))
    source_pool = df[df["label"] != "Not Matched"]
    if source_pool.empty:
        source_pool = df

    target_count = max(1, int(round(len(df) * ratio)))
    rng = np.random.default_rng(seed)

    hard_negatives: list[dict[str, Any]] = []
    pool_indices = np.arange(len(source_pool))
    max_attempts = target_count * 4
    attempts = 0

    while len(hard_negatives) < target_count and attempts < max_attempts:
        src_row = source_pool.iloc[int(rng.choice(pool_indices))]
        attempts += 1

        cv_id = src_row["cv_id"]
        cv_text = src_row["cv_text"]
        orig_jd_id = src_row["jd_id"]
        orig_idx = jd_id_to_idx[orig_jd_id]

        sims = sim_matrix[orig_idx]
        # Safe band 0.10 <= sim <= 0.45: same broad domain/keywords without false negatives
        mid_candidates = [
            j
            for j in range(len(jd_ids))
            if j != orig_idx
            and 0.10 <= float(sims[j]) <= 0.45
            and (cv_id, jd_ids[j]) not in existing_pairs
        ]
        if mid_candidates:
            mid_candidates.sort(key=lambda j: float(sims[j]), reverse=True)
            chosen_j = int(rng.choice(mid_candidates[: min(5, len(mid_candidates))]))
        else:
            # Prefer JDs below 0.45 similarity first; only relax on tiny datasets
            fallback_candidates = [
                j
                for j in range(len(jd_ids))
                if j != orig_idx
                and float(sims[j]) <= 0.45
                and (cv_id, jd_ids[j]) not in existing_pairs
            ]
            if not fallback_candidates:
                fallback_candidates = [
                    j
                    for j in range(len(jd_ids))
                    if j != orig_idx
                    and float(sims[j]) < 0.90
                    and (cv_id, jd_ids[j]) not in existing_pairs
                ]
            if not fallback_candidates:
                continue
            fallback_candidates.sort(key=lambda j: float(sims[j]), reverse=True)
            chosen_j = int(rng.choice(fallback_candidates[: min(5, len(fallback_candidates))]))

        neg_jd_id = jd_ids[chosen_j]
        neg_jd_text = jd_texts[chosen_j]
        sim_val = float(sims[chosen_j])
        neg_score = round(min(30.0, max(5.0, sim_val * 35.0)), 2)

        existing_pairs.add((cv_id, neg_jd_id))
        hard_negatives.append(
            {
                "pair_id": f"hn_{len(hard_negatives) + 1:06d}",
                "jd_id": neg_jd_id,
                "cv_id": cv_id,
                "cv_text": cv_text,
                "jd_text": neg_jd_text,
                "label": "Not Matched",
                "score": neg_score,
            }
        )

    return pd.DataFrame(hard_negatives, columns=OUTPUT_COLUMNS)


def print_dataset_report(
    df: pd.DataFrame,
    hard_negative_count: int,
    output_path: Path,
    stats: Optional[dict[str, Any]] = None,
) -> None:
    """Print cleaning diagnostics, score percentiles, and summary statistics."""
    if stats is not None:
        if "sample_scores_json" in stats:
            print('\n=== MẪU JSON output["scores"] ĐẦU TIÊN ===')
            print(json.dumps(stats["sample_scores_json"], ensure_ascii=False, indent=2))
            print(
                f"Điểm _extract_netsol_score trích xuất: {stats.get('sample_extracted_score')}"
            )

        print("\n=== THỐNG KÊ LÀM SẠCH DỮ LIỆU GỐC ===")
        print(f"Tổng số dòng gốc tải vào        : {stats.get('raw_total', 0)}")
        print(f"Bị loại (input không hợp lệ)     : {stats.get('invalid_input_payload', 0)}")
        print(f"Bị loại (valid_resume_and_jd=F)  : {stats.get('invalid_resume_and_jd', 0)}")
        print(f"Bị loại (CV hoặc JD text rỗng)   : {stats.get('empty_text', 0)}")
        print(f"Bị loại (trùng lặp CV-JD)        : {stats.get('duplicates', 0)}")
        print(f"Số dòng sạch giữ lại             : {stats.get('kept_clean', 0)}")

    total = len(df)
    unique_cvs = df["cv_id"].nunique() if total else 0
    unique_jds = df["jd_id"].nunique() if total else 0

    print("\n=== BÁO CÁO DỮ LIỆU HUẤN LUYỆN ===")
    print(f"File đầu ra          : {output_path}")
    print(f"Tổng số dòng         : {total} (gốc: {total - hard_negative_count}, hard negatives: {hard_negative_count})")
    print(f"Số CV duy nhất       : {unique_cvs}")
    print(f"Số JD duy nhất       : {unique_jds}")
    print("Phân bố nhãn:")
    if total:
        counts = df["label"].value_counts()
        for label_name, count in counts.items():
            pct = (count / total) * 100.0
            print(f"  - {label_name:<14}: {count:>5} ({pct:5.1f}%)")

        quantiles = df["score"].quantile([0.0, 0.25, 0.5, 0.75, 1.0])
        print("Thống kê phân vị cột score (0–100):")
        print(
            f"  min={quantiles[0.0]:.2f} | 25%={quantiles[0.25]:.2f} | "
            f"50%={quantiles[0.5]:.2f} | 75%={quantiles[0.75]:.2f} | max={quantiles[1.0]:.2f}"
        )
    else:
        print("  (Không có dữ liệu)")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tải, làm sạch và sinh Hard Negatives cho tập dữ liệu CV-JD."
    )
    parser.add_argument(
        "--source",
        choices=["auto", "huggingface", "local"],
        default="auto",
        help="Nguồn dữ liệu: auto (ưu tiên HF, lỗi thì đọc data/raw/), huggingface, hoặc local.",
    )
    parser.add_argument(
        "--dataset-name",
        default=settings.hf_dataset_name,
        help="Tên dataset trên Hugging Face.",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Đường dẫn tới file CSV cục bộ (tùy chọn).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.train_pairs_path,
        help="Đường dẫn file CSV đầu ra.",
    )
    parser.add_argument(
        "--hard-negative-ratio",
        type=float,
        default=settings.default_hard_negative_ratio,
        help="Tỷ lệ mẫu Hard Negatives so với số mẫu sạch ban đầu (mặc định: 0.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=settings.random_seed,
        help="Random seed cho quá trình sinh Hard Negatives.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.hard_negative_ratio < 0:
        raise ValueError("--hard-negative-ratio phải >= 0")

    raw_df = load_raw_dataset(
        source=args.source,
        dataset_name=args.dataset_name,
        raw_dir=settings.raw_data_dir,
        input_csv=args.input_csv,
        hf_token=settings.hf_token,
    )
    stats: dict[str, Any] = {}
    clean_df = clean_and_normalize_dataframe(raw_df, stats=stats)
    hn_df = generate_hard_negatives(
        clean_df,
        ratio=args.hard_negative_ratio,
        seed=args.seed,
    )

    final_df = pd.concat([clean_df, hn_df], ignore_index=True) if not hn_df.empty else clean_df
    args.output.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(args.output, index=False, encoding="utf-8")

    print_dataset_report(
        final_df,
        hard_negative_count=len(hn_df),
        output_path=args.output,
        stats=stats,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
