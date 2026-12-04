"""End-to-End Error Propagation (Sensitivity) Test for CVJDMatcher."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings  # noqa: E402
from src.extractor.baseline_parser import extract_cv_baseline  # noqa: E402
from src.extractor.llm_parser import extract_cv  # noqa: E402
from src.extractor.verifier import verify_and_enrich_cv  # noqa: E402
from src.features.feature_builder import extract_jd_heuristics  # noqa: E402
from src.matcher.predictor import CVJDMatcher  # noqa: E402
from src.pii.anonymizer import read_and_anonymize  # noqa: E402
from src.schemas import CVExtracted, JDExtracted  # noqa: E402


@dataclass(frozen=True)
class SensitivityPairOutcome:
    """Score and perturbation details for one (CV, JD) pair under clean vs noisy extraction."""

    jd_id: str
    cv_id: str
    clean_score: float
    noisy_score: float
    clean_label: str
    noisy_label: str
    abs_diff: float
    dropped_skills: list[str]
    exp_delta_years: float


@dataclass(frozen=True)
class SensitivitySummary:
    """Aggregated sensitivity metrics across evaluated JD groups."""

    total_pairs: int
    unique_jds: int
    mean_spearman_rho: float
    score_mae: float
    label_agreement_rate: float
    top_errors: list[SensitivityPairOutcome]


def perturb_cv(
    cv: CVExtracted,
    drop_skill_rate: float = 0.10,
    exp_noise_years: float = 0.2,
    rng: Optional[np.random.Generator] = None,
) -> tuple[CVExtracted, list[str], float]:
    """Simulate ~5-10% extraction noise by dropping skills and perturbing experience years."""
    active_rng = rng or np.random.default_rng(42)

    kept_skills = list(cv.skills)
    dropped_names: list[str] = []
    if kept_skills and drop_skill_rate > 0:
        n_drop = int(round(len(kept_skills) * drop_skill_rate))
        if n_drop == 0 and len(kept_skills) >= 5:
            n_drop = 1
        n_drop = min(n_drop, len(kept_skills))
        if n_drop > 0:
            drop_indices = set(
                int(i) for i in active_rng.choice(len(kept_skills), size=n_drop, replace=False)
            )
            new_skills = []
            for idx, skill in enumerate(kept_skills):
                if idx in drop_indices:
                    dropped_names.append(skill.name)
                else:
                    new_skills.append(skill)
            kept_skills = new_skills

    base_exp = cv.total_experience_years if cv.total_experience_years is not None else 0.0
    delta = float(active_rng.choice([-exp_noise_years, exp_noise_years]))
    new_exp = round(max(0.0, base_exp + delta), 2)
    actual_delta = round(new_exp - base_exp, 2)

    noisy_cv = cv.model_copy(
        update={
            "skills": kept_skills,
            "total_experience_years": new_exp,
        }
    )
    return noisy_cv, dropped_names, actual_delta


def compute_sensitivity_summary(outcomes: list[SensitivityPairOutcome]) -> SensitivitySummary:
    """Compute per-JD Spearman rho, Score MAE, Label Agreement Rate, and Top 5 Error Analysis."""
    if not outcomes:
        return SensitivitySummary(
            total_pairs=0,
            unique_jds=0,
            mean_spearman_rho=0.0,
            score_mae=0.0,
            label_agreement_rate=0.0,
            top_errors=[],
        )

    df = pd.DataFrame(
        [
            {
                "jd_id": o.jd_id,
                "clean_score": o.clean_score,
                "noisy_score": o.noisy_score,
                "agree": int(o.clean_label == o.noisy_label),
                "abs_diff": o.abs_diff,
            }
            for o in outcomes
        ]
    )

    rhos: list[float] = []
    for _, grp in df.groupby("jd_id"):
        if len(grp) < 2:
            continue
        c_vals = grp["clean_score"].to_numpy(dtype=float)
        n_vals = grp["noisy_score"].to_numpy(dtype=float)
        if np.std(c_vals) < 1e-12 or np.std(n_vals) < 1e-12:
            rhos.append(1.0 if np.allclose(c_vals, n_vals) else 0.0)
            continue
        rho = spearmanr(c_vals, n_vals).statistic
        rhos.append(float(rho) if np.isfinite(rho) else 0.0)

    mean_rho = float(np.mean(rhos)) if rhos else 0.0
    score_mae = float(df["abs_diff"].mean())
    label_agreement = float(df["agree"].mean())
    top_errors = sorted(outcomes, key=lambda o: o.abs_diff, reverse=True)[:5]

    return SensitivitySummary(
        total_pairs=len(outcomes),
        unique_jds=int(df["jd_id"].nunique()),
        mean_spearman_rho=round(mean_rho, 4),
        score_mae=round(score_mae, 4),
        label_agreement_rate=round(label_agreement, 4),
        top_errors=top_errors,
    )


def evaluate_from_csv(
    matcher: CVJDMatcher,
    csv_path: Path,
    max_jds: int = 5,
    min_cvs_per_jd: int = 10,
    max_cvs_per_jd: int = 25,
    drop_skill_rate: float = 0.10,
    exp_noise_years: float = 0.2,
    seed: int = settings.random_seed,
) -> SensitivitySummary:
    """Sample JDs from `train_pairs.csv` and evaluate clean vs perturbed extraction sensitivity."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    jd_counts = df.groupby("jd_id")["cv_id"].count().sort_values(ascending=False)
    eligible_jds = jd_counts[jd_counts >= min_cvs_per_jd].index.tolist()[:max_jds]
    if not eligible_jds:
        eligible_jds = jd_counts.index.tolist()[:max_jds]

    rng = np.random.default_rng(seed)
    outcomes: list[SensitivityPairOutcome] = []

    for jd_id in eligible_jds:
        sub_df = df[df["jd_id"] == jd_id].head(max_cvs_per_jd)
        jd_text = str(sub_df.iloc[0]["jd_text"])
        jd_obj = extract_jd_heuristics(jd_text, jd_id=str(jd_id))

        for row in sub_df.itertuples(index=False):
            cv_id = str(getattr(row, "cv_id"))
            cv_text = str(getattr(row, "cv_text"))

            clean_cv = extract_cv_baseline(cv_text, cv_id=cv_id)
            noisy_cv, dropped_skills, exp_delta = perturb_cv(
                clean_cv,
                drop_skill_rate=drop_skill_rate,
                exp_noise_years=exp_noise_years,
                rng=rng,
            )

            clean_res = matcher.predict_match(clean_cv, jd_obj, cv_text=cv_text, jd_text=jd_text)
            noisy_res = matcher.predict_match(noisy_cv, jd_obj, cv_text=cv_text, jd_text=jd_text)

            outcomes.append(
                SensitivityPairOutcome(
                    jd_id=str(jd_id),
                    cv_id=cv_id,
                    clean_score=clean_res.match_score,
                    noisy_score=noisy_res.match_score,
                    clean_label=clean_res.match_label,
                    noisy_label=noisy_res.match_label,
                    abs_diff=round(abs(clean_res.match_score - noisy_res.match_score), 4),
                    dropped_skills=dropped_skills,
                    exp_delta_years=exp_delta,
                )
            )

    return compute_sensitivity_summary(outcomes)


def evaluate_from_golden_set(
    matcher: CVJDMatcher,
    raw_cvs_dir: Path,
    ground_truth_dir: Path,
    train_csv_path: Path,
    max_jds: int = 5,
    use_llm: bool = True,
) -> SensitivitySummary:
    """Compare CVJDMatcher on Ground Truth JSON vs Automated Extraction on Golden Set CVs."""
    if not raw_cvs_dir.exists() or not ground_truth_dir.exists():
        return compute_sensitivity_summary([])

    gt_by_stem = {p.stem: p for p in sorted(ground_truth_dir.glob("*.json"))}
    cv_pairs: list[tuple[Path, CVExtracted]] = []
    for cv_path in sorted(raw_cvs_dir.iterdir()):
        if cv_path.suffix.lower() not in {".pdf", ".docx"}:
            continue
        gt_path = gt_by_stem.get(cv_path.stem)
        if gt_path is None:
            continue
        gt_cv = CVExtracted.model_validate(json.loads(gt_path.read_text(encoding="utf-8")))
        cv_pairs.append((cv_path, gt_cv))

    if not cv_pairs:
        return compute_sensitivity_summary([])

    # Load sample JDs from train_pairs.csv (or fallback to built-in sample JD)
    sample_jds: list[tuple[JDExtracted, str]] = []
    if train_csv_path.exists():
        df = pd.read_csv(train_csv_path)
        for jd_id, grp in df.groupby("jd_id"):
            jd_text = str(grp.iloc[0]["jd_text"])
            sample_jds.append((extract_jd_heuristics(jd_text, jd_id=str(jd_id)), jd_text))
            if len(sample_jds) >= max_jds:
                break
    if not sample_jds:
        fallback_text = "Backend Engineer: Python, FastAPI, PostgreSQL, Docker, 2+ years experience, Bachelor"
        sample_jds.append((extract_jd_heuristics(fallback_text, jd_id="jd_sample_01"), fallback_text))

    outcomes: list[SensitivityPairOutcome] = []
    for cv_path, gt_cv in cv_pairs:
        doc, anon = read_and_anonymize(cv_path)
        if use_llm:
            try:
                raw_auto = extract_cv(
                    anonymized_text=anon.anonymized_text,
                    cv_id=cv_path.stem,
                    layout_type=doc.detected_layout,
                    page_images_png=doc.page_images_png if doc.is_scanned else None,
                )
            except Exception:
                raw_auto = extract_cv_baseline(anon.anonymized_text, cv_id=cv_path.stem)
        else:
            raw_auto = extract_cv_baseline(anon.anonymized_text, cv_id=cv_path.stem)

        auto_cv, _ = verify_and_enrich_cv(raw_auto, source_text=anon.anonymized_text)

        gt_skills = {s.name.strip().lower() for s in gt_cv.skills}
        auto_skills = {s.name.strip().lower() for s in auto_cv.skills}
        dropped_skills = sorted(gt_skills - auto_skills)
        gt_exp = gt_cv.total_experience_years or 0.0
        auto_exp = auto_cv.total_experience_years or 0.0
        exp_delta = round(auto_exp - gt_exp, 2)

        for jd_obj, jd_text in sample_jds:
            gt_res = matcher.predict_match(gt_cv, jd_obj, cv_text=anon.anonymized_text, jd_text=jd_text)
            auto_res = matcher.predict_match(auto_cv, jd_obj, cv_text=anon.anonymized_text, jd_text=jd_text)
            outcomes.append(
                SensitivityPairOutcome(
                    jd_id=jd_obj.jd_id,
                    cv_id=gt_cv.cv_id,
                    clean_score=gt_res.match_score,
                    noisy_score=auto_res.match_score,
                    clean_label=gt_res.match_label,
                    noisy_label=auto_res.match_label,
                    abs_diff=round(abs(gt_res.match_score - auto_res.match_score), 4),
                    dropped_skills=dropped_skills,
                    exp_delta_years=exp_delta,
                )
            )

    return compute_sensitivity_summary(outcomes)


def format_sensitivity_markdown(summary: SensitivitySummary, mode_label: str) -> str:
    """Format sensitivity metrics and top 5 error analysis into Markdown."""
    rho_gate = "PASS (>= 0.95)" if summary.mean_spearman_rho >= 0.95 else "WARN (< 0.95)"
    mae_gate = "PASS (< 5.0)" if summary.score_mae < 5.0 else "WARN (>= 5.0)"

    lines = [
        f"# Phase 5 End-to-End Sensitivity Report ({mode_label})",
        "",
        f"- **Evaluated Pairs:** {summary.total_pairs}",
        f"- **Unique JDs:** {summary.unique_jds}",
        "",
        "| Metric | Value | Exit Gate Target | Status |",
        "|---|---:|---|---|",
        f"| Mean Spearman Rank Correlation (rho) | {summary.mean_spearman_rho:.4f} | >= 0.95 | {rho_gate} |",
        f"| Score MAE (0-100 scale) | {summary.score_mae:.4f} | < 5.0 | {mae_gate} |",
        f"| Label Agreement Rate | {summary.label_agreement_rate * 100:.2f}% | - | - |",
        "",
        "## Top 5 Pairs with Largest Score Drift (Error Analysis)",
        "",
        "| JD ID | CV ID | Clean Score | Noisy Score | |Delta| | Dropped Skills | Exp Delta (yrs) |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for err in summary.top_errors:
        dropped_str = ", ".join(err.dropped_skills) if err.dropped_skills else "(none)"
        lines.append(
            f"| {err.jd_id} | {err.cv_id} | {err.clean_score:.2f} | {err.noisy_score:.2f} | "
            f"{err.abs_diff:.2f} | {dropped_str} | {err.exp_delta_years:+.2f} |"
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm thử lan truyền lỗi (Sensitivity Test) End-to-End cho Phase 5."
    )
    parser.add_argument(
        "--benchmark-csv",
        action="store_true",
        help="Chạy đánh giá trên tập mẫu từ data/processed/train_pairs.csv (không cần API key).",
    )
    parser.add_argument(
        "--max-jds",
        type=int,
        default=5,
        help="Số lượng JD đại diện để kiểm thử (mặc định: 5).",
    )
    parser.add_argument(
        "--min-cvs-per-jd",
        type=int,
        default=10,
        help="Số CV tối thiểu mỗi JD trong chế độ --benchmark-csv (mặc định: 10).",
    )
    parser.add_argument(
        "--drop-skill-rate",
        type=float,
        default=0.10,
        help="Tỷ lệ kỹ năng bị rơi mô phỏng nhiễu LLM (mặc định: 0.10).",
    )
    parser.add_argument(
        "--exp-noise",
        type=float,
        default=0.2,
        help="Độ lệch số năm kinh nghiệm +/- (mặc định: 0.2 năm).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Dùng baseline extractor thay cho LLM khi chạy chế độ Golden Set.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    matcher = CVJDMatcher()

    if args.benchmark_csv:
        summary = evaluate_from_csv(
            matcher=matcher,
            csv_path=settings.train_pairs_path,
            max_jds=args.max_jds,
            min_cvs_per_jd=args.min_cvs_per_jd,
            drop_skill_rate=args.drop_skill_rate,
            exp_noise_years=args.exp_noise,
        )
        mode_label = "BENCHMARK CSV (Clean vs Perturbed 10% Skills / ±0.2 yrs)"
    else:
        summary = evaluate_from_golden_set(
            matcher=matcher,
            raw_cvs_dir=settings.golden_raw_cvs_dir,
            ground_truth_dir=settings.golden_ground_truth_dir,
            train_csv_path=settings.train_pairs_path,
            max_jds=args.max_jds,
            use_llm=not args.no_llm,
        )
        if summary.total_pairs == 0:
            print(
                "[WARN] Không tìm thấy cặp file khớp nhau trong "
                f"{settings.golden_raw_cvs_dir} và {settings.golden_ground_truth_dir}.\n"
                "Hãy chạy với cờ `--benchmark-csv` để kiểm thử trên train_pairs.csv."
            )
            return 0
        mode_label = "GOLDEN SET (Ground Truth vs Automated Extraction)"

    md_report = format_sensitivity_markdown(summary, mode_label=mode_label)
    report_path = settings.reports_dir / "phase5_sensitivity_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md_report, encoding="utf-8")

    print("\n" + md_report)
    print(f"[OK] Đã lưu báo cáo Sensitivity Test tại: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
