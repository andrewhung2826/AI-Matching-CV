"""Ablation Study evaluation for Phase 3 CV extraction (Baseline vs Raw LLM vs Full Pipeline)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings  # noqa: E402
from src.extractor.baseline_parser import extract_cv_baseline  # noqa: E402
from src.extractor.llm_parser import ExtractionError, LLMClient, build_llm_client, extract_cv  # noqa: E402
from src.extractor.verifier import (  # noqa: E402
    calculate_total_experience,
    verify_and_enrich_cv,
    verify_evidence,
)
from src.pii.anonymizer import read_and_anonymize  # noqa: E402
from src.schemas import CVExtracted, DegreeLevel, Education, SkillItem, WorkExperience  # noqa: E402

DEMO_REFERENCE_DATE = date(2026, 6, 1)


@dataclass(frozen=True)
class EvalSample:
    """Single paired evaluation sample containing anonymized source text and ground truth."""

    cv_id: str
    source_text: str
    ground_truth: CVExtracted
    layout_type: str = "single_column"
    page_images_png: Optional[list[bytes]] = None


@dataclass(frozen=True)
class ConfigMetrics:
    """Aggregated Ablation Study metrics for one extraction configuration."""

    name: str
    schema_validity_rate: float
    hallucination_rate: float
    skill_precision: float
    skill_recall: float
    skill_f1: float
    experience_mae: float
    consistency_rate: float


def compute_skill_prf(predicted: CVExtracted, ground_truth: CVExtracted) -> tuple[float, float, float]:
    """Compute case-insensitive Precision, Recall, and F1 over extracted skill names."""
    pred_set = {s.name.strip().lower() for s in predicted.skills if s.name.strip()}
    gt_set = {s.name.strip().lower() for s in ground_truth.skills if s.name.strip()}

    if not pred_set and not gt_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not gt_set:
        return 0.0, 0.0, 0.0

    tp = len(pred_set & gt_set)
    precision = tp / len(pred_set)
    recall = tp / len(gt_set)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def compute_consistency_rate(runs_by_sample: list[list[Optional[CVExtracted]]]) -> float:
    """Measure how consistently each sample produces identical skills and years across N runs."""
    if not runs_by_sample:
        return 0.0

    consistent_samples = 0
    for sample_runs in runs_by_sample:
        if not sample_runs or any(cv is None for cv in sample_runs):
            continue
        if len(sample_runs) == 1:
            consistent_samples += 1
            continue

        signatures = {
            (
                frozenset(s.name.strip().lower() for s in cv.skills if s.name.strip()),
                cv.total_experience_years,
            )
            for cv in sample_runs
            if cv is not None
        }
        if len(signatures) == 1:
            consistent_samples += 1

    return consistent_samples / len(runs_by_sample)


def evaluate_configuration(
    config_name: str,
    samples: list[EvalSample],
    runs: int,
    predictor_fn,
    reference_date: Optional[date] = None,
) -> ConfigMetrics:
    """Evaluate a single extractor configuration across `samples` and `runs`."""
    total_attempts = len(samples) * runs
    valid_count = 0
    hallucination_rates: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    exp_errors: list[float] = []
    runs_by_sample: list[list[Optional[CVExtracted]]] = [[] for _ in samples]

    for s_idx, sample in enumerate(samples):
        gt_years = (
            sample.ground_truth.total_experience_years
            if sample.ground_truth.total_experience_years is not None
            else calculate_total_experience(
                sample.ground_truth.work_experience,
                reference_date=reference_date,
            )
        )

        for _ in range(runs):
            try:
                pred_cv = predictor_fn(sample)
                valid_count += 1
            except (ExtractionError, ValueError):
                runs_by_sample[s_idx].append(None)
                continue

            runs_by_sample[s_idx].append(pred_cv)

            _, ev_report = verify_evidence(
                pred_cv,
                source_text=sample.source_text,
                threshold=settings.evidence_fuzzy_threshold,
                drop_unverified=False,
            )
            hallucination_rates.append(ev_report.hallucination_rate)

            p, r, f1 = compute_skill_prf(pred_cv, sample.ground_truth)
            precisions.append(p)
            recalls.append(r)
            f1s.append(f1)

            pred_years = (
                pred_cv.total_experience_years
                if pred_cv.total_experience_years is not None
                else calculate_total_experience(
                    pred_cv.work_experience,
                    reference_date=reference_date,
                )
            )
            exp_errors.append(abs(pred_years - gt_years))

    return ConfigMetrics(
        name=config_name,
        schema_validity_rate=(valid_count / total_attempts) if total_attempts else 0.0,
        hallucination_rate=(sum(hallucination_rates) / len(hallucination_rates)) if hallucination_rates else 0.0,
        skill_precision=(sum(precisions) / len(precisions)) if precisions else 0.0,
        skill_recall=(sum(recalls) / len(recalls)) if recalls else 0.0,
        skill_f1=(sum(f1s) / len(f1s)) if f1s else 0.0,
        experience_mae=(sum(exp_errors) / len(exp_errors)) if exp_errors else 0.0,
        consistency_rate=compute_consistency_rate(runs_by_sample),
    )


def _build_offline_demo_samples() -> tuple[list[EvalSample], dict[str, str]]:
    """Build synthetic CVs, ground truth, and simulated flawed Raw LLM JSON payloads."""
    samples: list[EvalSample] = [
        EvalSample(
            cv_id="demo_cv_01",
            source_text=(
                "[NAME] - Backend Engineer\n"
                "Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS\n"
                "Work Experience:\n"
                "- Backend Engineer at TechVN (2022-01 - 2023-12)\n"
                "- Part-time AI Engineer at LabX (2023-01 - 2024-06)\n"
                "Education: B.S. in Computer Science, GPA: 3.6/4.0\n"
            ),
            ground_truth=CVExtracted(
                cv_id="demo_cv_01",
                skills=[
                    SkillItem(name="Python", category="hard_skill", evidence_quote="Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS"),
                    SkillItem(name="FastAPI", category="tool_framework", evidence_quote="Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS"),
                    SkillItem(name="PostgreSQL", category="tool_framework", evidence_quote="Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS"),
                    SkillItem(name="Docker", category="tool_framework", evidence_quote="Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS"),
                    SkillItem(name="React", category="tool_framework", evidence_quote="Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS"),
                ],
                work_experience=[
                    WorkExperience(role_title="Backend Engineer", company="TechVN", start_date="2022-01", end_date="2023-12", evidence_quote="- Backend Engineer at TechVN (2022-01 - 2023-12)"),
                    WorkExperience(role_title="Part-time AI Engineer", company="LabX", start_date="2023-01", end_date="2024-06", evidence_quote="- Part-time AI Engineer at LabX (2023-01 - 2024-06)"),
                ],
                education=[
                    Education(degree=DegreeLevel.BACHELOR, major="Computer Science", gpa=3.6, gpa_scale=4.0, evidence_quote="Education: B.S. in Computer Science, GPA: 3.6/4.0"),
                ],
                total_experience_years=2.5,
            ),
        ),
        EvalSample(
            cv_id="demo_cv_02",
            source_text=(
                "[NAME]\n"
                "Machine Learning Engineer\n"
                "Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP\n"
                "Kinh nghiệm làm việc:\n"
                "- ML Engineer tại DataCorp (2023-01 - 2025-12)\n"
                "- Đạt chứng chỉ AWS Cloud và sử dụng Git hàng ngày.\n"
                "Học vấn: Thạc sĩ Khoa học Dữ liệu, GPA: 8.7/10.0\n"
            ),
            ground_truth=CVExtracted(
                cv_id="demo_cv_02",
                skills=[
                    SkillItem(name="Python", category="hard_skill", evidence_quote="Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP"),
                    SkillItem(name="Scikit-learn", category="tool_framework", evidence_quote="Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP"),
                    SkillItem(name="XGBoost", category="tool_framework", evidence_quote="Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP"),
                    SkillItem(name="Pandas", category="tool_framework", evidence_quote="Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP"),
                    SkillItem(name="SHAP", category="tool_framework", evidence_quote="Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP"),
                    SkillItem(name="AWS", category="hard_skill", evidence_quote="- Đạt chứng chỉ AWS Cloud và sử dụng Git hàng ngày."),
                    SkillItem(name="Git", category="tool_framework", evidence_quote="- Đạt chứng chỉ AWS Cloud và sử dụng Git hàng ngày."),
                ],
                work_experience=[
                    WorkExperience(role_title="ML Engineer", company="DataCorp", start_date="2023-01", end_date="2025-12", evidence_quote="- ML Engineer tại DataCorp (2023-01 - 2025-12)"),
                ],
                education=[
                    Education(degree=DegreeLevel.MASTER, major="Khoa học Dữ liệu", gpa=8.7, gpa_scale=10.0, evidence_quote="Học vấn: Thạc sĩ Khoa học Dữ liệu, GPA: 8.7/10.0"),
                ],
                total_experience_years=3.0,
            ),
        ),
    ]

    # Simulated Raw LLM responses showing synonym drift, missed skills, and a hallucinated quote
    simulated_raw_responses: dict[str, str] = {
        "demo_cv_01": json.dumps(
            {
                "cv_id": "demo_cv_01",
                "layout_type": "single_column",
                "skills": [
                    {"name": "Python", "category": "hard_skill", "evidence_quote": "Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS"},
                    {"name": "FastAPI", "category": "tool_framework", "evidence_quote": "Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS"},
                    {"name": "postgres", "category": "tool_framework", "evidence_quote": "Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS"},
                    {"name": "ReactJS", "category": "tool_framework", "evidence_quote": "Skills: Python, FastAPI, PostgreSQL, Docker, ReactJS"},
                    # Hallucinated skill not in source_text
                    {"name": "Kubernetes", "category": "tool_framework", "evidence_quote": "Managed 50-node Kubernetes production cluster"},
                ],
                "work_experience": [
                    {"role_title": "Backend Engineer", "company": "TechVN", "start_date": "2022-01", "end_date": "2023-12", "responsibilities": [], "evidence_quote": "- Backend Engineer at TechVN (2022-01 - 2023-12)"},
                    {"role_title": "Part-time AI Engineer", "company": "LabX", "start_date": "2023-01", "end_date": "2024-06", "responsibilities": [], "evidence_quote": "- Part-time AI Engineer at LabX (2023-01 - 2024-06)"},
                ],
                "education": [
                    {"degree": "bachelor", "major": "Computer Science", "gpa": 3.6, "gpa_scale": 4.0, "evidence_quote": "Education: B.S. in Computer Science, GPA: 3.6/4.0"},
                ],
                "projects": [],
                "certifications": [],
                "total_experience_years": None,
            },
            ensure_ascii=False,
        ),
        "demo_cv_02": json.dumps(
            {
                "cv_id": "demo_cv_02",
                "layout_type": "single_column",
                "skills": [
                    {"name": "py", "category": "hard_skill", "evidence_quote": "Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP"},
                    {"name": "sklearn", "category": "tool_framework", "evidence_quote": "Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP"},
                    {"name": "XGBoost", "category": "tool_framework", "evidence_quote": "Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP"},
                    {"name": "Pandas", "category": "tool_framework", "evidence_quote": "Kỹ năng: Python, Scikit-learn, XGBoost, Pandas, SHAP"},
                    # Hallucinated skill
                    {"name": "TensorFlow", "category": "tool_framework", "evidence_quote": "Deployed TensorFlow Serving pipelines"},
                ],
                "work_experience": [
                    {"role_title": "ML Engineer", "company": "DataCorp", "start_date": "2023-01", "end_date": "2025-12", "responsibilities": [], "evidence_quote": "- ML Engineer tại DataCorp (2023-01 - 2025-12)"},
                ],
                "education": [
                    {"degree": "master", "major": "Khoa học Dữ liệu", "gpa": 8.7, "gpa_scale": 10.0, "evidence_quote": "Học vấn: Thạc sĩ Khoa học Dữ liệu, GPA: 8.7/10.0"},
                ],
                "projects": [],
                "certifications": [],
                "total_experience_years": None,
            },
            ensure_ascii=False,
        ),
    }
    return samples, simulated_raw_responses


class _OfflineMockLLMClient:
    """Deterministic mock LLM client used in `--offline-demo` mode."""

    def __init__(self, payload_by_cv_id: dict[str, str]) -> None:
        self.payload_by_cv_id = payload_by_cv_id

    def generate_json(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        schema_cls,
        images_png: Optional[list[bytes]] = None,
    ) -> str:
        prompt_text = messages[0]["content"]
        for cv_id, payload in self.payload_by_cv_id.items():
            if f"cv_id: {cv_id}" in prompt_text:
                return payload
        raise ExtractionError("Không tìm thấy payload demo cho CV.")


def _load_golden_samples(raw_cvs_dir: Path, ground_truth_dir: Path) -> list[EvalSample]:
    """Load paired raw CV files and golden ground truth JSON files."""
    if not raw_cvs_dir.exists() or not ground_truth_dir.exists():
        return []

    gt_by_stem = {p.stem: p for p in sorted(ground_truth_dir.glob("*.json"))}
    samples: list[EvalSample] = []

    for cv_path in sorted(raw_cvs_dir.iterdir()):
        if cv_path.suffix.lower() not in {".pdf", ".docx"}:
            continue
        gt_path = gt_by_stem.get(cv_path.stem)
        if gt_path is None:
            continue

        gt_payload = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_cv = CVExtracted.model_validate(gt_payload)
        doc, anon = read_and_anonymize(cv_path)
        samples.append(
            EvalSample(
                cv_id=cv_path.stem,
                source_text=anon.anonymized_text,
                ground_truth=gt_cv,
                layout_type=doc.detected_layout,
                page_images_png=doc.page_images_png if doc.is_scanned else None,
            )
        )
    return samples


def print_ablation_table(results: list[ConfigMetrics], sample_count: int, runs: int, mode_label: str) -> None:
    """Print formatted Ablation Study comparison table."""
    print(f"\n=== ABLATION STUDY PHASE 3 ({mode_label} | {sample_count} CVs | {runs} run(s)) ===")
    header = (
        f"{'Cấu hình':<30} | {'Valid%':>6} | {'Halluc%':>7} | "
        f"{'Skill P':>7} | {'Skill R':>7} | {'Skill F1':>8} | {'Exp MAE':>7} | {'Consist%':>8}"
    )
    print(header)
    print("-" * len(header))
    for m in results:
        print(
            f"{m.name:<30} | "
            f"{m.schema_validity_rate * 100:>5.1f}% | "
            f"{m.hallucination_rate * 100:>6.2f}% | "
            f"{m.skill_precision * 100:>6.1f}% | "
            f"{m.skill_recall * 100:>6.1f}% | "
            f"{m.skill_f1 * 100:>7.1f}% | "
            f"{m.experience_mae:>7.2f} | "
            f"{m.consistency_rate * 100:>7.1f}%"
        )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy Ablation Study đánh giá Phase 3 Extraction & Verification."
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Số lần chạy lặp lại mỗi CV để đo Consistency Rate (mặc định: 1).",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "ollama"],
        default=None,
        help="Ghi đè LLM_PROVIDER trong .env.",
    )
    parser.add_argument(
        "--offline-demo",
        action="store_true",
        help="Chạy thử nghiệm offline với dữ liệu giả lập (không cần API key).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.runs < 1:
        raise ValueError("--runs phải >= 1")

    if args.offline_demo:
        samples, mock_payloads = _build_offline_demo_samples()
        llm_client: LLMClient = _OfflineMockLLMClient(mock_payloads)
        ref_date: Optional[date] = DEMO_REFERENCE_DATE
        mode_label = "OFFLINE DEMO"
    else:
        samples = _load_golden_samples(
            settings.golden_raw_cvs_dir,
            settings.golden_ground_truth_dir,
        )
        if not samples:
            print(
                "[WARN] Không tìm thấy cặp file khớp nhau giữa "
                f"{settings.golden_raw_cvs_dir} và {settings.golden_ground_truth_dir}.\n"
                "Hãy bổ sung cặp CV gốc + ground truth JSON, hoặc chạy với cờ --offline-demo."
            )
            return 0
        llm_client = build_llm_client(provider=args.provider)
        ref_date = None
        mode_label = f"GOLDEN SET ({args.provider or settings.llm_provider})"

    def _run_baseline(sample: EvalSample) -> CVExtracted:
        return extract_cv_baseline(
            sample.source_text,
            cv_id=sample.cv_id,
            layout_type=sample.layout_type,  # type: ignore[arg-type]
            reference_date=ref_date,
        )

    def _run_raw_llm(sample: EvalSample) -> CVExtracted:
        return extract_cv(
            anonymized_text=sample.source_text,
            cv_id=sample.cv_id,
            layout_type=sample.layout_type,
            page_images_png=sample.page_images_png,
            client=llm_client,
        )

    def _run_full_pipeline(sample: EvalSample) -> CVExtracted:
        raw_cv = _run_raw_llm(sample)
        verified_cv, _ = verify_and_enrich_cv(
            raw_cv,
            source_text=sample.source_text,
            reference_date=ref_date,
        )
        return verified_cv

    metrics = [
        evaluate_configuration("1. Baseline Regex", samples, args.runs, _run_baseline, ref_date),
        evaluate_configuration("2. Raw LLM (No Verifier)", samples, args.runs, _run_raw_llm, ref_date),
        evaluate_configuration("3. Full Pipeline (LLM+Verif)", samples, args.runs, _run_full_pipeline, ref_date),
    ]
    print_ablation_table(metrics, sample_count=len(samples), runs=args.runs, mode_label=mode_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
