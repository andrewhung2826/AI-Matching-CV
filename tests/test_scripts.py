"""Unit tests for Phase 1 data preparation and golden-set validation scripts."""

import json
from pathlib import Path

import pandas as pd

from scripts.prepare_train_data import (
    OUTPUT_COLUMNS,
    clean_and_normalize_dataframe,
    generate_hard_negatives,
)
from scripts.validate_golden_set import (
    compare_annotators,
    validate_directory,
)


def _sample_cv_payload(cv_id: str, skills: list[str], degree: str = "bachelor") -> dict:
    return {
        "cv_id": cv_id,
        "layout_type": "single_column",
        "skills": [
            {
                "name": skill,
                "category": "hard_skill",
                "evidence_quote": f"Experienced in {skill}",
            }
            for skill in skills
        ],
        "work_experience": [
            {
                "role_title": "Software Engineer",
                "company": "Acme",
                "start_date": "2022-01",
                "end_date": "2024-01",
                "responsibilities": ["Built APIs"],
                "evidence_quote": "Software Engineer at Acme (2022-01 - 2024-01)",
            }
        ],
        "education": [
            {
                "degree": degree,
                "major": "CS",
                "institution": "University",
                "evidence_quote": "Bachelor in CS",
            }
        ],
    }


def test_clean_and_normalize_netsol_and_hard_negatives() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "input": json.dumps(
                    {
                        "resume": "Python FastAPI PostgreSQL backend engineer 3 years experience",
                        "job_description": "Backend Engineer Python FastAPI PostgreSQL microservices",
                    }
                ),
                "output": json.dumps(
                    {
                        "valid_resume_and_jd": True,
                        "scores": {
                            "macro_scores": [{"criteria": "backend", "score": 8}],
                            "aggregated_scores": {"macro_scores": 8.4, "micro_scores": 8.8},
                        },
                    }
                ),
            },
            # Duplicate pair should be dropped
            {
                "input": json.dumps(
                    {
                        "resume": "Python FastAPI PostgreSQL backend engineer 3 years experience",
                        "job_description": "Backend Engineer Python FastAPI PostgreSQL microservices",
                    }
                ),
                "output": json.dumps(
                    {
                        "valid_resume_and_jd": True,
                        "scores": {
                            "macro_scores": [{"criteria": "backend", "score": 8}],
                            "aggregated_scores": {"macro_scores": 8.4, "micro_scores": 8.8},
                        },
                    }
                ),
            },
            {
                "input": json.dumps(
                    {
                        "resume": "React TypeScript frontend developer CSS UI components",
                        "job_description": "Frontend Engineer React TypeScript NextJS Tailwind",
                    }
                ),
                "output": json.dumps(
                    {
                        "valid_resume_and_jd": True,
                        "aggregated_scores": {"macro": 78.0, "micro": 82.0},
                    }
                ),
            },
            {
                "input": json.dumps(
                    {
                        "resume": "Java Spring Boot Kubernetes backend engineer",
                        "job_description": "Backend Engineer Java Spring Boot Kafka Kubernetes",
                    }
                ),
                "output": json.dumps(
                    {
                        "valid_resume_and_jd": True,
                        "aggregated_scores": {"macro": 70.0, "micro": 72.0},
                    }
                ),
            },
            # Invalid record should be filtered out
            {
                "input": json.dumps({"resume": "Empty", "job_description": "Invalid"}),
                "output": json.dumps({"valid_resume_and_jd": False}),
            },
        ]
    )

    clean_df = clean_and_normalize_dataframe(raw_df)
    assert list(clean_df.columns) == OUTPUT_COLUMNS
    assert len(clean_df) == 3
    assert set(clean_df["label"]).issubset({"Not Matched", "Potential", "Strong Match"})

    hn_df = generate_hard_negatives(clean_df, ratio=0.5, seed=42)
    assert len(hn_df) >= 1
    assert (hn_df["label"] == "Not Matched").all()
    assert (hn_df["score"] <= 30.0).all()

    base_pairs = set(zip(clean_df["cv_id"], clean_df["jd_id"]))
    hn_pairs = set(zip(hn_df["cv_id"], hn_df["jd_id"]))
    assert base_pairs.isdisjoint(hn_pairs)


def test_validate_golden_directory_and_compare_annotators(tmp_path: Path, capsys) -> None:
    gt_dir = tmp_path / "ground_truth"
    ann_a = tmp_path / "annotator_a"
    ann_b = tmp_path / "annotator_b"
    gt_dir.mkdir()
    ann_a.mkdir()
    ann_b.mkdir()

    # Valid file in ground_truth
    (gt_dir / "cv_01.json").write_text(
        json.dumps(_sample_cv_payload("cv_01", ["Python", "SQL"])),
        encoding="utf-8",
    )
    assert validate_directory(gt_dir, schema_mode="cv") == 0

    # Invalid file (bad date) should fail with exit code 1 and report field
    bad_payload = _sample_cv_payload("cv_02", ["Python"])
    bad_payload["work_experience"][0]["start_date"] = "2022/01"
    (gt_dir / "cv_02.json").write_text(json.dumps(bad_payload), encoding="utf-8")
    assert validate_directory(gt_dir, schema_mode="cv") == 1
    captured = capsys.readouterr()
    assert "cv_02.json" in captured.out
    assert "start_date" in captured.out

    # Compare annotators: cv_ok has F1 = 1.0 (case-insensitive), cv_low has F1 < 0.90
    (ann_a / "cv_ok.json").write_text(
        json.dumps(_sample_cv_payload("cv_ok", ["Python", "SQL"])),
        encoding="utf-8",
    )
    (ann_b / "cv_ok.json").write_text(
        json.dumps(_sample_cv_payload("cv_ok", ["python", "sql"])),
        encoding="utf-8",
    )

    (ann_a / "cv_low.json").write_text(
        json.dumps(_sample_cv_payload("cv_low", ["Python", "SQL", "Docker"])),
        encoding="utf-8",
    )
    (ann_b / "cv_low.json").write_text(
        json.dumps(_sample_cv_payload("cv_low", ["Python"])),
        encoding="utf-8",
    )

    assert compare_annotators(ann_a, ann_b, f1_threshold=0.90) == 0
    iaa_output = capsys.readouterr().out
    assert "cv_low.json" in iaa_output
    assert "Skills F1 trung bình" in iaa_output
