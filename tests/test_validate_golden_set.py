"""Integration tests for `scripts/validate_golden_set.py` using pytest `tmp_path`."""

import json
from pathlib import Path

from scripts.validate_golden_set import main


def _build_cv(
    cv_id: str,
    skills: list[str],
    start_date: str = "2022-01",
    end_date: str = "2024-03",
    degree: str = "bachelor",
) -> dict:
    return {
        "cv_id": cv_id,
        "layout_type": "single_column",
        "skills": [
            {
                "name": skill,
                "category": "hard_skill",
                "evidence_quote": f"Proficient in {skill}",
            }
            for skill in skills
        ],
        "work_experience": [
            {
                "role_title": "ML Engineer",
                "company": "TechLab",
                "start_date": start_date,
                "end_date": end_date,
                "responsibilities": ["Built CV-JD matching pipeline"],
                "evidence_quote": f"ML Engineer at TechLab ({start_date} - {end_date})",
            }
        ],
        "education": [
            {
                "degree": degree,
                "major": "Computer Science",
                "institution": "HUST",
                "gpa": 3.6,
                "gpa_scale": 4.0,
                "evidence_quote": f"{degree} in Computer Science at HUST",
            }
        ],
        "projects": [],
        "certifications": [],
        "total_experience_years": None,
    }


def test_validate_directory_mode_with_valid_and_invalid_json(tmp_path: Path, capsys) -> None:
    gt_dir = tmp_path / "ground_truth"
    gt_dir.mkdir()

    (gt_dir / "cv_valid.json").write_text(
        json.dumps(_build_cv("cv_valid", ["Python", "SQL", "FastAPI"])),
        encoding="utf-8",
    )

    exit_ok = main(["--dir", str(gt_dir), "--schema", "cv"])
    out_ok = capsys.readouterr().out
    assert exit_ok == 0
    assert "100% file đạt chuẩn schema" in out_ok

    # Introduce an invalid file (invalid date + missing evidence_quote)
    bad_cv = _build_cv("cv_invalid", ["Python"])
    bad_cv["work_experience"][0]["start_date"] = "2022/01"
    bad_cv["skills"][0]["evidence_quote"] = ""
    (gt_dir / "cv_invalid.json").write_text(json.dumps(bad_cv), encoding="utf-8")

    exit_err = main(["--dir", str(gt_dir), "--schema", "cv"])
    out_err = capsys.readouterr().out
    assert exit_err == 1
    assert "cv_invalid.json" in out_err
    assert "start_date" in out_err
    assert "evidence_quote" in out_err


def test_compare_annotators_flags_skill_and_date_or_degree_mismatch(
    tmp_path: Path,
    capsys,
) -> None:
    dir_a = tmp_path / "annotator_a"
    dir_b = tmp_path / "annotator_b"
    dir_a.mkdir()
    dir_b.mkdir()

    # 1. Exact agreement pair (case-insensitive skills, identical degree & dates)
    (dir_a / "cv_agree.json").write_text(
        json.dumps(_build_cv("cv_agree", ["Python", "SQL"])),
        encoding="utf-8",
    )
    (dir_b / "cv_agree.json").write_text(
        json.dumps(_build_cv("cv_agree", ["python", "sql"])),
        encoding="utf-8",
    )

    # 2. Intentionally differs by 1 skill (3 vs 2 -> F1 = 0.80 < 0.90) AND 1 work date
    (dir_a / "cv_diff_skill_and_date.json").write_text(
        json.dumps(
            _build_cv(
                "cv_diff_skill_and_date",
                ["Python", "SQL", "Docker"],
                start_date="2022-01",
                end_date="2024-03",
            )
        ),
        encoding="utf-8",
    )
    (dir_b / "cv_diff_skill_and_date.json").write_text(
        json.dumps(
            _build_cv(
                "cv_diff_skill_and_date",
                ["Python", "SQL"],
                start_date="2022-02",
                end_date="2024-03",
            )
        ),
        encoding="utf-8",
    )

    # 3. Skills F1 == 1.0 but Degree EM == 0 (must still be flagged for review)
    (dir_a / "cv_diff_degree.json").write_text(
        json.dumps(_build_cv("cv_diff_degree", ["Python", "SQL"], degree="bachelor")),
        encoding="utf-8",
    )
    (dir_b / "cv_diff_degree.json").write_text(
        json.dumps(_build_cv("cv_diff_degree", ["Python", "SQL"], degree="master")),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--compare-annotators",
            "--dir-a",
            str(dir_a),
            "--dir-b",
            str(dir_b),
            "--f1-threshold",
            "0.90",
        ]
    )
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "[CẦN HỌP CHỐT]" in output
    assert "cv_diff_skill_and_date.json" in output
    assert "WorkDates EM = 0" in output
    assert "cv_diff_degree.json" in output
    assert "Degree EM = 0" in output
    assert "cv_agree.json" not in output.split("[CẦN HỌP CHỐT]")[1]
