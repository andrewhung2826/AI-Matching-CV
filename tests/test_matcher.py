"""Unit and integration tests for Phase 4 features, GroupKFold training, SHAP, and explainer."""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.explainer.llm_explainer import attach_explanation, generate_explanation
from src.features.embedder import LightweightHashEmbedder
from src.features.feature_builder import FEATURE_NAMES, build_pair_features, extract_jd_heuristics
from src.matcher.predictor import CVJDMatcher
from src.matcher.train import train_and_evaluate
from src.schemas import (
    CVExtracted,
    DegreeLevel,
    Education,
    JDExtracted,
    MatchResult,
    ShapFactor,
    SkillItem,
    WorkExperience,
)


def test_build_pair_features_completeness_finite_and_edge_cases() -> None:
    embedder = LightweightHashEmbedder()

    cv = CVExtracted(
        cv_id="cv_01",
        skills=[
            SkillItem(name="py", evidence_quote="Python developer"),
            SkillItem(name="ReactJS", evidence_quote="ReactJS frontend"),
            SkillItem(name="Docker", evidence_quote="Docker containers"),
        ],
        work_experience=[
            WorkExperience(
                role_title="Backend Engineer",
                start_date="2022-01",
                end_date="2024-12",
                responsibilities=["Built FastAPI microservices"],
                evidence_quote="Backend Engineer",
            )
        ],
        education=[
            Education(degree=DegreeLevel.MASTER, evidence_quote="Master in CS")
        ],
        total_experience_years=3.0,
    )
    jd = JDExtracted(
        jd_id="jd_01",
        role_title="Fullstack Engineer",
        must_have_skills=["Python", "PostgreSQL"],
        nice_to_have_skills=["Docker"],
        min_years_exp=0.0,  # Zero division guard
        required_education=DegreeLevel.BACHELOR,
        responsibilities=["Develop REST APIs"],
    )

    feats = build_pair_features(
        cv=cv,
        jd=jd,
        cv_text="Python ReactJS Docker Backend Engineer FastAPI",
        jd_text="Python PostgreSQL Docker REST APIs",
        embedder=embedder,
        tfidf_vectorizer=None,
    )

    assert list(feats.keys()) == FEATURE_NAMES
    assert len(feats) == 13
    for val in feats.values():
        assert isinstance(val, float)
        assert math.isfinite(val)

    assert feats["must_have_skill_recall"] == pytest.approx(0.5)
    assert feats["nice_to_have_skill_recall"] == pytest.approx(1.0)
    assert feats["missing_must_have_count"] == 1.0
    assert feats["exp_ratio"] == 1.0
    assert feats["education_match"] == 1.0

    # Empty CV & empty JD edge case: no NaN/Inf, must_have_skill_recall defaults to 1.0
    empty_cv = CVExtracted(cv_id="cv_empty")
    empty_jd = JDExtracted(jd_id="jd_empty", role_title="Any")
    empty_feats = build_pair_features(empty_cv, empty_jd, "", "", embedder=embedder)
    assert len(empty_feats) == 13
    assert all(math.isfinite(v) for v in empty_feats.values())
    assert empty_feats["must_have_skill_recall"] == 1.0
    assert empty_feats["nice_to_have_skill_recall"] == 0.0
    assert empty_feats["skill_jaccard"] == 0.0


def _build_synthetic_train_df() -> pd.DataFrame:
    rows = []
    domains = [
        ("Python FastAPI PostgreSQL Docker", "Backend Engineer Python FastAPI PostgreSQL 2 years"),
        ("React TypeScript Next.js Tailwind", "Frontend Developer React TypeScript Next.js 2 years"),
        ("PyTorch Scikit-learn XGBoost Python", "Machine Learning Engineer Python XGBoost 3 years"),
        ("Java Spring Boot Kubernetes Kafka", "Java Backend Engineer Spring Boot Kafka 3 years"),
        ("SQL Power BI Tableau Excel Python", "Data Analyst SQL Power BI Excel 1 year"),
        ("AWS Terraform Docker Linux CI/CD", "DevOps Engineer AWS Terraform Docker 3 years"),
    ]
    pair_idx = 0
    for jd_i, (good_skills, jd_text) in enumerate(domains):
        jd_id = f"jd_{jd_i + 1:02d}"
        # Strong match, potential, and weak match per JD
        candidates = [
            (f"cv_{jd_i}_a", f"Skills: {good_skills}\nExperience (2021-01 - 2024-12)\nBachelor in CS", "Strong Match", 88.0),
            (f"cv_{jd_i}_b", f"Skills: {good_skills.split()[0]}, Git\nExperience (2023-01 - 2024-06)\nBachelor", "Potential", 62.0),
            (f"cv_{jd_i}_c", "Skills: Photoshop, Excel\nExperience (2024-01 - 2024-06)", "Not Matched", 22.0),
        ]
        for cv_id, cv_text, label, score in candidates:
            pair_idx += 1
            rows.append(
                {
                    "pair_id": f"pair_{pair_idx:03d}",
                    "jd_id": jd_id,
                    "cv_id": cv_id,
                    "cv_text": cv_text,
                    "jd_text": jd_text,
                    "label": label,
                    "score": score,
                }
            )
    return pd.DataFrame(rows)


def test_groupkfold_training_and_shap_predictor(tmp_path: Path) -> None:
    df = _build_synthetic_train_df()
    embedder = LightweightHashEmbedder()
    bundle_path = tmp_path / "matcher_bundle.joblib"
    report_path = tmp_path / "benchmark.md"

    result = train_and_evaluate(
        df=df,
        embedder=embedder,
        bundle_path=bundle_path,
        report_path=report_path,
        n_splits=5,
        seed=42,
    )

    assert bundle_path.exists()
    assert report_path.exists()
    model_names = {r["model_name"] for r in result["cv_metrics"]}
    assert model_names == {
        "Ridge",
        "RandomForestRegressor",
        "LGBMRegressor",
        "XGBRegressor",
    }

    matcher = CVJDMatcher(bundle_path=bundle_path, embedder=embedder)
    cv = CVExtracted(
        cv_id="cv_test",
        skills=[SkillItem(name="Python", evidence_quote="Python")],
        work_experience=[
            WorkExperience(
                role_title="ML Engineer",
                start_date="2021-01",
                end_date="2024-12",
                evidence_quote="ML Engineer",
            )
        ],
        education=[Education(degree=DegreeLevel.BACHELOR, evidence_quote="Bachelor")],
        total_experience_years=4.0,
    )
    jd = JDExtracted(
        jd_id="jd_test",
        role_title="ML Engineer",
        must_have_skills=["Python", "Docker"],
        min_years_exp=2.0,
        required_education=DegreeLevel.BACHELOR,
    )

    match_res = matcher.predict_match(
        cv=cv,
        jd=jd,
        cv_text="Skills: Python\nML Engineer 4 years Bachelor",
        jd_text="ML Engineer Python Docker 2 years Bachelor",
    )

    assert isinstance(match_res, MatchResult)
    assert 0.0 <= match_res.match_score <= 100.0
    assert match_res.missing_must_have_skills == ["Docker"]
    assert len(match_res.top_positive_factors) <= 3
    assert len(match_res.top_negative_factors) <= 3
    assert all(f.impact_score > 0.0 for f in match_res.top_positive_factors)
    assert all(f.impact_score < 0.0 for f in match_res.top_negative_factors)

    # Also verify LinearExplainer branch when Ridge pipeline is loaded
    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("regressor", Ridge(alpha=1.0))])
    X_bg = np.random.default_rng(42).normal(size=(15, len(FEATURE_NAMES)))
    y_bg = X_bg[:, 0] * 10.0 + 50.0
    X_bg_df = pd.DataFrame(X_bg, columns=FEATURE_NAMES)
    ridge_pipe.fit(X_bg_df, y_bg)
    ridge_bundle_path = tmp_path / "ridge_bundle.joblib"
    bundle = joblib.load(bundle_path)
    bundle["model"] = ridge_pipe
    bundle["model_name"] = "Ridge"
    bundle["background_data"] = X_bg_df
    joblib.dump(bundle, ridge_bundle_path)

    ridge_matcher = CVJDMatcher(bundle_path=ridge_bundle_path, embedder=embedder)
    ridge_res = ridge_matcher.predict_match(cv, jd, "Python", "Python Docker")
    assert 0.0 <= ridge_res.match_score <= 100.0
    assert all(f.impact_score > 0.0 for f in ridge_res.top_positive_factors)
    assert all(f.impact_score < 0.0 for f in ridge_res.top_negative_factors)


def test_llm_explainer_mock_and_503_fallback() -> None:
    sample_result = MatchResult(
        cv_id="cv_01",
        jd_id="jd_01",
        match_score=72.5,
        match_label="Potential",
        missing_must_have_skills=["Kubernetes"],
        top_positive_factors=[
            ShapFactor(feature_name="must_have_skill_recall", impact_score=8.4),
            ShapFactor(feature_name="emb_sim_full", impact_score=4.1),
        ],
        top_negative_factors=[
            ShapFactor(feature_name="missing_must_have_count", impact_score=-3.2),
        ],
    )

    class _GoodMockExplainer:
        def __init__(self) -> None:
            self.last_temp = None
            self.last_user_prompt = ""

        def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
            self.last_temp = temperature
            self.last_user_prompt = user_prompt
            return (
                "The candidate achieved 72.50/100 (Potential), driven by Required Skills Match Rate "
                "and Overall Semantic Similarity, while missing Kubernetes."
            )

    good_client = _GoodMockExplainer()
    exp_llm = generate_explanation(sample_result, language="en", use_llm=True, client=good_client)
    assert good_client.last_temp == 0.2
    assert "72.50" in exp_llm
    assert "Kubernetes" in exp_llm
    assert "Required Skills Match Rate" in good_client.last_user_prompt
    assert "Overall Semantic Similarity" in good_client.last_user_prompt
    assert "Missing Required Skills Count" in good_client.last_user_prompt
    for raw_var in (
        "must_have_skill_recall",
        "emb_sim_full",
        "missing_must_have_count",
        "tfidf_cosine",
        "emb_sim_experience",
        "education_match",
    ):
        assert raw_var not in good_client.last_user_prompt

    class _Error503Explainer:
        def generate_text(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
            raise RuntimeError("503 UNAVAILABLE: Service temporarily overloaded")

    attached = attach_explanation(sample_result, use_llm=True, client=_Error503Explainer())
    assert attached.explanation
    assert "72.50/100" in attached.explanation
    assert "Potential" in attached.explanation
    assert "Kubernetes" in attached.explanation
    assert "Required Skills Match Rate" in attached.explanation
    assert "Overall Semantic Similarity" in attached.explanation
    assert "Missing Required Skills Count" in attached.explanation
    for raw_var in (
        "must_have_skill_recall",
        "emb_sim_full",
        "missing_must_have_count",
        "tfidf_cosine",
        "emb_sim_experience",
        "education_match",
    ):
        assert raw_var not in attached.explanation


def test_prepare_multisource_normalization_and_dedup():
    from scripts.prepare_multisource_data import (
        deduplicate_and_resolve,
        make_jd_id,
        normalize_label,
        stratified_downsample_external,
    )

    assert normalize_label("No Fit") == ("Not Matched", 0)
    assert normalize_label("Potential Fit") == ("Potential", 1)
    assert normalize_label("Good Fit") == ("Strong Match", 2)
    assert normalize_label(2) == ("Strong Match", 2)
    assert normalize_label(None, raw_score=42.0) == ("Not Matched", 0)
    assert normalize_label(None, raw_score=65.0) == ("Potential", 1)
    assert normalize_label(None, raw_score=85.0) == ("Strong Match", 2)

    jd1 = "Senior Python Backend Engineer with FastAPI and Docker"
    assert len(make_jd_id(jd1)) == 10

    raw_df = pd.DataFrame(
        [
            # Trùng chéo nguồn -> phải giữ lại `netsol` (weight 2.0)
            {
                "cv_id": "net_1",
                "jd_id": make_jd_id(jd1),
                "cv_text": "Python FastAPI Docker developer",
                "jd_text": jd1,
                "label": "Strong Match",
                "label_id": 2,
                "score": 88.0,
                "source": "netsol",
                "sample_weight": 2.0,
            },
            {
                "cv_id": "cna_dup",
                "jd_id": make_jd_id(jd1),
                "cv_text": "  Python   FastAPI Docker   developer ",
                "jd_text": jd1,
                "label": "Potential",
                "label_id": 1,
                "score": 62.5,
                "source": "cnamuangtoun",
                "sample_weight": 1.0,
            },
            # Xung đột nhãn trong cùng 1 nguồn external -> loại bỏ cả 2 dòng xung đột
            {
                "cv_id": "med_conf_a",
                "jd_id": make_jd_id(jd1),
                "cv_text": "Conflicting CV sample",
                "jd_text": jd1,
                "label": "Not Matched",
                "label_id": 0,
                "score": 25.0,
                "source": "med2425",
                "sample_weight": 1.0,
            },
            {
                "cv_id": "med_conf_b",
                "jd_id": make_jd_id(jd1),
                "cv_text": "Conflicting CV sample",
                "jd_text": jd1,
                "label": "Strong Match",
                "label_id": 2,
                "score": 87.5,
                "source": "med2425",
                "sample_weight": 1.0,
            },
            # Cặp external hợp lệ duy nhất -> giữ lại
            {
                "cv_id": "cna_ok",
                "jd_id": make_jd_id(jd1),
                "cv_text": "React TypeScript frontend developer",
                "jd_text": jd1,
                "label": "Not Matched",
                "label_id": 0,
                "score": 25.0,
                "source": "cnamuangtoun",
                "sample_weight": 1.0,
            },
        ]
    )

    deduped, stats = deduplicate_and_resolve(raw_df)
    assert stats["intra_source_conflicts_dropped"] == 2
    assert stats["duplicates_dropped"] == 1
    assert len(deduped) == 2
    assert set(deduped["cv_id"].tolist()) == {"net_1", "cna_ok"}

    sampled = stratified_downsample_external(deduped, max_external_rows=1, seed=42)
    assert len(sampled) == 1


def test_classification_groupkfold_and_3class_shap_predictor(tmp_path):
    from sklearn.linear_model import LogisticRegression

    rows = []
    jds = [
        ("jd_a", "Need Python, FastAPI, PostgreSQL, Docker, 3+ years backend."),
        ("jd_b", "Need React, TypeScript, NextJS, CSS, 2+ years frontend."),
        ("jd_c", "Need PyTorch, Machine Learning, SQL, Docker, 3+ years ML."),
        ("jd_d", "Need Java, Spring Boot, Kubernetes, Microservices, 4+ years."),
    ]
    profiles = [
        ("Good Python FastAPI PostgreSQL Docker backend 5 years", "Strong Match", 2, 86.0, "netsol", 2.0),
        ("Some Python Django SQL backend 2 years", "Potential", 1, 62.0, "netsol", 2.0),
        ("Junior manual tester Excel HTML 0 years", "Not Matched", 0, 22.0, "cnamuangtoun", 1.0),
        ("React TypeScript NextJS frontend engineer 4 years", "Strong Match", 2, 84.0, "netsol", 2.0),
        ("PyTorch SQL Machine Learning Docker 3 years", "Potential", 1, 64.0, "med2425", 1.0),
        ("Accountant payroll SAP tax 5 years", "Not Matched", 0, 18.0, "cnamuangtoun", 1.0),
    ]
    idx = 0
    for jd_id, jd_text in jds:
        for cv_text, label, label_id, score, src, weight in profiles:
            idx += 1
            rows.append(
                {
                    "cv_id": f"cv_cls_{idx}",
                    "jd_id": jd_id,
                    "cv_text": f"{cv_text} profile {idx}",
                    "jd_text": jd_text,
                    "label": label,
                    "label_id": label_id,
                    "score": score,
                    "source": src,
                    "sample_weight": weight,
                }
            )
    train_df = pd.DataFrame(rows)

    bundle_path = tmp_path / "cls_bundle.joblib"
    report_path = tmp_path / "cls_report.md"
    embedder = LightweightHashEmbedder()

    result = train_and_evaluate(
        df=train_df,
        embedder=embedder,
        bundle_path=bundle_path,
        report_path=report_path,
        n_splits=4,
        seed=42,
        mode="classification",
    )

    assert result["task_type"] == "classification"
    assert bundle_path.exists()
    assert report_path.exists()
    assert result["best_model_name"] in {
        "LogisticRegression",
        "RandomForestClassifier",
        "LGBMClassifier",
        "XGBClassifier",
    }

    report_text = report_path.read_text(encoding="utf-8")
    assert "Macro-F1" in report_text
    assert "Netsol Spearman rho" in report_text

    loaded_bundle = joblib.load(bundle_path)
    assert loaded_bundle["task_type"] == "classification"
    assert loaded_bundle["class_names"] == ["Not Matched", "Potential", "Strong Match"]

    matcher = CVJDMatcher(bundle_path=bundle_path, embedder=embedder)
    cv = CVExtracted(
        cv_id="cls_probe",
        skills=[
            SkillItem(name="Python", canonical_name="python", evidence_quote="Python"),
            SkillItem(name="FastAPI", canonical_name="fastapi", evidence_quote="FastAPI"),
            SkillItem(name="Docker", canonical_name="docker", evidence_quote="Docker"),
        ],
        education=[Education(degree=DegreeLevel.BACHELOR, evidence_quote="Bachelor")],
        total_experience_years=4.0,
    )
    jd = JDExtracted(
        jd_id="jd_a",
        role_title="Backend Engineer",
        must_have_skills=["Python", "FastAPI", "Docker"],
        nice_to_have_skills=["PostgreSQL"],
        min_years_exp=3.0,
        required_education=DegreeLevel.BACHELOR,
    )
    cv_txt = "Senior Python FastAPI Docker backend engineer 4 years Bachelor"
    jd_txt = "Backend Engineer Python FastAPI Docker PostgreSQL 3 years Bachelor"

    match_res = matcher.predict_match(cv=cv, jd=jd, cv_text=cv_txt, jd_text=jd_txt)
    assert isinstance(match_res, MatchResult)
    assert 0.0 <= match_res.match_score <= 100.0
    assert match_res.match_label in {"Not Matched", "Potential", "Strong Match"}
    assert len(match_res.top_positive_factors) + len(match_res.top_negative_factors) > 0

    # Also verify LinearExplainer branch on 3-class LogisticRegression Pipeline
    X_bg = np.random.default_rng(7).normal(size=(18, len(FEATURE_NAMES)))
    y_bg = np.array([0, 1, 2] * 6)
    X_bg_df = pd.DataFrame(X_bg, columns=FEATURE_NAMES)
    lr_pipe = Pipeline(
        [("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=500, random_state=7))]
    )
    lr_pipe.fit(X_bg_df, y_bg)
    lr_bundle = dict(loaded_bundle)
    lr_bundle["model"] = lr_pipe
    lr_bundle["model_name"] = "LogisticRegression"
    lr_bundle["background_data"] = X_bg_df
    lr_bundle_path = tmp_path / "lr_cls_bundle.joblib"
    joblib.dump(lr_bundle, lr_bundle_path)

    lr_matcher = CVJDMatcher(bundle_path=lr_bundle_path, embedder=embedder)
    lr_res = lr_matcher.predict_match(cv=cv, jd=jd, cv_text=cv_txt, jd_text=jd_txt)
    assert 0.0 <= lr_res.match_score <= 100.0
    assert lr_res.match_label in {"Not Matched", "Potential", "Strong Match"}
    assert len(lr_res.top_positive_factors) + len(lr_res.top_negative_factors) > 0


def test_hf_api_embedder_mock_2d_pooling_retry_and_lru_cache(monkeypatch):
    from src.features import embedder as emb_mod

    emb_mod._cached_hf_embedding.cache_clear()
    monkeypatch.setenv("EMBEDDER_MODE", "hf_api")
    monkeypatch.setenv("HF_TOKEN", "hf_test_secret_token")

    call_log: list[tuple[str, dict, dict, int]] = []
    token_matrix = np.ones((3, 384), dtype=np.float32) * 2.0
    vec_1d = np.arange(384, dtype=np.float32) + 1.0

    class _FakeResponse:
        def __init__(self, status_code: int, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                import requests

                raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def _fake_post(url, headers=None, json=None, timeout=None):
        call_log.append((url, headers or {}, json or {}, timeout))
        # Lần gọi 1 & 2 cho văn bản đầu giả lập HTTP 503 để kiểm tra retry 2 lần
        if len(call_log) <= 2:
            return _FakeResponse(503, {"error": "Model loading"})
        # Lần gọi 3 trả về ma trận token embeddings 2D (3 x 384)
        if json.get("inputs") == "Python FastAPI engineer":
            return _FakeResponse(200, token_matrix.tolist())
        # Văn bản thứ 2 trả về vector 1D (384,)
        return _FakeResponse(200, vec_1d.tolist())

    monkeypatch.setattr(emb_mod.requests, "post", _fake_post)
    monkeypatch.setattr(emb_mod.time, "sleep", lambda _s: None)

    embedder = emb_mod.build_embedder()
    assert isinstance(embedder, emb_mod.HFInferenceEmbedder)

    # Encode lần 1: văn bản 1 gặp hai lần 503 rồi thành công (3 calls), văn bản 2 (1 call)
    out1 = embedder.encode(["Python FastAPI engineer", "Docker Kubernetes engineer"])
    assert out1.shape == (2, 384)
    assert out1.dtype == np.float32
    assert len(call_log) == 4
    assert "router.huggingface.co/hf-inference/models/" in call_log[0][0]
    assert call_log[0][0].endswith("/pipeline/feature-extraction")
    assert call_log[0][1]["Authorization"] == "Bearer hf_test_secret_token"
    assert call_log[0][3] == 30
    np.testing.assert_allclose(np.linalg.norm(out1[0]), 1.0, atol=1e-5)

    # Encode lại đúng văn bản đã cache -> không gọi HTTP thêm, phải lấy từ lru_cache
    out2 = embedder.encode(["Python FastAPI engineer"])
    assert out2.shape == (1, 384)
    assert out2.dtype == np.float32
    assert len(call_log) == 4
    np.testing.assert_allclose(out2[0], out1[0], atol=1e-6)
    cache_info = emb_mod._cached_hf_embedding.cache_info()
    assert cache_info.maxsize == 512
    assert cache_info.hits >= 1


def test_gemini_api_embedder_mock_and_lru_cache(monkeypatch):
    from types import SimpleNamespace
    from google import genai
    from src.features import embedder as emb_mod

    emb_mod._cached_gemini_embedding.cache_clear()
    monkeypatch.setenv("EMBEDDER_MODE", "gemini_api")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    calls: list[dict] = []

    class _FakeModels:
        def embed_content(self, model: str, contents: str, config=None):
            calls.append({"model": model, "contents": contents, "config": config})
            vals = (np.arange(384, dtype=np.float32) + len(calls)).tolist()
            return SimpleNamespace(embeddings=[SimpleNamespace(values=vals)])

    class _FakeClient:
        def __init__(self, api_key: str):
            assert api_key == "test-gemini-key"
            self.models = _FakeModels()

    monkeypatch.setattr(genai, "Client", _FakeClient)

    # Even when SentenceTransformer bundle name is passed, GeminiEmbedder resolves gemini-embedding-001
    embedder = emb_mod.build_embedder(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    assert isinstance(embedder, emb_mod.GeminiEmbedder)
    assert embedder.model_name == "gemini-embedding-001"

    out1 = embedder.encode(["Senior Python Developer", "Backend PostgreSQL Engineer"])
    assert out1.shape == (2, 384)
    assert out1.dtype == np.float32
    assert len(calls) == 2
    assert calls[0]["model"] == "gemini-embedding-001"
    assert calls[0]["config"].output_dimensionality == 384
    np.testing.assert_allclose(np.linalg.norm(out1[0]), 1.0, atol=1e-5)

    # Second encode with already-cached string hits lru_cache(maxsize=512) -> no extra API call
    out2 = embedder.encode(["Senior Python Developer"])
    assert out2.shape == (1, 384)
    assert out2.dtype == np.float32
    assert len(calls) == 2
    np.testing.assert_allclose(out2[0], out1[0], atol=1e-6)
    cache_info = emb_mod._cached_gemini_embedding.cache_info()
    assert cache_info.maxsize == 512
    assert cache_info.hits >= 1

    # Blank text returns zero vector without calling API
    out_blank = embedder.encode(["   "])
    assert out_blank.shape == (1, 384)
    assert float(np.sum(np.abs(out_blank[0]))) == 0.0
    assert len(calls) == 2


def test_jd_heuristics_experience_range_and_multiline_preferred_skills():

    # 1. Experience ranges ("2–5 years of experience", "3 to 6 yrs", "1.5-3 năm") must take min bound
    jd_range = extract_jd_heuristics(
        "Backend Engineer\n2–5 years of experience in Python and FastAPI.",
        jd_id="jd_range_1",
    )
    assert jd_range.min_years_exp == 2.0

    jd_to = extract_jd_heuristics(
        "Senior Engineer\nRequirements: 3 to 6 yrs backend development, 1.5-3 năm Python.",
        jd_id="jd_range_2",
    )
    assert jd_to.min_years_exp == 3.0

    # 2. Inline vs multiline Preferred skills must both classify into nice_to_have_skills
    jd_inline = extract_jd_heuristics(
        "Backend Engineer\nRequired: Python\nPreferred: Docker",
        jd_id="jd_pref_inline",
    )
    assert "Python" in jd_inline.must_have_skills
    assert "Docker" in jd_inline.nice_to_have_skills
    assert "Docker" not in jd_inline.must_have_skills

    jd_multiline = extract_jd_heuristics(
        "Backend Engineer\n"
        "Requirements:\n"
        "- Python\n"
        "- FastAPI\n"
        "Preferred skills:\n"
        "- Docker\n"
        "- Kubernetes\n"
        "Responsibilities:\n"
        "- Maintain services with Git",
        jd_id="jd_pref_multi",
    )
    assert "Python" in jd_multiline.must_have_skills
    assert "FastAPI" in jd_multiline.must_have_skills
    assert "Git" in jd_multiline.must_have_skills
    assert "Docker" in jd_multiline.nice_to_have_skills
    assert "Kubernetes" in jd_multiline.nice_to_have_skills
    assert "Docker" not in jd_multiline.must_have_skills
    assert "Kubernetes" not in jd_multiline.must_have_skills

    jd_pref_qual = extract_jd_heuristics(
        "Backend Engineer\nPreferred Qualifications:\n- Docker",
        jd_id="jd_pref_qual",
    )
    assert "Docker" in jd_pref_qual.nice_to_have_skills
    assert "Docker" not in jd_pref_qual.must_have_skills


@pytest.mark.parametrize(
    ("text", "years"),
    [
        ("Minimum 2 years required; 5 years preferred.", 2),
        ("5 years required; 2 years preferred.", 5),
        ("2 years of experience, 5 years preferred.", 2),
        ("Preferred qualifications:\n- 5 years in Python", 0),
        ("Preferred: 5 years. Required: 2 years.", 2),
        ("Required: 1.5–3 years; preferred: 5 years.", 1.5),
    ],
)
def test_jd_only_counts_required_experience(text, years):
    assert extract_jd_heuristics(text, "experience").min_years_exp == years


@pytest.mark.parametrize(
    "text",
    [
        "Required: Python, Docker preferred.",
        "Preferred: Docker; Required: Python.",
        "Required: Python and Docker preferred.",
        "Bắt buộc: Python, Docker là lợi thế.",
        "Preferred skills:\n- Python\n- Docker\nRequired skills:\n- Python",
    ],
)
def test_jd_separates_required_and_preferred_skills(text):
    jd = extract_jd_heuristics(text, "mixed")
    assert jd.must_have_skills == ["Python"]
    assert jd.nice_to_have_skills == ["Docker"]
