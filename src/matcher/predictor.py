"""Inference predictor with SHAP feature attribution for CV-JD matching."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.config import settings
from src.features.embedder import TextEmbedder, build_embedder
from src.features.feature_builder import (
    FEATURE_NAMES,
    build_pair_features,
    get_missing_must_have_skills,
)
from src.matcher.train import score_to_label
from src.schemas import CVExtracted, JDExtracted, MatchResult, ShapFactor


class CVJDMatcher:
    """Loads a trained matcher bundle to score CV-JD pairs and compute SHAP explanations."""

    def __init__(
        self,
        bundle_path: Optional[Path] = None,
        embedder: Optional[TextEmbedder] = None,
    ) -> None:
        resolved_path = bundle_path or settings.matcher_bundle_path
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy model bundle tại: {resolved_path}. "
                "Hãy chạy `python -m src.matcher.train` trước."
            )

        self.bundle: dict[str, Any] = joblib.load(resolved_path)
        self.task_type: str = str(self.bundle.get("task_type", "regression"))
        self.model = self.bundle["model"]
        self.model_name: str = str(self.bundle.get("model_name", type(self.model).__name__))
        self.feature_names: list[str] = list(self.bundle.get("feature_names", FEATURE_NAMES))
        self.tfidf_vectorizer = self.bundle.get("tfidf_vectorizer")
        self.background_data: Optional[pd.DataFrame] = self.bundle.get("background_data")

        if embedder is not None:
            self.embedder = embedder
        else:
            emb_name = self.bundle.get("embedding_model_name") or settings.embedding_model
            self.embedder = build_embedder(model_name=emb_name, use_lightweight=False)

        self._explainer = self._build_shap_explainer()

    def _get_inner_estimator(self) -> Any:
        if isinstance(self.model, Pipeline):
            return (
                self.model.named_steps.get("regressor")
                or self.model.named_steps.get("classifier")
                or self.model.steps[-1][1]
            )
        return self.model

    def _get_class_index_map(self) -> dict[int, int]:
        estimator = self._get_inner_estimator()
        classes = getattr(estimator, "classes_", None)
        if classes is None:
            return {0: 0, 1: 1, 2: 2}
        return {int(cls_val): idx for idx, cls_val in enumerate(classes)}

    def _build_shap_explainer(self):
        if isinstance(self.model, Pipeline):
            scaler = self.model.named_steps["scaler"]
            estimator = self._get_inner_estimator()
            bg = (
                self.background_data[self.feature_names]
                if self.background_data is not None
                else pd.DataFrame([np.zeros(len(self.feature_names))], columns=self.feature_names)
            )
            bg_scaled = scaler.transform(bg)
            return shap.LinearExplainer(estimator, bg_scaled)
        return shap.TreeExplainer(self.model)

    def _compute_shap_vector(self, features_df: pd.DataFrame) -> np.ndarray:
        if isinstance(self.model, Pipeline):
            scaler = self.model.named_steps["scaler"]
            transformed = scaler.transform(features_df[self.feature_names])
            vals = self._explainer.shap_values(transformed)
        else:
            vals = self._explainer.shap_values(features_df[self.feature_names])

        if self.task_type == "classification":
            n_feat = len(self.feature_names)
            class_map = self._get_class_index_map()

            if isinstance(vals, (list, tuple)):
                shap_c1 = (
                    np.asarray(vals[class_map[1]], dtype=float).ravel()
                    if 1 in class_map and class_map[1] < len(vals)
                    else np.zeros(n_feat, dtype=float)
                )
                shap_c2 = (
                    np.asarray(vals[class_map[2]], dtype=float).ravel()
                    if 2 in class_map and class_map[2] < len(vals)
                    else np.zeros(n_feat, dtype=float)
                )
                return 100.0 * (0.5 * shap_c1 + 1.0 * shap_c2)

            arr = np.asarray(vals, dtype=float)
            if arr.ndim == 3:
                # Shape: (n_samples, n_features, n_classes) or (n_classes, n_samples, n_features)
                if arr.shape[1] == n_feat:
                    shap_c1 = arr[0, :, class_map[1]] if 1 in class_map and class_map[1] < arr.shape[2] else np.zeros(n_feat)
                    shap_c2 = arr[0, :, class_map[2]] if 2 in class_map and class_map[2] < arr.shape[2] else np.zeros(n_feat)
                else:
                    shap_c1 = arr[class_map[1], 0, :] if 1 in class_map and class_map[1] < arr.shape[0] else np.zeros(n_feat)
                    shap_c2 = arr[class_map[2], 0, :] if 2 in class_map and class_map[2] < arr.shape[0] else np.zeros(n_feat)
                return 100.0 * (0.5 * shap_c1 + 1.0 * shap_c2)

            if arr.ndim == 2 and arr.shape[0] == n_feat and arr.shape[1] >= 2:
                shap_c1 = arr[:, class_map[1]] if 1 in class_map and class_map[1] < arr.shape[1] else np.zeros(n_feat)
                shap_c2 = arr[:, class_map[2]] if 2 in class_map and class_map[2] < arr.shape[1] else np.zeros(n_feat)
                return 100.0 * (0.5 * shap_c1 + 1.0 * shap_c2)

            return arr.ravel()[:n_feat]

        arr = np.asarray(vals, dtype=float)
        if arr.ndim == 2:
            return arr[0]
        return arr.ravel()

    def predict_match(
        self,
        cv: CVExtracted,
        jd: JDExtracted,
        cv_text: str,
        jd_text: str,
        explanation: str = "",
    ) -> MatchResult:
        """Score a CV-JD pair, compute top SHAP factors, and return a MatchResult."""
        feat_dict = build_pair_features(
            cv=cv,
            jd=jd,
            cv_text=cv_text,
            jd_text=jd_text,
            embedder=self.embedder,
            tfidf_vectorizer=self.tfidf_vectorizer,
        )
        feat_df = pd.DataFrame([feat_dict], columns=self.feature_names).astype(float)

        if self.task_type == "classification":
            probs = np.asarray(self.model.predict_proba(feat_df)[0], dtype=float)
            class_map = self._get_class_index_map()
            p1 = float(probs[class_map[1]]) if 1 in class_map and class_map[1] < len(probs) else 0.0
            p2 = float(probs[class_map[2]]) if 2 in class_map and class_map[2] < len(probs) else 0.0
            raw_score = 100.0 * (0.5 * p1 + 1.0 * p2)
            clamped_score = round(max(0.0, min(100.0, raw_score)), 2)
        else:
            raw_score = float(self.model.predict(feat_df)[0])
            clamped_score = round(max(0.0, min(100.0, raw_score)), 2)
        label = score_to_label(clamped_score)

        missing_must_have = get_missing_must_have_skills(cv, jd)

        shap_vec = self._compute_shap_vector(feat_df)
        factors = [
            ShapFactor(feature_name=name, impact_score=round(float(val), 4))
            for name, val in zip(self.feature_names, shap_vec)
            if np.isfinite(val)
        ]

        top_positive = sorted(
            [f for f in factors if f.impact_score > 0.0],
            key=lambda f: f.impact_score,
            reverse=True,
        )[:3]
        top_negative = sorted(
            [f for f in factors if f.impact_score < 0.0],
            key=lambda f: f.impact_score,
        )[:3]

        return MatchResult(
            cv_id=cv.cv_id,
            jd_id=jd.jd_id,
            match_score=clamped_score,
            match_label=label,  # type: ignore[arg-type]
            missing_must_have_skills=missing_must_have,
            top_positive_factors=top_positive,
            top_negative_factors=top_negative,
            explanation=explanation,
        )
