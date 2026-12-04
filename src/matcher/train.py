"""Train and benchmark 4 ML matching models using leak-free GroupKFold by jd_id."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    ndcg_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings  # noqa: E402
from src.features.embedder import TextEmbedder, build_embedder  # noqa: E402
from src.features.feature_builder import (  # noqa: E402
    FEATURE_NAMES,
    build_feature_matrix_from_dataframe,
)


def score_to_label(score: float) -> str:
    """Map continuous match score [0, 100] to 3-class decision label."""
    if score < 50.0:
        return "Not Matched"
    if score < 75.0:
        return "Potential"
    return "Strong Match"


def _fit_tfidf_vectorizer(texts: list[str]) -> TfidfVectorizer:
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")
        vec.fit(texts)
        return vec
    except ValueError:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
        vec.fit(texts)
        return vec


def _compute_tfidf_cosine_column(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
) -> np.ndarray:
    if df.empty:
        return np.zeros(0, dtype=float)
    cv_mat = vectorizer.transform(df["cv_text"].fillna("").astype(str).tolist())
    jd_mat = vectorizer.transform(df["jd_text"].fillna("").astype(str).tolist())
    # Row-wise dot product because TfidfVectorizer outputs L2-normalized rows by default
    sims = np.asarray(cv_mat.multiply(jd_mat).sum(axis=1)).ravel()
    return np.nan_to_num(sims, nan=0.0, posinf=0.0, neginf=0.0).astype(float)


def _compute_mean_ndcg_at_5(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    jd_ids: pd.Series,
) -> float:
    scores: list[float] = []
    temp = pd.DataFrame({"jd_id": jd_ids.values, "y_true": y_true, "y_pred": y_pred})
    for _, group in temp.groupby("jd_id"):
        if len(group) < 2:
            continue
        yt = np.clip(group["y_true"].to_numpy(dtype=float), 0.0, None)
        if np.all(yt == 0.0):
            continue
        yp = group["y_pred"].to_numpy(dtype=float)
        scores.append(float(ndcg_score([yt], [yp], k=5)))
    return float(np.mean(scores)) if scores else 0.0


def _build_candidate_models(seed: int) -> dict[str, Any]:
    return {
        "Ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=1.0, random_state=seed)),
            ]
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
        ),
        "LGBMRegressor": LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbosity=-1,
            n_jobs=-1,
        ),
        "XGBRegressor": XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
        ),
    }


CLASS_NAMES: list[str] = ["Not Matched", "Potential", "Strong Match"]


def _build_candidate_classifiers(seed: int) -> dict[str, Any]:
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "LGBMClassifier": LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        ),
        "XGBClassifier": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_lambda=1.5,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        ),
    }


def _fit_with_sample_weight(
    model: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Any:
    if sample_weight is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        last_step_name = model.steps[-1][0]
        return model.fit(X, y, **{f"{last_step_name}__sample_weight": sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)


def _fit_classifier_for_name(
    name: str,
    model: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Any:
    """Fit classifier with source sample_weight and balanced class weights for XGBClassifier."""
    effective_weight = sample_weight
    if name == "XGBClassifier":
        balanced_w = compute_sample_weight(class_weight="balanced", y=y)
        effective_weight = (sample_weight * balanced_w) if sample_weight is not None else balanced_w
    return _fit_with_sample_weight(model, X, y, effective_weight)


def _predict_proba_aligned(model: Any, X: pd.DataFrame, n_classes: int = 3) -> np.ndarray:
    probs = np.asarray(model.predict_proba(X), dtype=float)
    classes = getattr(model, "classes_", None)
    if classes is None and isinstance(model, Pipeline):
        classes = getattr(model.steps[-1][1], "classes_", None)
    if classes is not None and len(classes) != n_classes:
        aligned = np.zeros((len(X), n_classes), dtype=float)
        for col_idx, cls_val in enumerate(classes):
            cls_int = int(cls_val)
            if 0 <= cls_int < n_classes:
                aligned[:, cls_int] = probs[:, col_idx]
        return aligned
    return probs


def _extract_label_ids(df: pd.DataFrame) -> np.ndarray:
    if "label_id" in df.columns and not df["label_id"].isna().any():
        return df["label_id"].astype(int).to_numpy()
    if "label" in df.columns and not df["label"].isna().any():
        label_map = {"Not Matched": 0, "Potential": 1, "Strong Match": 2}
        mapped = df["label"].astype(str).map(label_map)
        if not mapped.isna().any():
            return mapped.astype(int).to_numpy()
    if "score" in df.columns:
        scores = df["score"].astype(float).to_numpy()
        return np.where(scores < 50.0, 0, np.where(scores < 75.0, 1, 2)).astype(int)
    raise ValueError("DataFrame phải có ít nhất một cột label_id, label hoặc score để phân loại.")


def _extract_sample_weights(df: pd.DataFrame) -> np.ndarray:
    if "sample_weight" in df.columns:
        return df["sample_weight"].fillna(1.0).astype(float).to_numpy()
    return np.ones(len(df), dtype=float)


def _evaluate_classification_oof(
    model_name: str,
    y_true_cls: np.ndarray,
    oof_probs: np.ndarray,
    work_df: pd.DataFrame,
    groups: pd.Series,
) -> dict[str, Any]:
    pred_cls = np.argmax(oof_probs, axis=1)
    pred_score = np.clip(100.0 * (0.5 * oof_probs[:, 1] + 1.0 * oof_probs[:, 2]), 0.0, 100.0)

    macro_f1 = float(f1_score(y_true_cls, pred_cls, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true_cls, pred_cls))
    try:
        roc_auc_ovr = float(
            roc_auc_score(y_true_cls, oof_probs, multi_class="ovr", average="macro")
        )
    except ValueError:
        roc_auc_ovr = 0.0

    # Đánh giá trên tập con nguồn chính `netsol` (hoặc toàn bộ nếu không có cột source)
    if "source" in work_df.columns and (work_df["source"] == "netsol").any():
        netsol_mask = (work_df["source"] == "netsol").to_numpy()
    else:
        netsol_mask = np.ones(len(work_df), dtype=bool)

    y_netsol_cls = y_true_cls[netsol_mask]
    pred_netsol_cls = pred_cls[netsol_mask]
    pred_netsol_score = pred_score[netsol_mask]
    netsol_groups = groups.iloc[netsol_mask]

    netsol_macro_f1 = float(
        f1_score(y_netsol_cls, pred_netsol_cls, average="macro", zero_division=0)
    )

    if "score" in work_df.columns:
        y_netsol_score = work_df.loc[netsol_mask, "score"].astype(float).to_numpy()
    else:
        y_netsol_score = y_netsol_cls.astype(float) * 40.0

    if np.std(y_netsol_score) < 1e-12 or np.std(pred_netsol_score) < 1e-12:
        netsol_spearman = 0.0
    else:
        rho_val = spearmanr(y_netsol_score, pred_netsol_score).statistic
        netsol_spearman = float(rho_val) if np.isfinite(rho_val) else 0.0

    netsol_ndcg5 = _compute_mean_ndcg_at_5(y_netsol_score, pred_netsol_score, netsol_groups)

    return {
        "model_name": model_name,
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "roc_auc_ovr": round(roc_auc_ovr, 4),
        "netsol_macro_f1": round(netsol_macro_f1, 4),
        "netsol_spearman_rho": round(netsol_spearman, 4),
        "netsol_ndcg_at_5": round(netsol_ndcg5, 4),
    }


def format_classification_benchmark_markdown(
    records: list[dict[str, Any]],
    best_model_name: str,
    n_samples: int,
    n_unique_jds: int,
    n_splits: int,
    embedding_model_name: str,
    source_counts: Optional[dict[str, int]] = None,
) -> str:
    """Format 3-class multi-source classification benchmark metrics into Markdown."""
    lines = [
        "# Phase 4 Multi-Source Classification Benchmark Report (GroupKFold by `jd_id`)",
        "",
        "- **Task Type:** `classification` (3-class: Not Matched / Potential / Strong Match with `sample_weight`)",
        f"- **Samples:** {n_samples}",
        f"- **Unique JDs (Groups):** {n_unique_jds}",
        f"- **Cross-Validation:** {n_splits}-fold `GroupKFold` (0% JD leakage)",
        f"- **Embedding Model:** `{embedding_model_name}`",
    ]
    if source_counts:
        src_summary = ", ".join(f"`{k}`: {v}" for k, v in source_counts.items())
        lines.append(f"- **Sources:** {src_summary}")
    lines.extend(
        [
            f"- **Selected Best Model:** **{best_model_name}**",
            "",
            "| Model | Macro-F1 | Accuracy | ROC-AUC (OvR) | Netsol Macro-F1 | Netsol Spearman rho | Netsol NDCG@5 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rec in records:
        mark = " (Best)" if rec["model_name"] == best_model_name else ""
        lines.append(
            f"| {rec['model_name']}{mark} | "
            f"{rec['macro_f1']:.4f} | {rec['accuracy']:.4f} | "
            f"{rec['roc_auc_ovr']:.4f} | {rec['netsol_macro_f1']:.4f} | "
            f"{rec['netsol_spearman_rho']:.4f} | {rec['netsol_ndcg_at_5']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def _evaluate_oof_predictions(
    model_name: str,
    y_true: np.ndarray,
    oof_pred: np.ndarray,
    jd_ids: pd.Series,
) -> dict[str, Any]:
    clipped_pred = np.clip(oof_pred, 0.0, 100.0)
    mae = float(mean_absolute_error(y_true, clipped_pred))
    rmse = float(root_mean_squared_error(y_true, clipped_pred))

    if np.std(y_true) < 1e-12 or np.std(clipped_pred) < 1e-12:
        spearman_rho = 0.0
    else:
        rho_val = spearmanr(y_true, clipped_pred).statistic
        spearman_rho = float(rho_val) if np.isfinite(rho_val) else 0.0
    ndcg5 = _compute_mean_ndcg_at_5(y_true, clipped_pred, jd_ids)

    y_true_cls = [score_to_label(float(v)) for v in y_true]
    y_pred_cls = [score_to_label(float(v)) for v in clipped_pred]
    macro_f1 = float(f1_score(y_true_cls, y_pred_cls, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true_cls, y_pred_cls))

    return {
        "model_name": model_name,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "spearman_rho": round(spearman_rho, 4),
        "ndcg_at_5": round(ndcg5, 4),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
    }


def format_benchmark_markdown(
    records: list[dict[str, Any]],
    best_model_name: str,
    n_samples: int,
    n_unique_jds: int,
    n_splits: int,
    embedding_model_name: str,
) -> str:
    """Format model benchmark metrics into a Markdown report."""
    lines = [
        "# Phase 4 ML Benchmark Report (GroupKFold by `jd_id`)",
        "",
        f"- **Samples:** {n_samples}",
        f"- **Unique JDs (Groups):** {n_unique_jds}",
        f"- **Cross-Validation:** {n_splits}-fold `GroupKFold` (0% JD leakage)",
        f"- **Embedding Model:** `{embedding_model_name}`",
        f"- **Selected Best Model:** **{best_model_name}**",
        "",
        "| Model | MAE | RMSE | Spearman rho | NDCG@5 | Macro-F1 | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rec in records:
        mark = " (Best)" if rec["model_name"] == best_model_name else ""
        lines.append(
            f"| {rec['model_name']}{mark} | "
            f"{rec['mae']:.4f} | {rec['rmse']:.4f} | "
            f"{rec['spearman_rho']:.4f} | {rec['ndcg_at_5']:.4f} | "
            f"{rec['macro_f1']:.4f} | {rec['accuracy']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def train_and_evaluate(
    df: Optional[pd.DataFrame] = None,
    data_path: Optional[Path] = None,
    embedder: Optional[TextEmbedder] = None,
    bundle_path: Optional[Path] = None,
    report_path: Optional[Path] = None,
    n_splits: int = 5,
    seed: int = settings.random_seed,
    mode: str = "regression",
) -> dict[str, Any]:
    """Run GroupKFold benchmark across 4 models, retrain best model, and save bundle."""
    if mode not in {"regression", "classification"}:
        raise ValueError(f"Unsupported mode: {mode!r}. Expected 'regression' or 'classification'.")

    if df is None:
        source_path = data_path or settings.train_pairs_path
        if not source_path.exists():
            raise FileNotFoundError(f"Không tìm thấy dữ liệu huấn luyện: {source_path}")
        df = pd.read_csv(source_path)

    if df.empty:
        raise ValueError("Tập dữ liệu huấn luyện rỗng.")

    work_df = df.reset_index(drop=True).copy()
    n_unique_jds = int(work_df["jd_id"].nunique())
    if n_unique_jds < 2:
        raise ValueError("Cần ít nhất 2 jd_id duy nhất để chạy GroupKFold.")

    active_splits = min(n_splits, n_unique_jds)
    active_embedder = embedder or build_embedder()

    # Build base 13-feature DataFrame (tfidf_cosine will be overwritten per fold to avoid leakage)
    base_X = build_feature_matrix_from_dataframe(work_df, embedder=active_embedder, tfidf_vectorizer=None)
    groups = work_df["jd_id"].astype(str)

    if mode == "classification":
        y_target = _extract_label_ids(work_df)
        weights = _extract_sample_weights(work_df)
    else:
        y_target = work_df["score"].astype(float).to_numpy()
        weights = None

    gkf = GroupKFold(n_splits=active_splits)
    folds = list(gkf.split(base_X, y_target, groups=groups))

    # Strict zero-leakage verification across all folds
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        train_jds = set(groups.iloc[train_idx])
        val_jds = set(groups.iloc[val_idx])
        if not train_jds.isdisjoint(val_jds):
            raise AssertionError(f"Data leakage detected in fold {fold_idx}: overlapping jd_ids")

    if mode == "classification":
        model_names = list(_build_candidate_classifiers(seed).keys())
        oof_probs: dict[str, np.ndarray] = {
            name: np.zeros((len(work_df), 3), dtype=float) for name in model_names
        }
    else:
        model_names = list(_build_candidate_models(seed).keys())
        oof_preds: dict[str, np.ndarray] = {
            name: np.zeros(len(work_df), dtype=float) for name in model_names
        }

    for train_idx, val_idx in folds:
        train_df_fold = work_df.iloc[train_idx]
        val_df_fold = work_df.iloc[val_idx]

        fold_corpus = list(
            dict.fromkeys(
                train_df_fold["cv_text"].fillna("").astype(str).tolist()
                + train_df_fold["jd_text"].fillna("").astype(str).tolist()
            )
        )
        fold_tfidf = _fit_tfidf_vectorizer(fold_corpus)

        X_train = base_X.iloc[train_idx].copy()
        X_val = base_X.iloc[val_idx].copy()
        X_train["tfidf_cosine"] = _compute_tfidf_cosine_column(train_df_fold, fold_tfidf)
        X_val["tfidf_cosine"] = _compute_tfidf_cosine_column(val_df_fold, fold_tfidf)

        y_train = y_target[train_idx]
        if mode == "classification":
            w_train = weights[train_idx] if weights is not None else None
            fold_models = _build_candidate_classifiers(seed)
            for name, model in fold_models.items():
                _fit_classifier_for_name(name, model, X_train, y_train, w_train)
                oof_probs[name][val_idx] = _predict_proba_aligned(model, X_val, n_classes=3)
        else:
            fold_models = _build_candidate_models(seed)
            for name, model in fold_models.items():
                model.fit(X_train, y_train)
                oof_preds[name][val_idx] = model.predict(X_val)

    if mode == "classification":
        benchmark_records = [
            _evaluate_classification_oof(name, y_target, oof_probs[name], work_df, groups)
            for name in model_names
        ]
        benchmark_records.sort(key=lambda r: (-r["macro_f1"], -r["roc_auc_ovr"]))
        best_model_name = benchmark_records[0]["model_name"]
    else:
        benchmark_records = [
            _evaluate_oof_predictions(name, y_target, oof_preds[name], groups)
            for name in model_names
        ]
        benchmark_records.sort(key=lambda r: (r["rmse"], -r["spearman_rho"]))
        best_model_name = benchmark_records[0]["model_name"]

    # Refit final TF-IDF and best model on full dataset
    full_corpus = list(
        dict.fromkeys(
            work_df["cv_text"].fillna("").astype(str).tolist()
            + work_df["jd_text"].fillna("").astype(str).tolist()
        )
    )
    final_tfidf = _fit_tfidf_vectorizer(full_corpus)
    X_full = base_X.copy()
    X_full["tfidf_cosine"] = _compute_tfidf_cosine_column(work_df, final_tfidf)

    if mode == "classification":
        best_model = _build_candidate_classifiers(seed)[best_model_name]
        _fit_classifier_for_name(best_model_name, best_model, X_full, y_target, weights)
    else:
        best_model = _build_candidate_models(seed)[best_model_name]
        best_model.fit(X_full, y_target)

    out_bundle_path = bundle_path or settings.matcher_bundle_path
    out_bundle_path.parent.mkdir(parents=True, exist_ok=True)
    background_df = X_full.iloc[: min(100, len(X_full))].copy()

    bundle = {
        "task_type": mode,
        "class_names": CLASS_NAMES if mode == "classification" else None,
        "model": best_model,
        "model_name": best_model_name,
        "feature_names": FEATURE_NAMES,
        "tfidf_vectorizer": final_tfidf,
        "embedding_model_name": active_embedder.model_name,
        "background_data": background_df,
        "cv_metrics": benchmark_records,
        "n_samples": len(work_df),
        "n_unique_jds": n_unique_jds,
    }
    joblib.dump(bundle, out_bundle_path)

    default_report_name = (
        "phase4_multisource_benchmark.md"
        if mode == "classification"
        else "phase4_ml_benchmark.md"
    )
    out_report_path = report_path or (settings.reports_dir / default_report_name)
    out_report_path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "classification":
        source_counts = (
            work_df["source"].value_counts().to_dict()
            if "source" in work_df.columns
            else None
        )
        md_report = format_classification_benchmark_markdown(
            records=benchmark_records,
            best_model_name=best_model_name,
            n_samples=len(work_df),
            n_unique_jds=n_unique_jds,
            n_splits=active_splits,
            embedding_model_name=active_embedder.model_name,
            source_counts=source_counts,
        )
    else:
        md_report = format_benchmark_markdown(
            records=benchmark_records,
            best_model_name=best_model_name,
            n_samples=len(work_df),
            n_unique_jds=n_unique_jds,
            n_splits=active_splits,
            embedding_model_name=active_embedder.model_name,
        )
    out_report_path.write_text(md_report, encoding="utf-8")

    return {
        "task_type": mode,
        "bundle_path": out_bundle_path,
        "report_path": out_report_path,
        "best_model_name": best_model_name,
        "cv_metrics": benchmark_records,
        "markdown": md_report,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện và benchmark 4 mô hình ML CV-JD Matching với GroupKFold."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=settings.train_pairs_path,
        help="Đường dẫn tới train_pairs.csv.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Số fold GroupKFold (mặc định: 5).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["regression", "classification"],
        default="regression",
        help="Chế độ huấn luyện: 'regression' (mặc định) hoặc 'classification' (3 lớp đa nguồn).",
    )
    parser.add_argument(
        "--lightweight-embedder",
        action="store_true",
        help="Dùng LightweightHashEmbedder thay cho SentenceTransformer (test nhanh).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    embedder = build_embedder(
        use_lightweight=args.lightweight_embedder,
        allow_fallback=False,
    )
    result = train_and_evaluate(
        data_path=args.data,
        embedder=embedder,
        n_splits=args.folds,
        seed=settings.random_seed,
        mode=args.mode,
    )

    print(f"\n=== KẾT QUẢ BENCHMARK PHASE 4 ({args.mode.upper()}, 5-FOLD GROUPKFOLD BY jd_id) ===")
    print(result["markdown"])
    print(f"[OK] Đã lưu model bundle tại : {result['bundle_path']}")
    print(f"[OK] Đã lưu báo cáo tại      : {result['report_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
