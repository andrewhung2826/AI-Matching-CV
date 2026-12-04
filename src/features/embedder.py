"""Text embedding interfaces with caching and a lightweight hash embedder for fast testing."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

from src.config import settings

logger = logging.getLogger(__name__)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows safely so zero vectors remain zero."""
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (matrix / safe_norms).astype(np.float32)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TextEmbedder(Protocol):
    """Protocol for L2-normalized semantic text embedders."""

    model_name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of strings into L2-normalized float32 vectors."""
        ...


class LightweightHashEmbedder:
    """Deterministic, zero-dependency word/char-ngram hash embedder for fast unit tests."""

    def __init__(self, dim: int = 256, model_name: str = "lightweight-hash-256") -> None:
        self.dim = dim
        self.model_name = model_name

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, raw in enumerate(texts):
            tokens = re.findall(r"[A-Za-z0-9_+#.]+", raw.lower())
            if not tokens:
                continue
            for tok in tokens:
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                mat[row_idx, h % self.dim] += 1.0
                # Character 3-grams give fuzzy subword similarity for tests
                if len(tok) >= 3:
                    for i in range(len(tok) - 2):
                        tri = tok[i : i + 3]
                        th = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16)
                        mat[row_idx, th % self.dim] += 0.35
        return _l2_normalize(mat)


class SentenceTransformerEmbedder:
    """Lazy-loaded SentenceTransformer embedder with RAM + optional disk cache."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        batch_size: int = 32,
        allow_fallback: bool = True,
    ) -> None:
        self.model_name = model_name or settings.embedding_model
        self.batch_size = batch_size
        self.allow_fallback = allow_fallback
        self._model = None
        self._fallback_embedder: Optional[LightweightHashEmbedder] = None
        self._ram_cache: dict[str, np.ndarray] = {}
        self._cache_path: Optional[Path] = None

        resolved_cache_dir = cache_dir if cache_dir is not None else (settings.processed_data_dir / "emb_cache")
        if resolved_cache_dir is not None:
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.model_name)
            self._cache_path = resolved_cache_dir / f"{slug}.npz"
            self._load_disk_cache()

    def _load_disk_cache(self) -> None:
        if self._cache_path and self._cache_path.exists():
            try:
                with np.load(self._cache_path, allow_pickle=False) as data:
                    keys = data["keys"]
                    vectors = data["vectors"]
                    for k, vec in zip(keys.tolist(), vectors):
                        self._ram_cache[str(k)] = vec.astype(np.float32)
            except Exception as exc:
                logger.warning("Could not load embedding cache (%s); starting fresh.", exc)

    def _save_disk_cache(self) -> None:
        if not self._cache_path or not self._ram_cache:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            keys = np.array(list(self._ram_cache.keys()))
            vectors = np.stack(list(self._ram_cache.values()), axis=0).astype(np.float32)
            np.savez_compressed(self._cache_path, keys=keys, vectors=vectors)
        except Exception as exc:
            logger.warning("Failed to persist embedding cache: %s", exc)

    def _ensure_model(self) -> None:
        if self._model is not None or self._fallback_embedder is not None:
            return
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info("Loading SentenceTransformer model=%s on device=%s", self.model_name, device)
            self._model = SentenceTransformer(self.model_name, device=device)
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(f"Không thể tải model embedding '{self.model_name}': {exc}") from exc
            logger.warning(
                "SentenceTransformer unavailable (%s); falling back to LightweightHashEmbedder.",
                exc,
            )
            self._fallback_embedder = LightweightHashEmbedder(model_name=f"fallback:{self.model_name}")

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        self._ensure_model()

        if self._fallback_embedder is not None:
            return self._fallback_embedder.encode(texts)

        hashes = [_hash_text(t) for t in texts]
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        seen_missing_hashes: set[str] = set()

        for idx, (txt, h) in enumerate(zip(texts, hashes)):
            if h not in self._ram_cache and h not in seen_missing_hashes:
                seen_missing_hashes.add(h)
                missing_indices.append(idx)
                missing_texts.append(txt)

        if missing_texts:
            encoded = self._model.encode(  # type: ignore[union-attr]
                missing_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            encoded_norm = _l2_normalize(np.asarray(encoded, dtype=np.float32))
            for idx, vec in zip(missing_indices, encoded_norm):
                self._ram_cache[hashes[idx]] = vec
            self._save_disk_cache()

        return np.stack([self._ram_cache[h] for h in hashes], axis=0).astype(np.float32)


def build_embedder(
    model_name: Optional[str] = None,
    use_lightweight: bool = False,
    allow_fallback: bool = True,
) -> TextEmbedder:
    """Factory returning either LightweightHashEmbedder or SentenceTransformerEmbedder."""
    if use_lightweight:
        return LightweightHashEmbedder()
    return SentenceTransformerEmbedder(model_name=model_name, allow_fallback=allow_fallback)
