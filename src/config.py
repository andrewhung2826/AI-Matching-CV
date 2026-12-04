"""Centralized configuration and path management loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env into process environment if present without overriding existing vars
load_dotenv(PROJECT_ROOT / ".env", override=False)


class Settings(BaseSettings):
    """Application settings resolved from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    random_seed: int = Field(default=42, ge=0, alias="RANDOM_SEED")

    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    raw_data_dir: Path = Field(default=Path("data/raw"), alias="RAW_DATA_DIR")
    processed_data_dir: Path = Field(default=Path("data/processed"), alias="PROCESSED_DATA_DIR")
    golden_test_dir: Path = Field(default=Path("data/golden_test"), alias="GOLDEN_TEST_DIR")

    hf_dataset_name: str = Field(
        default="netsol/resume-score-details",
        alias="HF_DATASET_NAME",
    )
    hf_token: Optional[str] = Field(default=None, alias="HF_TOKEN")
    default_hard_negative_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=5.0,
        alias="DEFAULT_HARD_NEGATIVE_RATIO",
    )

    # Phase 3: LLM Extraction & Verification settings
    llm_provider: Literal["gemini", "ollama"] = Field(
        default="gemini",
        alias="LLM_PROVIDER",
    )
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        alias="OLLAMA_BASE_URL",
    )
    ollama_model: str = Field(default="qwen2.5:7b", alias="OLLAMA_MODEL")
    evidence_fuzzy_threshold: int = Field(
        default=85,
        ge=0,
        le=100,
        alias="EVIDENCE_FUZZY_THRESHOLD",
    )

    # Phase 4: Embeddings, ML Training & Reports settings
    embedding_model: str = Field(
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        alias="EMBEDDING_MODEL",
    )
    models_dir: Path = Field(default=Path("models"), alias="MODELS_DIR")
    reports_dir: Path = Field(default=Path("reports"), alias="REPORTS_DIR")

    # Phase 6: Backend Database & Upload limits
    db_path: Path = Field(default=Path("data/recruitment.db"), alias="DB_PATH")
    max_upload_size_mb: int = Field(default=5, ge=1, le=50, alias="MAX_UPLOAD_SIZE_MB")
    cors_origins: str = Field(default="*", alias="CORS_ORIGINS")

    @field_validator(
        "data_dir",
        "raw_data_dir",
        "processed_data_dir",
        "golden_test_dir",
        "models_dir",
        "reports_dir",
        "db_path",
        mode="after",
    )
    @classmethod
    def resolve_relative_path(cls, value: Path) -> Path:
        """Resolve relative directory paths against the project root."""
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def train_pairs_path(self) -> Path:
        return self.processed_data_dir / "train_pairs.csv"

    @property
    def matcher_bundle_path(self) -> Path:
        return self.models_dir / "matcher_bundle.joblib"

    @property
    def golden_raw_cvs_dir(self) -> Path:
        return self.golden_test_dir / "raw_cvs"

    @property
    def golden_annotator_a_dir(self) -> Path:
        return self.golden_test_dir / "annotator_a"

    @property
    def golden_annotator_b_dir(self) -> Path:
        return self.golden_test_dir / "annotator_b"

    @property
    def golden_ground_truth_dir(self) -> Path:
        return self.golden_test_dir / "ground_truth"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()


settings = get_settings()
