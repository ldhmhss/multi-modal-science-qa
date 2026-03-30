from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(default="science-qa-rag-platform", alias="APP_NAME")
    app_version: str = Field(default="0.1.0", alias="APP_VERSION")
    app_env: str = Field(default="dev", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")

    model_path: Path = Field(
        default=Path("models/finetuned_model"),
        alias="MODEL_PATH",
    )
    base_model_path: Path = Field(default=Path("models/base_model"), alias="BASE_MODEL_PATH")

    scienceqa_problems_path: Path = Field(
        default=Path(
            r"data/finetune_data/ScienceQA-main/data/scienceqa/problems.json"
        ),
        alias="SCIENCEQA_PROBLEMS_PATH",
    )
    scienceqa_pid_splits_path: Path = Field(
        default=Path(
            r"data/finetune_data/ScienceQA-main/data/scienceqa/pid_splits.json"
        ),
        alias="SCIENCEQA_PID_SPLITS_PATH",
    )
    ragqa_data_dir: Path = Field(
        default=Path(
            r"data/rag_data/RAG-Scientific-Question-Answering-main/Data"
        ),
        alias="RAGQA_DATA_DIR",
    )

    chroma_persist_dir: Path = Field(default=Path(".chroma"), alias="CHROMA_PERSIST_DIR")
    chroma_collection_main: str = Field(default="science_qa_main", alias="CHROMA_COLLECTION_MAIN")
    chroma_collection_context: str = Field(default="session_context", alias="CHROMA_COLLECTION_CONTEXT")
    chroma_client_mode: str = Field(default="local", alias="CHROMA_CLIENT_MODE")
    chroma_http_host: str = Field(default="127.0.0.1", alias="CHROMA_HTTP_HOST")
    chroma_http_port: int = Field(default=8000, alias="CHROMA_HTTP_PORT")
    chroma_http_ssl: bool = Field(default=False, alias="CHROMA_HTTP_SSL")
    chroma_http_tenant: str = Field(default="default_tenant", alias="CHROMA_HTTP_TENANT")
    chroma_http_database: str = Field(default="default_database", alias="CHROMA_HTTP_DATABASE")
    chroma_http_headers_json: str = Field(default="", alias="CHROMA_HTTP_HEADERS_JSON")

    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_dir: Path = Field(default=Path("logs"), alias="LOG_DIR")
    evaluation_log_path: Path = Field(default=Path("logs/evaluation.log"), alias="EVALUATION_LOG_PATH")
    log_file_enabled: bool = Field(default=True, alias="LOG_FILE_ENABLED")
    metrics_enabled: bool = Field(default=True, alias="METRICS_ENABLED")
    metrics_path: str = Field(default="/metrics", alias="METRICS_PATH")

    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")
    retrieval_threshold: float = Field(default=0.5, alias="RETRIEVAL_THRESHOLD")
    retrieval_fuzzy_low: float = Field(default=0.4, alias="RETRIEVAL_FUZZY_LOW")
    retrieval_fuzzy_high: float = Field(default=0.65, alias="RETRIEVAL_FUZZY_HIGH")
    retrieval_cache_enabled: bool = Field(default=True, alias="RETRIEVAL_CACHE_ENABLED")
    retrieval_cache_ttl_seconds: int = Field(default=30, alias="RETRIEVAL_CACHE_TTL_SECONDS")
    retrieval_cache_max_size: int = Field(default=1024, alias="RETRIEVAL_CACHE_MAX_SIZE")

    route_timeout_ms: int = Field(default=50, alias="ROUTE_TIMEOUT_MS")
    route_min_confidence: float = Field(default=0.35, alias="ROUTE_MIN_CONFIDENCE")
    route_min_margin: float = Field(default=0.08, alias="ROUTE_MIN_MARGIN")
    rewrite_timeout_ms: int = Field(default=70, alias="REWRITE_TIMEOUT_MS")
    max_model_output_tokens: int = Field(default=1024, alias="MAX_MODEL_OUTPUT_TOKENS")
    model_temperature: float = Field(default=0.3, alias="MODEL_TEMPERATURE")
    model_inference_mode: str = Field(default="auto", alias="MODEL_INFERENCE_MODE")
    model_api_base_url: str = Field(default="https://api.openai.com/v1", alias="MODEL_API_BASE_URL")
    model_api_key: str = Field(
        default="",
        alias="MODEL_API_KEY",
    )
    model_api_name: str = Field(default="gpt-4o-mini", alias="MODEL_API_NAME")
    model_api_timeout_seconds: float = Field(default=30.0, alias="MODEL_API_TIMEOUT_SECONDS")

    context_max_rounds: int = Field(default=50, alias="CONTEXT_MAX_ROUNDS")
    context_keep_recent_rounds: int = Field(default=20, alias="CONTEXT_KEEP_RECENT_ROUNDS")
    context_expire_seconds: int = Field(default=3600, alias="CONTEXT_EXPIRE_SECONDS")
    load_test_default_qps: int = Field(default=100, alias="LOAD_TEST_DEFAULT_QPS")
    load_test_default_duration_seconds: int = Field(default=30, alias="LOAD_TEST_DEFAULT_DURATION_SECONDS")
    load_test_default_concurrency: int = Field(default=64, alias="LOAD_TEST_DEFAULT_CONCURRENCY")

    def model_post_init(self, __context: object) -> None:
        object.__setattr__(self, "model_path", self._resolve_path(self.model_path))
        object.__setattr__(self, "base_model_path", self._resolve_path(self.base_model_path))
        object.__setattr__(self, "scienceqa_problems_path", self._resolve_path(self.scienceqa_problems_path))
        object.__setattr__(self, "scienceqa_pid_splits_path", self._resolve_path(self.scienceqa_pid_splits_path))
        object.__setattr__(self, "ragqa_data_dir", self._resolve_path(self.ragqa_data_dir))
        object.__setattr__(self, "chroma_persist_dir", self._resolve_path(self.chroma_persist_dir))
        object.__setattr__(self, "log_dir", self._resolve_path(self.log_dir))
        object.__setattr__(self, "evaluation_log_path", self._resolve_path(self.evaluation_log_path))

    @staticmethod
    def _resolve_path(path: Path) -> Path:
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def ensure_runtime_dirs(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    if str(cfg.chroma_client_mode).strip().lower() in {"local", "persistent"}:
        cfg.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    cfg.evaluation_log_path.parent.mkdir(parents=True, exist_ok=True)
