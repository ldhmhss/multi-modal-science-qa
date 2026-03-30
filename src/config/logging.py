from __future__ import annotations

import logging
from logging.config import dictConfig

from .settings import ensure_runtime_dirs, get_settings


def setup_logging() -> None:
    """Configure logging for local dev and container runtime."""

    settings = get_settings()
    ensure_runtime_dirs(settings)

    log_format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    log_file = settings.log_dir / "app.log"

    handlers: dict[str, dict[str, object]] = {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "level": settings.log_level,
        }
    }
    root_handlers = ["console"]

    if settings.log_file_enabled:
        handlers["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(log_file),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
            "formatter": "standard",
            "level": settings.log_level,
            "encoding": "utf-8",
        }
        root_handlers.append("file")

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {
                    "format": log_format,
                }
            },
            "handlers": handlers,
            "root": {
                "handlers": root_handlers,
                "level": settings.log_level,
            },
        }
    )

    logging.captureWarnings(True)

