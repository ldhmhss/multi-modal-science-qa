from __future__ import annotations

import logging
from logging.config import dictConfig
from logging.handlers import RotatingFileHandler

from .settings import ensure_runtime_dirs, get_settings


def setup_logging() -> None:
    """Configure console + rotating file logging for the project."""

    settings = get_settings()
    ensure_runtime_dirs(settings)

    log_format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    log_file = settings.log_dir / "app.log"

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {
                    "format": log_format,
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "standard",
                    "level": settings.log_level,
                },
                "file": {
                    "()": RotatingFileHandler,
                    "filename": str(log_file),
                    "maxBytes": 10 * 1024 * 1024,
                    "backupCount": 5,
                    "formatter": "standard",
                    "level": settings.log_level,
                    "encoding": "utf-8",
                },
            },
            "root": {
                "handlers": ["console", "file"],
                "level": settings.log_level,
            },
        }
    )

    logging.captureWarnings(True)
