from .coref_resolver import CorefResolution, resolve_coreferences
from .normalizer import RewriteResult, rewrite_question
from .validator import RewriteValidation, validate_rewrite

try:
    from .context_fetcher import RewriteContextFetcher
except Exception:  # noqa: BLE001
    RewriteContextFetcher = None  # type: ignore[assignment]

__all__ = [
    "CorefResolution",
    "RewriteResult",
    "RewriteValidation",
    "resolve_coreferences",
    "rewrite_question",
    "validate_rewrite",
]

if RewriteContextFetcher is not None:
    __all__.append("RewriteContextFetcher")
