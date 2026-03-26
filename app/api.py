from __future__ import annotations

"""Non-FastAPI compatibility entry.

This project now runs with `app.simple_server` (stdlib HTTP server) to avoid FastAPI dependency.
"""

from app.simple_server import main


if __name__ == "__main__":
    main()

