from __future__ import annotations

import argparse
import json

from src.config import ensure_runtime_dirs, get_settings, setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local helper CLI for science-qa-rag-platform")
    parser.add_argument(
        "command",
        choices=["show-config", "init-runtime"],
        help="Command to execute",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()

    if args.command == "init-runtime":
        ensure_runtime_dirs(settings)
        print("Runtime directories initialized.")
        return

    if args.command == "show-config":
        setup_logging()
        output = settings.model_dump(mode="json", by_alias=True)
        print(json.dumps(output, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
