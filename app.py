"""Command-line entry point for GPS Viewer."""

from __future__ import annotations

import argparse
from pathlib import Path

from gps_viewer import create_app


def parse_args() -> argparse.Namespace:
    default_data = Path(__file__).resolve().parent.parent / "isoblue_6088_full" / "gps"
    parser = argparse.ArgumentParser(description="Run the local GPS trajectory viewer.")
    parser.add_argument("--data-dir", type=Path, default=default_data, help="GPS file directory")
    parser.add_argument("--host", default="127.0.0.1", help="Listening address")
    parser.add_argument("--port", type=int, default=8050, help="Listening port")
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args.data_dir)
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()

