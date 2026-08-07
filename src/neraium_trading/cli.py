from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import TradingConfig
from .service import NeraiumTradingService


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="neraium-trading")
    root.add_argument("--data-dir", type=Path, help="Override the processed-data directory.")
    commands = root.add_subparsers(dest="command", required=True)
    bootstrap = commands.add_parser("bootstrap", help="Build the deterministic synthetic demo dataset.")
    bootstrap.add_argument("--force", action="store_true")
    bootstrap.add_argument("--sessions", type=int, default=42)
    import_data = commands.add_parser("import", help="Import historical CSV or Parquet minute bars.")
    import_data.add_argument("paths", nargs="+")
    import_data.add_argument("--assumed-timezone", default="America/New_York")
    serve = commands.add_parser("serve", help="Start the API and dashboard.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    evaluate = commands.add_parser("evaluate", help="Evaluate retrieval behavior in a replay session.")
    evaluate.add_argument("symbol")
    evaluate.add_argument("session_date")
    evaluate.add_argument("--step", type=int, default=30)
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    config = TradingConfig(data_dir=args.data_dir) if args.data_dir else TradingConfig()
    service = NeraiumTradingService(config)
    if args.command == "bootstrap":
        print(json.dumps(service.bootstrap_demo(force=args.force, sessions=args.sessions), indent=2))
    elif args.command == "import":
        print(
            json.dumps(
                service.import_files(args.paths, assumed_timezone=args.assumed_timezone), indent=2
            )
        )
    elif args.command == "evaluate":
        print(json.dumps(service.evaluator().evaluate(args.symbol, args.session_date, step=args.step), indent=2))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("neraium_trading.api:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
