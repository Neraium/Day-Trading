from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Callable, TextIO

from .config import TradingConfig
from .data.providers import ProviderError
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
    import_data.add_argument(
        "--adjustment-status",
        choices=("adjusted", "unadjusted", "unknown"),
        default="unknown",
    )

    commands.add_parser("providers", help="Show historical providers and credential status.")

    download = commands.add_parser("download", help="Download and incrementally ingest one symbol.")
    _download_arguments(download)
    download.add_argument("symbol")

    universe = commands.add_parser("download-universe", help="Download the configured universe.")
    _download_arguments(universe)
    universe.add_argument("--symbols", help="Comma-separated override of the configured universe.")

    update = commands.add_parser("update", help="Refresh recent sessions through the latest completed XNYS session.")
    update.add_argument("--provider", default="polygon")
    update.add_argument("--symbols", help="Comma-separated override of the configured universe.")
    update.add_argument("--adjusted", action=argparse.BooleanOptionalAction, default=True)
    update.add_argument("--refresh-sessions", type=int, default=5)

    coverage = commands.add_parser("coverage", help="Show historical coverage and ingestion state.")
    coverage.add_argument("symbols", nargs="*")

    validate = commands.add_parser("validate", help="Validate stored bars and preserve a quality report.")
    validate.add_argument("--symbol")
    validate.add_argument("--start")
    validate.add_argument("--end")

    rebuild = commands.add_parser("rebuild-features", help="Intentionally rebuild causal features and memory.")
    rebuild.add_argument("--start", help="First session to incrementally rebuild.")
    rebuild.add_argument("--full", action="store_true", help="Rebuild all stored history.")

    serve = commands.add_parser("serve", help="Start the API and dashboard.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    evaluate = commands.add_parser(
        "evaluate",
        help="Evaluate retrieval and historical-outcome discrimination in a replay session.",
    )
    evaluate.add_argument("symbol")
    evaluate.add_argument("session_date")
    evaluate.add_argument(
        "--step",
        type=int,
        default=30,
        help="Sample every N replay minutes; retrieval diagnostics support 5, 15, and 30 (default: 30).",
    )
    evaluate_batch = commands.add_parser(
        "evaluate-batch",
        help="Compactly aggregate historical-outcome diagnostics across symbols and sessions.",
    )
    evaluate_batch.add_argument("--symbols", nargs="+", required=True)
    evaluate_batch.add_argument("--start", required=True, help="Inclusive date (YYYY-MM-DD).")
    evaluate_batch.add_argument("--end", required=True, help="Inclusive date (YYYY-MM-DD).")
    evaluate_batch.add_argument(
        "--step",
        type=int,
        default=15,
        help="Sample every N replay minutes (default: 15).",
    )
    return root


def _download_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--start", required=True, help="Inclusive date (YYYY-MM-DD).")
    command.add_argument("--end", required=True, help="Inclusive date (YYYY-MM-DD).")
    command.add_argument("--provider", default="polygon")
    command.add_argument("--adjusted", action=argparse.BooleanOptionalAction, default=True)
    command.add_argument("--no-resume", action="store_true")
    command.add_argument("--refresh", action="store_true")


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    config = TradingConfig(data_dir=args.data_dir) if args.data_dir else TradingConfig()
    service = NeraiumTradingService(config)
    try:
        result = _execute(args, service)
    except (ProviderError, ValueError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        raise SystemExit(2) from None
    if result is not None:
        print(json.dumps(result, indent=2, default=str))


def _execute(args: argparse.Namespace, service: NeraiumTradingService) -> dict[str, object] | None:
    if args.command == "bootstrap":
        return service.bootstrap_demo(force=args.force, sessions=args.sessions)
    if args.command == "import":
        return service.import_files(
            args.paths,
            assumed_timezone=args.assumed_timezone,
            adjustment_status=args.adjustment_status,
        )
    if args.command == "providers":
        return {"providers": service.providers()}
    if args.command == "download":
        return service.download(
            args.symbol,
            args.start,
            args.end,
            provider_name=args.provider,
            adjusted=args.adjusted,
            resume=not args.no_resume,
            refresh=args.refresh,
            progress=_progress,
        )
    if args.command == "download-universe":
        return service.download_universe(
            args.start,
            args.end,
            symbols=_symbols(args.symbols),
            provider_name=args.provider,
            adjusted=args.adjusted,
            resume=not args.no_resume,
            refresh=args.refresh,
            progress=_progress,
        )
    if args.command == "update":
        return service.update_latest(
            symbols=_symbols(args.symbols),
            provider_name=args.provider,
            adjusted=args.adjusted,
            refresh_sessions=args.refresh_sessions,
            progress=_progress,
        )
    if args.command == "coverage":
        return service.coverage(symbols=args.symbols or None)
    if args.command == "validate":
        return service.validate_data(symbol=args.symbol, start_date=args.start, end_date=args.end)
    if args.command == "rebuild-features":
        return service.rebuild_features(start_date=args.start, full=args.full)
    if args.command == "evaluate":
        return service.evaluator().evaluate(args.symbol, args.session_date, step=args.step)
    if args.command == "evaluate-batch":
        return service.batch_evaluator().evaluate(
            args.symbols,
            args.start,
            args.end,
            step=args.step,
            progress=_BatchProgress(),
        )
    if args.command == "serve":
        import uvicorn

        uvicorn.run("neraium_trading.api:app", host=args.host, port=args.port, reload=args.reload)
        return None
    raise ValueError(f"unsupported command: {args.command}")


def _symbols(value: str | None) -> tuple[str, ...] | None:
    return tuple(item.strip().upper() for item in value.split(",") if item.strip()) if value else None


def _progress(event: dict[str, object]) -> None:
    if event.get("event") == "page":
        print(
            f"[{event.get('symbol')}] page {event.get('pages_completed')}: "
            f"received {event.get('rows_received')} rows; inserted {event.get('rows_inserted')}",
            file=sys.stderr,
            flush=True,
        )
    elif event.get("event") == "complete":
        print(f"[{event.get('symbol')}] download complete", file=sys.stderr, flush=True)


class _BatchProgress:
    def __init__(
        self,
        *,
        stream: TextIO | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.clock = clock or time.monotonic
        self.started_at: float | None = None

    def __call__(self, event: dict[str, object]) -> None:
        if event.get("event") == "start":
            self.started_at = self.clock()
            return
        if event.get("event") != "pair":
            return

        now = self.clock()
        started_at = self.started_at if self.started_at is not None else now
        elapsed = max(0.0, now - started_at)
        completed = int(event["completed"])
        total = int(event["total"])
        percentage = 100.0 * completed / total
        eta = elapsed * (total - completed) / completed
        print(
            f"[{completed}/{total}] {event['symbol']} {event['session_date']} | "
            f"{event['status']} | {percentage:.1f}% | elapsed {_duration(elapsed)} | "
            f"ETA {_duration(eta)}",
            file=self.stream,
            flush=True,
        )


def _duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


if __name__ == "__main__":
    main()
