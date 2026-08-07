from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from neraium_intelligence import JsonlEvidencePackageStore
from pydantic import BaseModel, ConfigDict

from . import __version__
from .service import NeraiumTradingService


STATIC_DIR = Path(__file__).with_name("static")


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidencePersistRequest(StrictRequest):
    symbol: str
    session_date: str
    index: int


def create_app(
    service: NeraiumTradingService | None = None,
    *,
    bootstrap_on_startup: bool = True,
) -> FastAPI:
    runtime = service or NeraiumTradingService()
    package_store = JsonlEvidencePackageStore(runtime.config.data_dir / "evidence" / "packages.jsonl")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if bootstrap_on_startup:
            if not runtime.store.bars_exist():
                runtime.bootstrap_demo()
            elif not runtime.store.exists():
                runtime.rebuild_features(full=True)
        yield

    application = FastAPI(
        title="Neraium Day Trading",
        version=__version__,
        description="Evidence-backed behavioral intelligence for intraday markets; no trade execution.",
        lifespan=lifespan,
    )
    application.state.service = runtime
    application.state.package_store = package_store
    application.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

    @application.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/api/health")
    def health() -> dict[str, object]:
        metadata = runtime.store.read_metadata()
        return {
            "status": "ok",
            "version": __version__,
            "dataset_ready": runtime.store.exists(),
            "dataset_id": metadata.get("dataset_id"),
            "is_synthetic": metadata.get("is_synthetic", False),
            "execution_enabled": False,
        }

    @application.get("/api/config")
    def config() -> dict[str, object]:
        metadata = runtime.store.read_metadata()
        return {
            "watchlist": runtime.config.watchlist,
            "historical_universe": runtime.config.historical_universe,
            "context_symbols": runtime.config.context_symbols,
            "broad_market_symbol": runtime.config.broad_market_symbol,
            "growth_market_symbol": runtime.config.growth_market_symbol,
            "sector_by_symbol": runtime.config.sector_by_symbol,
            "outcome_windows": runtime.config.outcome_windows,
            "metadata": metadata,
            "principles": [
                "Related does not mean causal.",
                "Similarity does not mean prediction.",
                "Unknown is a valid result.",
                "Decision support, not decision replacement.",
            ],
        }

    @application.get("/api/replay/dates")
    def replay_dates(symbol: str = Query(..., min_length=1)) -> dict[str, object]:
        dates = runtime.replay_engine().dates(symbol.upper())
        if not dates:
            raise HTTPException(status_code=404, detail="No replay sessions found for symbol.")
        return {"symbol": symbol.upper(), "dates": dates}

    @application.get("/api/replay/snapshot")
    def replay_snapshot(
        symbol: str = Query(..., min_length=1),
        session_date: str = Query(...),
        index: int = Query(0, ge=0),
    ) -> dict[str, object]:
        try:
            return runtime.replay_engine().snapshot(symbol, session_date, index).model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/api/watchlist")
    def watchlist(session_date: str, index: int = Query(0, ge=0)) -> dict[str, object]:
        return {
            "session_date": session_date,
            "index": index,
            "items": runtime.replay_engine().watchlist(session_date, index),
        }

    @application.get("/api/evaluation")
    def evaluation(symbol: str, session_date: str, step: int = Query(30, ge=5, le=120)) -> dict[str, object]:
        try:
            return runtime.evaluator().evaluate(symbol, session_date, step=step)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/api/evidence/packages", status_code=201)
    def persist_evidence(request: EvidencePersistRequest) -> dict[str, object]:
        try:
            snapshot = runtime.replay_engine().snapshot(
                request.symbol, request.session_date, request.index
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        package = snapshot.evidence_package
        package_id = str(package["id"])
        if package_store.get(package_id) is None:
            from neraium_intelligence import EvidencePackage

            package_store.append(EvidencePackage.model_validate(package))
        return package

    @application.get("/api/evidence/packages")
    def list_evidence(limit: int = Query(20, ge=1, le=200)) -> dict[str, object]:
        return {
            "packages": [package.model_dump(mode="json") for package in package_store.list(limit=limit)]
        }

    @application.get("/api/evidence/packages/{package_id}")
    def get_evidence(package_id: str) -> dict[str, object]:
        package = package_store.get(package_id)
        if package is None:
            raise HTTPException(status_code=404, detail="Evidence Package not found.")
        return package.model_dump(mode="json")

    return application


app = create_app()
