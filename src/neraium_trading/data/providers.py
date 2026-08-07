from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import date
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
import pandas as pd

from .schema import AdjustmentStatus, DataKind, validate_bars


class ProviderError(RuntimeError):
    """Base class for actionable historical-provider failures."""


class ProviderConfigurationError(ProviderError):
    pass


class ProviderAuthenticationError(ProviderError):
    pass


class ProviderRateLimitError(ProviderError):
    pass


class ProviderResponseError(ProviderError):
    pass


@dataclass(frozen=True)
class HistoricalBarsRequest:
    symbol: str
    start_date: date
    end_date: date
    timeframe: str = "1min"
    adjusted: bool | None = True
    regular_session_only: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", self.symbol.strip().upper())
        if not self.symbol:
            raise ValueError("symbol is required")
        if self.start_date > self.end_date:
            raise ValueError("start_date must be on or before end_date")
        if self.timeframe != "1min":
            raise ValueError("historical providers currently support only the 1min timeframe")


@dataclass(frozen=True)
class ProviderMetadata:
    name: str
    display_name: str
    supports_adjusted: bool
    supports_unadjusted: bool
    supports_pagination: bool
    credential_environment_variables: tuple[str, ...]
    rate_limit_description: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ProviderPage:
    bars: pd.DataFrame
    next_cursor: str | None
    provider_request_id: str | None = None
    raw_result_count: int = 0
    duplicate_count: int = 0
    out_of_order_count: int = 0


class HistoricalMinuteBarProvider(ABC):
    @property
    @abstractmethod
    def metadata(self) -> ProviderMetadata: ...

    @abstractmethod
    def configuration_status(self) -> dict[str, object]: ...

    @abstractmethod
    def iter_pages(
        self, request: HistoricalBarsRequest, *, cursor: str | None = None
    ) -> Iterator[ProviderPage]: ...

    def load_request(self, request: HistoricalBarsRequest) -> pd.DataFrame:
        pages = [page.bars for page in self.iter_pages(request)]
        return pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()


class MarketDataProvider(ABC):
    """Backward-compatible boundary for finite file-backed sources."""

    @abstractmethod
    def load_bars(self) -> pd.DataFrame: ...


class HistoricalFileProvider(MarketDataProvider):
    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        assumed_timezone: str = "America/New_York",
        adjustment_status: str | AdjustmentStatus = AdjustmentStatus.UNKNOWN,
    ) -> None:
        self.paths = [Path(path) for path in paths]
        self.assumed_timezone = assumed_timezone
        self.adjustment_status = adjustment_status
        self.out_of_order_count = 0

    def load_bars(self) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for path in self.paths:
            suffix = path.suffix.lower()
            if suffix == ".csv":
                frame = pd.read_csv(path)
            elif suffix in {".parquet", ".pq"}:
                frame = pd.read_parquet(path)
            else:
                raise ValueError(f"unsupported market-data file: {path}")
            if "symbol" not in frame.columns:
                frame["symbol"] = path.stem.split("_")[0].upper()
            if "source" not in frame.columns:
                frame["source"] = "external_file"
            if "adjustment_status" not in frame.columns:
                frame["adjustment_status"] = str(self.adjustment_status)
            if "data_kind" not in frame.columns:
                frame["data_kind"] = DataKind.REAL.value
            frames.append(frame)
        if not frames:
            raise ValueError("at least one CSV or Parquet path is required")
        combined = pd.concat(frames, ignore_index=True)
        parsed = combined.assign(_timestamp=pd.to_datetime(combined["timestamp"], errors="coerce"))
        self.out_of_order_count = sum(
            not group["_timestamp"].is_monotonic_increasing
            for _, group in parsed.groupby("symbol", sort=False)
        )
        result, _ = validate_bars(combined, assumed_timezone=self.assumed_timezone)
        return result


class _RateLimiter:
    def __init__(self, requests_per_minute: int, *, sleep: Callable[[float], None]) -> None:
        self.minimum_interval = 60.0 / max(1, requests_per_minute)
        self.sleep = sleep
        self.last_request_at: float | None = None

    def wait(self) -> None:
        now = time.monotonic()
        if self.last_request_at is not None:
            remaining = self.minimum_interval - (now - self.last_request_at)
            if remaining > 0:
                self.sleep(remaining)
        self.last_request_at = time.monotonic()


class PolygonHistoricalProvider(HistoricalMinuteBarProvider):
    """Polygon (now Massive) REST aggregates converted into canonical bars."""

    base_url = "https://api.massive.com"
    retryable_statuses = {429, 500, 502, 503, 504}

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        requests_per_minute: int | None = None,
        max_retries: int = 5,
        backoff_base_seconds: float = 1.0,
        backoff_cap_seconds: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key or os.getenv("MASSIVE_API_KEY") or os.getenv("POLYGON_API_KEY")
        self.base_url = (base_url or os.getenv("POLYGON_BASE_URL") or self.base_url).rstrip("/")
        self.client = client or httpx.Client(timeout=30.0)
        configured_rate = requests_per_minute or int(os.getenv("POLYGON_REQUESTS_PER_MINUTE", "5"))
        self.rate_limiter = _RateLimiter(configured_rate, sleep=sleep)
        self.max_retries = max(0, max_retries)
        self.backoff_base_seconds = max(0.0, backoff_base_seconds)
        self.backoff_cap_seconds = max(0.0, backoff_cap_seconds)
        self.sleep = sleep

    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata(
            name="polygon",
            display_name="Polygon / Massive",
            supports_adjusted=True,
            supports_unadjusted=True,
            supports_pagination=True,
            credential_environment_variables=("POLYGON_API_KEY", "MASSIVE_API_KEY"),
            rate_limit_description="Client-side requests/minute is controlled by POLYGON_REQUESTS_PER_MINUTE (default 5); HTTP 429 is retried with bounded backoff.",
        )

    def configuration_status(self) -> dict[str, object]:
        configured = bool(self.api_key)
        return {
            **self.metadata.to_dict(),
            "configured": configured,
            "message": (
                "Polygon is configured."
                if configured
                else "Polygon/Massive credentials are missing. Set POLYGON_API_KEY (or MASSIVE_API_KEY) in the environment; do not commit the key."
            ),
        }

    def iter_pages(
        self, request: HistoricalBarsRequest, *, cursor: str | None = None
    ) -> Iterator[ProviderPage]:
        if not self.api_key:
            raise ProviderConfigurationError(str(self.configuration_status()["message"]))
        adjusted = True if request.adjusted is None else request.adjusted
        url = cursor or (
            f"{self.base_url}/v2/aggs/ticker/{request.symbol}/range/1/minute/"
            f"{request.start_date.isoformat()}/{request.end_date.isoformat()}"
        )
        first = cursor is None
        while url:
            if not _is_polygon_api_url(url, configured_base=self.base_url):
                raise ProviderResponseError("Polygon pagination returned an unexpected host; refusing to send credentials.")
            params: dict[str, Any] = {"apiKey": self.api_key}
            if first:
                params.update({"adjusted": str(adjusted).lower(), "sort": "asc", "limit": 50_000})
            response = self._get(url, params=params)
            try:
                payload = response.json()
            except ValueError as exc:
                raise ProviderResponseError("Polygon returned a non-JSON response.") from exc
            if payload.get("status") in {"ERROR", "NOT_AUTHORIZED"}:
                message = _redact_secret(
                    str(payload.get("error") or payload.get("message") or "unknown Polygon error"),
                    self.api_key,
                )
                raise ProviderResponseError(f"Polygon rejected the historical-data request: {message}")
            raw_results = payload.get("results") or []
            if not isinstance(raw_results, list):
                raise ProviderResponseError("Polygon response field 'results' was not a list.")
            frame, duplicate_count, out_of_order_count = self._canonicalize_results(
                request.symbol, raw_results, adjusted=adjusted
            )
            next_url = _without_secret_query(payload.get("next_url"))
            yield ProviderPage(
                bars=frame,
                next_cursor=next_url,
                provider_request_id=payload.get("request_id"),
                raw_result_count=len(raw_results),
                duplicate_count=duplicate_count,
                out_of_order_count=out_of_order_count,
            )
            url = next_url
            first = False

    def _get(self, url: str, *, params: dict[str, Any]) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self.rate_limiter.wait()
            try:
                response = self.client.get(url, params=params)
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                self.sleep(self._backoff(attempt, None))
                continue
            if response.status_code in {401, 403}:
                raise ProviderAuthenticationError(
                    "Polygon authentication or subscription authorization failed. Check POLYGON_API_KEY and historical-minute plan access."
                )
            if response.status_code in self.retryable_statuses:
                if attempt >= self.max_retries:
                    error_type = ProviderRateLimitError if response.status_code == 429 else ProviderResponseError
                    raise error_type(f"Polygon remained unavailable after {attempt + 1} attempts (HTTP {response.status_code}).")
                self.sleep(self._backoff(attempt, response.headers.get("Retry-After")))
                continue
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                detail = _redact_secret(response.text[:240], self.api_key)
                raise ProviderResponseError(f"Polygon request failed with HTTP {response.status_code}: {detail}") from exc
            return response
        error_name = type(last_error).__name__ if last_error is not None else "network error"
        raise ProviderResponseError(f"Polygon request failed after bounded retries ({error_name}).")

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(self.backoff_cap_seconds, max(0.0, float(retry_after)))
            except ValueError:
                pass
        return min(self.backoff_cap_seconds, self.backoff_base_seconds * (2**attempt))

    @staticmethod
    def _canonicalize_results(
        symbol: str, results: list[dict[str, Any]], *, adjusted: bool
    ) -> tuple[pd.DataFrame, int, int]:
        ingested_at = pd.Timestamp.now(tz="UTC")
        rows = [
            {
                "symbol": symbol,
                "timestamp": pd.to_datetime(item.get("t"), unit="ms", utc=True),
                "open": item.get("o"),
                "high": item.get("h"),
                "low": item.get("l"),
                "close": item.get("c"),
                "volume": item.get("v"),
                "vwap": item.get("vw"),
                "trade_count": item.get("n"),
                "source": "polygon",
                "adjustment_status": "adjusted" if adjusted else "unadjusted",
                "ingestion_timestamp": ingested_at,
                "data_kind": "real",
            }
            for item in results
        ]
        if not rows:
            return pd.DataFrame(columns=["symbol", "timestamp", "open", "high", "low", "close", "volume"]), 0, 0
        raw = pd.DataFrame(rows)
        out_of_order_count = int((raw["timestamp"].diff().dropna() < pd.Timedelta(0)).sum())
        duplicate_mask = raw.duplicated(["symbol", "timestamp"], keep=False)
        duplicate_count = int(duplicate_mask.sum())
        if duplicate_count:
            duplicate_groups = raw[duplicate_mask].drop(columns="ingestion_timestamp").groupby(["symbol", "timestamp"], dropna=False)
            if any(len(group.drop_duplicates()) > 1 for _, group in duplicate_groups):
                raise ProviderResponseError("Polygon returned conflicting bars for the same symbol/timestamp.")
            raw = raw.drop_duplicates(["symbol", "timestamp"], keep="last")
        canonical, _ = validate_bars(raw, regular_session_only=False)
        return canonical, duplicate_count, out_of_order_count


def provider_registry() -> dict[str, type[HistoricalMinuteBarProvider]]:
    # New providers can be registered here without leaking their wire formats downstream.
    return {"polygon": PolygonHistoricalProvider}


def configured_provider_statuses() -> list[dict[str, object]]:
    statuses: list[dict[str, object]] = []
    for provider_type in provider_registry().values():
        provider = provider_type()
        statuses.append(provider.configuration_status())
        client = getattr(provider, "client", None)
        if client is not None:
            client.close()
    return statuses


def _without_secret_query(value: object) -> str | None:
    if not value:
        return None
    parsed = urlsplit(str(value))
    query = [(key, item) for key, item in parse_qsl(parsed.query) if key.lower() not in {"apikey", "api_key"}]
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment))


def _is_polygon_api_url(value: str, *, configured_base: str) -> bool:
    parsed = urlsplit(value)
    configured = urlsplit(configured_base)
    allowed = {"api.polygon.io", "api.massive.com", configured.hostname}
    return parsed.scheme == configured.scheme == "https" and parsed.hostname in allowed


def _redact_secret(value: str, secret: str | None) -> str:
    return value.replace(secret, "[REDACTED]") if secret else value
