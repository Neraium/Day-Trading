# Neraium Day Trading

Neraium Day Trading is a first functional prototype of an evidence-first behavioral intelligence system for liquid US equities. It describes current intraday behavior, identifies meaningful changes, retrieves comparable states from completed historical sessions, and preserves what happened afterward as historical observations.

It does **not** emit `BUY`/`SELL` signals, forecast probabilities, execute trades, or treat historical similarity as a promise. Related does not mean causal; similarity does not mean prediction; unknown is a valid result.

The repository runs without market-data credentials. On first start it builds a deterministic dataset clearly labeled **SYNTHETIC — NOT REAL MARKET HISTORY**.

## Architecture

```text
CSV / Parquet / future provider adapter
                  │
                  ▼
 canonical UTC OHLCV validation ──► symbol/year Parquet store
                  │
                  ▼
       causal intraday features ◄── synchronized SPY / QQQ / sector context
                  │
                  ▼
       structured market state
                  │
        ┌─────────┴──────────┐
        ▼                    ▼
shared behavioral       historical outcome windows
memory + weighted       (only after completed matches)
similarity                  │
        └─────────┬──────────┘
                  ▼
 shared Neraium Evidence Package
                  │
        replay / evaluation / API
                  │
                  ▼
       behavioral-intelligence dashboard
```

The reusable engine lives in [`../Neraium-1.0/shared/neraium-intelligence`](../Neraium-1.0/shared/neraium-intelligence). It owns strict evidence records, independent confidence/support dimensions, limitations, unknowns, historical-comparison contracts, temporal eligibility, inspectable weighted similarity, behavioral-memory abstractions, and JSONL Evidence Package persistence. The existing Neraium facilities application remains unchanged.

This application owns everything market-specific: OHLCV ingestion, US session handling, features, state semantics, trading similarity configuration, historical outcomes, replay, evaluation, and the dashboard.

## Quick start

Prerequisites: Python 3.11+ and the sibling `/home/ubuntu/Neraium-1.0` repository.

```bash
cd /home/ubuntu/Day-Trading
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
neraium-trading bootstrap
neraium-trading serve
```

Open <http://127.0.0.1:8000>. The API schema is at <http://127.0.0.1:8000/docs>.

`serve` also bootstraps demo data when processed data is absent, so after setup this is sufficient:

```bash
neraium-trading serve
```

Useful commands:

```bash
# Rebuild 42 deterministic synthetic sessions
neraium-trading bootstrap --force --sessions 42

# Run a retrieval-quality evaluation (not a profit backtest)
neraium-trading evaluate NVDA 2024-02-29 --step 30

# Use another data directory
neraium-trading --data-dir /absolute/path/to/data bootstrap

# Tests
python -m pytest -q
```

## Data format and import

CSV and Parquet inputs use this canonical schema:

| Column | Meaning |
| --- | --- |
| `symbol` | Instrument identifier; normalized to uppercase |
| `timestamp` | Bar timestamp. Zoned values retain their instant; naive values default to America/New_York |
| `open`, `high`, `low`, `close` | Positive prices with enforced OHLC consistency |
| `volume` | Non-negative minute volume |

Rows must be unique by `(symbol, timestamp)` and must fall inside the US regular session `[09:30, 16:00)` Eastern on a weekday. Canonical timestamps are stored in UTC. Input data should include the watched equities and any desired context instruments (for example SPY, QQQ, and sector ETFs).

```bash
neraium-trading import history/NVDA.csv history/SPY.parquet history/QQQ.parquet history/SMH.parquet

# If naive timestamps use another source zone
neraium-trading import history/*.csv --assumed-timezone America/New_York
```

Processed bars and features are partitioned as Parquet by symbol and year under `data/bars/` and `data/features/`. This supports multi-year minute histories without treating five years as one averaged baseline. The provider interface in `data/providers.py` is the extension point for Polygon, Alpaca, Databento, Interactive Brokers, or another historical/live source; V1 requires no paid credentials.

## Causal feature pipeline

For every minute, the engine calculates only values knowable at that timestamp:

- 1-, 5-, 15-, and 30-minute returns and cumulative session return;
- cumulative VWAP and distance from VWAP;
- raw, rolling, and same-minute historical relative volume;
- rolling realized volatility;
- causally forming then fixed 15-minute opening range and distance from each boundary;
- prior completed session high, low, close, and overnight gap;
- synchronized SPY-, QQQ-, and configured sector-relative behavior;
- minutes since open and cyclic time-of-day values; and
- directional and VWAP-relationship persistence.

Relative volume compares current cumulative volume with prior sessions at the same minute. Previous-day features use a one-session shift. Opening-range values only include opening-range bars observed so far. The leakage tests recompute features on a prefix and mutate all future prices and volumes to verify the as-of row is unchanged.

## Behavioral state and memory

A state is structured, not collapsed into one arbitrary score. It contains separate price, volume, VWAP, volatility, opening-range, gap, relative-strength, time-of-day, persistence, market-context, change, and data-quality sections.

The persistent memory samples historical states every five minutes into Parquet. Retrieval uses the shared Neraium `WeightedSimilarityEngine` with market-owned weights and fixed, inspectable scales. It compares time since open, rolling returns, session position, VWAP distance, relative/rolling volume, realized volatility, opening-range position, gap, SPY/QQQ/sector context, and persistence.

For feature `i`, component similarity is:

```text
component_similarity_i = exp(-abs(current_i - historical_i) / configured_scale_i)
overall_similarity = sum(component_similarity_i * normalized_weight_i)
```

Every component, weight, value, normalized difference, and explanation is returned. Missing dimensions are unavailable, never silently treated as a perfect match. At least 68% of configured feature weight must be supported. Candidate timestamps must be earlier than the replay timestamp, and retrieval excludes the current session so historical outcomes are available only from completed sessions. Results are diversified to one state per historical session.

Similarity is descriptive and is not converted into an outcome probability.

## Historical outcomes

Each retrieved match carries observations for 5, 15, 30, and 60 minutes plus the remainder of that session:

- forward return;
- maximum favorable and adverse movement relative to the matched close;
- later VWAP loss/reclaim;
- opening-range high/low breaks; and
- subsequent session-high/session-low movement.

The UI also summarizes the distribution, range, and positive/negative counts. These outcome fields are calculated after retrieval and are never similarity inputs.

## Evidence Packages

Every replay snapshot produces a deterministic, serializable `neraium-evidence-package-v1` containing:

- symbol and observation timestamp;
- observed behavior and persistence;
- synchronized current context;
- supporting and contradicting evidence;
- historical comparisons, full similarity components, and historical outcomes;
- important differences;
- independent historical-retrieval and data-quality support dimensions;
- an explicitly unknown outcome-direction dimension;
- data quality and synthetic-data identity;
- evidence-backed limitations and unknowns; and
- algorithm/data provenance and the replay as-of timestamp.

Use **Preserve package** in the dashboard or `POST /api/evidence/packages`. Packages are append-only JSONL records under `data/evidence/packages.jsonl`. Identical inputs produce the same package ID.

## Replay and API

Replay is stateless: select a symbol, date, and zero-based minute index. Each request rebuilds the state at that point and applies the same strict time boundary.

Key endpoints:

- `GET /api/config`
- `GET /api/replay/dates?symbol=NVDA`
- `GET /api/replay/snapshot?symbol=NVDA&session_date=2024-02-29&index=75`
- `GET /api/watchlist?session_date=2024-02-29&index=75`
- `GET /api/evaluation?symbol=NVDA&session_date=2024-02-29&step=30`
- `POST /api/evidence/packages`
- `GET /api/evidence/packages/{package_id}`

The dashboard emphasizes what is happening, what changed, context, precedent, differences, historical aftermath, limitations, and unknowns. It intentionally does not resemble an order-entry brokerage screen.

## Evaluation and tests

Evaluation reports comparable-state counts, similarity strength, adjacent-snapshot match stability, weak matches, and insufficient-evidence cases. It intentionally does not optimize on trading profitability.

```bash
cd /home/ubuntu/Day-Trading
. .venv/bin/activate
python -m pytest -q

# Shared intelligence package
python -m pytest ../Neraium-1.0/shared/neraium-intelligence/tests -q

# Existing facilities product (use its locked environment)
cd /home/ubuntu/Neraium-1.0
PYTHONPATH=backend .venv/bin/python -m pytest tests -q
```

Tests cover canonical validation, CSV ingestion, feature arithmetic, synchronized context, prefix equivalence, future-price/volume mutation, behavioral-state generation, similarity transparency and temporal exclusion, outcome windows, deterministic Evidence Packages, replay chronology, API persistence, and retrieval evaluation.

## Current limitations

- The bundled dataset is synthetic and suitable only for functional demonstration.
- There is no exchange calendar dependency yet; V1 enforces regular weekday hours but does not model every holiday, early close, halt, or auction.
- Relative-volume history is sparse during the first stored sessions.
- Similarity weights/scales are transparent engineering defaults, not empirically calibrated.
- V1 has no news/catalyst, earnings, economic calendar, VIX, Treasury yield, options, order-flow, short-interest, or corporate-action adjustment feed.
- No live streaming, alerting, paper trading, brokerage execution, automatic trading, or financial-performance claims are included.
- The JSONL Evidence Package store and in-process API are prototype infrastructure, not multi-user production storage.

## Roadmap

The clean extension points are:

1. Add a real adjusted five-year minute dataset and an exchange calendar, then evaluate retrieval labels and weak matches with blinded human review.
2. Calibrate similarity weights/scales and comparable-state thresholds from retrieval quality—not profitability—while retaining component explanations.
3. Implement provider adapters and incremental live feature updates.
4. Add VIX, rates, options, order flow, earnings, economic-calendar, and news/catalyst context as separately evidenced dimensions.
5. Add configurable indexes/sectors, alerts, user trade history, trader-specific behavioral memory, and paper trading.

The best immediate next step is the first item: ingest a licensed, split-adjusted five-year minute history for the configured universe, model the official exchange calendar, and create a human-reviewed benchmark of genuinely comparable intraday states.
