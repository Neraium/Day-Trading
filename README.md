# Neraium Day Trading

Neraium Day Trading is an evidence-first behavioral-intelligence system for liquid US equities. It describes current intraday behavior, retrieves comparable states from completed historical sessions, and records what happened afterward. It does not emit trades, optimize for profit, or treat similarity as prediction.

The application supports both real historical minute data and a deterministic demo dataset. They are deliberately isolated. Synthetic data is always labeled **SYNTHETIC — NOT REAL MARKET HISTORY** and the store refuses to mix synthetic and real bars, providers, or adjustment modes within a symbol.

## Historical-data architecture

```text
Polygon REST / CSV / Parquet / future provider
                    │ pages + retry/rate-limit metadata
                    ▼
 canonical UTC minute bars ──► XNYS calendar + quality report
                    │
                    ▼
 symbol/year/month Parquet ◄── resumable checkpoint + coverage catalog
             │  DuckDB filtered reads
             ▼
 incremental causal features ◄── prior-session-only baselines and context
                    │
                    ▼
 existing behavioral memory, replay, outcomes, and Evidence Packages
```

Provider responses are converted at the adapter boundary. Downstream code only receives canonical bars. `HistoricalMinuteBarProvider`, `HistoricalBarsRequest`, and `ProviderPage` leave clean extension points for Alpaca, Databento, Interactive Brokers, and future providers without leaking their wire formats into features or replay.

The shared behavioral engine remains in `../Neraium-1.0/shared/neraium-intelligence`. This repository owns provider integration, market calendars, quality, storage, market features, and replay chronology.

## Setup

Prerequisites are Python 3.11+ and the sibling `/home/ubuntu/Neraium-1.0` repository.

```bash
cd /home/ubuntu/Day-Trading
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

The first real provider is Polygon (now branded Massive). The adapter uses the current Massive aggregate endpoint while preserving `polygon` as the stable stored provider identity. Credentials are read only from the environment:

```bash
export POLYGON_API_KEY='your-key-here'
# MASSIVE_API_KEY is also accepted
export POLYGON_REQUESTS_PER_MINUTE=5  # optional conservative default
neraium-trading providers
```

No credential is written to checkpoints, metadata, logs, or Parquet. Without a key, `providers` explains the missing variable and download commands return a concise setup error.

## Loading five years of real history

Use a data directory that does not contain a synthetic bootstrap. The starter universe includes SPY, QQQ, AAPL, MSFT, NVDA, AMD, AMZN, META, GOOGL, TSLA, IWM, DIA, SMH, XLK, XLY, and XLC through the configurable watchlist/context settings.

```bash
export NERAIUM_TRADING_DATA_DIR=/absolute/path/to/neraium-real-data
export POLYGON_API_KEY='your-key-here'

# Initial five-year, split-adjusted regular-session load
neraium-trading download-universe --provider polygon --start 2021-08-06 --end 2026-08-06 --adjusted

# One symbol
neraium-trading download NVDA --provider polygon --start 2021-08-06 --end 2026-08-06 --adjusted

# Refresh recent sessions through the latest completed official session
neraium-trading update --provider polygon --adjusted --refresh-sessions 5
```

Override the starter ingestion universe without code changes (the dashboard watchlist can be set separately with `NERAIUM_TRADING_WATCHLIST`):

```bash
export NERAIUM_TRADING_UNIVERSE='AAPL,MSFT,NVDA,AMD,AMZN,META,GOOGL,TSLA'
neraium-trading download-universe --symbols SPY,QQQ,AAPL,MSFT,NVDA --start 2021-08-06 --end 2026-08-06
```

Polygon/Massive REST aggregate access, historical depth, recency, exchange feed, and request limits depend on the account subscription. Current published individual-plan history is two years on Stocks Basic, five years on Stocks Starter, ten years on Developer, and all history on Advanced. The adapter requests up to 50,000 rows per page, follows `next_url`, honors HTTP 429, and retries transient errors with bounded exponential backoff. A key can be valid yet lack the plan entitlement for five years of minute aggregates; that is reported as an authentication/subscription error. The `adjusted=true` aggregate option is treated as split-adjusted—not as a fabricated dividend or total-return adjustment.

## Canonical minute-bar schema

| Column | Required | Meaning |
| --- | --- | --- |
| `symbol` | yes | Uppercase instrument identifier |
| `timestamp` | yes | Timezone-aware UTC instant at the start of the minute |
| `open`, `high`, `low`, `close` | yes | Positive OHLC values with consistent relationships |
| `volume` | yes | Non-negative minute volume |
| `vwap` | when available | Provider minute VWAP; feature VWAP is accumulated causally |
| `trade_count` | when available | Non-negative provider trade count |
| `source` | yes after conversion | Provider/import identity |
| `adjustment_status` | yes after conversion | `adjusted`, `unadjusted`, or `unknown` |
| `ingestion_timestamp` | yes after conversion | UTC ingestion instant |
| `data_kind` | yes after conversion | `real` or `synthetic` |

Naive imported timestamps require an explicit assumed timezone (default `America/New_York`). DST ambiguity and nonexistent local times are rejected rather than guessed.

## Official session handling

`exchange_calendars` supplies the XNYS schedule. Validation handles weekends, holidays, early closes, daylight-saving UTC changes, and the regular `[09:30, 16:00)` Eastern boundary. A Black Friday early close contains 210 bar-start minutes rather than 390. The close timestamp itself is not a minute-bar start.

Polygon may return premarket or after-hours aggregates. A regular-session request records their count in the quality report and deterministically excludes them; they are never silently treated as regular-session observations. The request/schema boundary retains `regular_session_only`, leaving an explicit path for a future extended-hours feature pipeline.

## Corporate actions and adjustment policy

Behavioral-memory comparisons default to `--adjusted` where the provider supports it so stock splits do not create false price/return discontinuities. Every bar carries explicit adjustment status. The store rejects differently adjusted data in an existing symbol partition and quality validation reports mixed status.

External files must declare their status if known:

```bash
neraium-trading import history/NVDA.csv --adjustment-status adjusted
neraium-trading import vendor/*.parquet --adjustment-status unadjusted
```

Use `unknown` only when provenance cannot establish adjustment. Neraium never invents factors. Splits can corrupt returns, rolling volatility, prior-session levels, and similarity if unadjusted history crosses an effective date. Cash dividends and other corporate actions are not assumed to be adjusted unless the source explicitly documents them; provider provenance must be retained when assessing those comparisons.

## Parquet layout, querying, and scale

Bars and features use Zstandard-compressed monthly partitions:

```text
data/
  bars/symbol=NVDA/year=2024/month=03/part-000.parquet
  features/symbol=NVDA/year=2024/month=03/part-000.parquet
  ingestion/checkpoints/*.json
  quality/reports/NVDA/*.json
  catalog.json
  metadata.json
```

Monthly files avoid thousands of tiny daily files while limiting incremental rewrites. DuckDB reads Parquet directly with symbol/month pruning and timestamp predicates; it does not create or administer a database server. Reads support one or many symbols, date ranges, and exact official sessions. Ten million canonical bars are ordinarily on the order of hundreds of MB to a few GB depending on optional columns; budget roughly 5–15 GB for bars, the wider feature dataset, memory samples, and working space. Actual compression depends heavily on symbols and provider precision.

## Incremental and resumable ingestion

Each request has a credential-free checkpoint containing provider, symbol, dates, adjustment mode, next cursor, completed page count, row counts, status, and last error. A page is upserted atomically before its next cursor is saved. If interruption occurs on either side of that boundary, symbol/timestamp deduplication makes resume safe. Re-running the same completed request is a no-op unless `--refresh` or `--no-resume` is used.

`catalog.json` records ingestion status and current coverage. Recent refreshes overlap several sessions so delayed corrections can replace the same canonical keys without redownloading five years.

```bash
neraium-trading coverage
neraium-trading coverage NVDA SPY
neraium-trading download NVDA --start 2024-01-01 --end 2024-12-31 --refresh
```

Feature updates start at the earliest changed session. Earlier feature rows are reduced to compact causal state (same-minute cumulative-volume sums/counts plus the last completed session), so updates do not load or recompute five years. Initial/full builds stream one calendar month at a time and stream memory samples into Parquet. A full rebuild is an intentional command:

```bash
neraium-trading rebuild-features --start 2026-08-01
neraium-trading rebuild-features --full
```

## Data quality

Validation detects and preserves reports for:

- duplicate and out-of-order timestamps;
- invalid OHLC, non-positive prices, and negative volume;
- missing XNYS sessions and missing expected minute intervals;
- bars outside the requested official session;
- suspicious price discontinuities that can indicate split/adjustment problems;
- timezone ambiguity; and
- mixed adjustment status.

Malformed, ambiguous, outside-session canonical input and identity mixing are rejected. Identical provider duplicates are collapsed by key and out-of-order input is stably sorted; both deterministic transformations and their counts are recorded. Missing intervals/sessions and large discontinuities are retained as limitations rather than filled or adjusted. Thus historical evidence can be reported as limited instead of implying complete history.

```bash
neraium-trading validate --symbol NVDA --start 2024-01-01 --end 2024-12-31
```

## External CSV/Parquet import

Files use the canonical columns above. If `symbol` is absent, the filename prefix before `_` is used.

```bash
neraium-trading import history/NVDA.csv history/SPY.parquet --adjustment-status adjusted
neraium-trading import history/*.csv --assumed-timezone America/New_York --adjustment-status unknown
```

Imports are incremental, idempotent by `(symbol, timestamp)`, quality checked, and followed by an incremental feature refresh. Do not combine vendors for the same stored symbol without using a separately curated data directory.

## Causal features and chronology guarantee

At timestamp T, features use only observations available at or before T:

- provider minute VWAP is volume-accumulated through T, with typical price as a documented fallback;
- rolling returns, volume, volatility, persistence, and opening range are backward-looking;
- previous-session high/low/close comes from a completed earlier session;
- relative volume compares cumulative volume with prior sessions at the same minute;
- SPY, QQQ, and sector context are synchronized at T; and
- time-of-day uses the official session minute.

Incremental relative-volume statistics take only stored feature rows before the first rebuilt timestamp. The memory repository can physically contain later history, but both the market repository and shared similarity engine enforce `candidate.observed_at < replay_as_of` and exclude the replay session. Fixed engineering scales are not fit on future data. Historical outcomes are read only for already completed historical matches and are never similarity inputs. Automated tests keep April memory present, mutate it, and verify a March replay is identical.

Five years remains chronological behavioral memory—recent behavior, older behavior, comparable conditions, and observed states remain separate observations. It is not reduced to one five-year average.

## Retrieval-discrimination evaluation

The evaluator measures whether the unchanged production retrieval engine separates close historical analogs from ordinary eligible history. At each sampled replay state it records the production top-18 neighborhood, compares it with a deterministic hash-sampled baseline of 18 records from the exact same eligible universe, and summarizes the full eligible similarity distribution. The report includes mean/strongest similarity, absolute and relative mean lift, percentile ranks, candidate-pool size, and consecutive-neighborhood Jaccard stability.

Historical outcome discrimination uses a separate control; the original random baseline above remains unchanged and is used only for similarity lift and percentile diagnostics. After production retrieval is finalized, each retrieved state is paired deterministically with a non-retrieved eligible state from the same symbol and minute since open. If no unused exact-minute control exists, matching widens in fixed steps to +/-5, +/-10, and then +/-15 minutes. Controls remain strictly before the replay session and must preserve every official fixed-horizon opportunity available to the retrieved state. Reports include the matching method, tolerance, candidate-pool size, and unmatched count.

For each historical 5m, 15m, 30m, 60m, and remainder-of-session horizon, return statistics use only pairs where both required endpoints exist. The report separately shows retrieved/control availability, paired and excluded counts with reasons, return mean/median/quartiles/positive frequency, path-complete MFE/MAE, and retrieved-minus-control differences. Missing interior bars do not invalidate an endpoint return; they reduce reported path coverage and remove that pair only from path-dependent excursion statistics. A remainder-of-session return likewise remains valid when the final official regular-session observation exists. Outcomes never participate in production candidate eligibility, similarity scoring, ranking, or either baseline's selection, and they are not used to tune the model.

```bash
neraium-trading evaluate NVDA 2026-08-07 --step 5
neraium-trading evaluate NVDA 2026-08-07 --step 15
neraium-trading evaluate NVDA 2026-08-07 --step 30
```

The seed is fixed and reported, so repeated runs over identical data are reproducible. Both retrieved and random records must be same-symbol production-eligible states strictly before the replay session; an invalid candidate universe stops evaluation rather than allowing leakage. These diagnostics are explicitly non-predictive: historical returns are described only as an evaluation target, never as a forecast, profit claim, trade signal, or optimization objective. They do not tune similarity weights or thresholds.

## Synthetic mode and application

Synthetic mode remains deterministic for demos and CI:

```bash
neraium-trading --data-dir /tmp/neraium-demo bootstrap --force --sessions 42
neraium-trading --data-dir /tmp/neraium-demo serve
```

For real data:

```bash
export NERAIUM_TRADING_DATA_DIR=/absolute/path/to/neraium-real-data
neraium-trading serve
```

Open <http://127.0.0.1:8000>; API documentation is at <http://127.0.0.1:8000/docs>. Replay, Evidence Packages, and the behavioral dashboard retain their existing contracts.

## Tests

```bash
cd /home/ubuntu/Day-Trading
. .venv/bin/activate
python -m pytest -q
python -m pytest ../Neraium-1.0/shared/neraium-intelligence/tests -q

cd /home/ubuntu/Neraium-1.0
PYTHONPATH=backend .venv/bin/python -m pytest tests -q
```

Offline fixtures cover Polygon pagination/retries, duplicate responses, credential errors, interruption/resume, idempotent refresh, adjustment identity, early closes, holidays, DST, malformed bars, missing intervals, and replay chronology. Tests never require network access or credentials.

## Troubleshooting

- `POLYGON_API_KEY` missing: export it in the shell running the CLI; never place it in repository files.
- HTTP 401/403: the key may be invalid or the plan may not entitle historical minute aggregates for the requested depth.
- HTTP 429: lower `POLYGON_REQUESTS_PER_MINUTE`; the bounded retry policy honors numeric `Retry-After`.
- synthetic/real or adjustment mix rejected: choose a fresh `--data-dir`, or intentionally recreate a disposable demo with `bootstrap --force`.
- limited quality: inspect the JSON path printed by download/validate; do not rebuild evidence as if missing sessions were complete.
- interrupted download: rerun the identical command. Changing dates or adjustment mode creates a distinct checkpoint.
- incomplete latest day: use `update`; it stops at the latest completed XNYS session rather than ingesting an active session as complete.

Out of scope remains automated trading, brokerage execution, options, Level 2/ticks, news sentiment, deep learning, opaque embeddings, similarity-weight optimization, and profit optimization.
