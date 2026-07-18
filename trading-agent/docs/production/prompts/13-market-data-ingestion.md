# Prompt 13 — Market Data Ingestion

> **This is a PROMPT for a future consumer agent.**
> The agent reads this file to produce a production spec. It does NOT implement code.
> The output spec must be written to:
> `trading-agent/docs/production/specs/13-market-data-ingestion.md`
>
> Before doing anything, the consuming agent MUST read:
> - `trading-agent/docs/production/01-shared-context-pack.md` IN FULL
> - Upstream spec: `trading-agent/docs/production/specs/10-system-architecture.md`
> - Upstream spec: `trading-agent/docs/production/specs/12-strategy-runtime-framework.md`

---

## 1. Role & Mission

You are speccing the **Market Data Ingestion** component for a production Hyperliquid trading
system (described in the shared context pack). Your sole deliverable is ONE spec file:
`trading-agent/docs/production/specs/13-market-data-ingestion.md`.

This component sits at the very front of the trading lifecycle:

```
HL Exchange → [Prompt 13: WebSocket / REST ingest + normalize] → IF-MARKETDATA-EVENT
           → [Prompt 12: Strategy] → signal
           → [Prompt 17: Telemetry pipeline] → BQ
```

You own two interface contracts:

- **`IF-MARKETDATA-EVENT`** (sole owner) — the normalized event schema that strategies and
  observability consume.
- **`IF-TELEMETRY-EVENT`** (co-owner with prompt 17) — the existing NDJSON telemetry pipeline
  mapping 12 EventTypes to 7 BQ tables. Prompt 13 defines the ingest-side (what gets emitted
  and how it reaches GCS/BQ). Prompt 17 defines the observability-side (what to monitor and
  alert on). Both must be consistent. Flag any conflict to `@paul` in Section 8.

You do NOT own strategy logic, signal schemas, execution, risk gates, or dashboards. See
the non-goals in Section 4.

---

## 2. Required Reading

The consuming agent must read all of the following before filling the spec skeleton:

1. `trading-agent/docs/production/01-shared-context-pack.md` — locked decisions, contract
   registry, naming conventions, risk envelope, glossary. **This file wins on all conflicts.**
2. `trading-agent/docs/production/specs/10-system-architecture.md` — compute substrate
   decision (Cloud Run vs CE MIG), component map, worker identity scheme, and the latency
   budget that this component must fit within.
3. `trading-agent/docs/production/specs/12-strategy-runtime-framework.md` — the
   `IF-STRATEGY-API` and `IF-SIGNAL-SCHEMA` contracts; the worker model (one process per
   strategy×symbol×env); what the strategy's `on_market_event()` method signature expects as
   input; and how many concurrent workers (= number of WS connections to budget for).

**Skim for grounding only (no need to read fully):**

- `trading-agent/src/telemetry/events.py` — the 12 EventTypes and the `TelemetryEvent`
  base dataclass. These are already production-running; your spec must extend them, not
  replace them.
- `trading-agent/src/telemetry/collector.py` — the `TelemetryCollector` class, per-table
  buffer sizes (`ticks=1000`, everything else=1), GCS blob path pattern, BQ load-job pattern,
  and `NullCollector` no-op.
- `trading-agent/src/telemetry/setup_bq.py` — the full BQ schema for all 7 tables with
  exact field names, types, partitioning, and clustering. This is the authoritative schema.
  Note where the live `trades` table is stale vs this file (it is missing `trade_id` and the
  MFE/MAE columns added in the enrichment work — your spec must reconcile this).
- `trading-agent/src/backtesting/candle_fetcher.py` — the existing `CandleFetcher`: daily
  chunking strategy, disk cache at `~/.cache/hyperliquid-backtest/`, 24h TTL, dedup, retry
  with exponential backoff on 429s. Your spec should reuse this contract for historical fetch.
- `trading-agent/src/utils/hl_meta.py` — `make_info()` / `make_exchange()` with sanitized
  `spotMeta` (drops universe entries with out-of-range token indices). All HL SDK construction
  MUST go through these helpers to avoid the `IndexError` bug on `spotMeta` responses.

---

## 3. Locked Decisions

Honor all of context pack §2. The locally binding constraints for this component are:

| # | Locked decision |
|---|----------------|
| L1 | **Compute substrate is resolved by prompt 10.** Do not decide it here. Your spec must state a _conditional_: "if substrate = Cloud Run always-on, then … ; if substrate = CE MIG, then …" and fill both branches. |
| L2 | **Per-worker WebSocket** is the default topology (see Open Questions §5 Q1). Spec must explicitly note the cost tradeoff at 10 concurrent workers. |
| L3 | **In-process message delivery** (WS callback → strategy `on_market_event()`) is the default for pilot. Spec must note the Pub/Sub upgrade path (see Q2). |
| L4 | **Telemetry never crashes the bot.** All telemetry emit/flush calls are wrapped; errors are caught and logged at DEBUG. `NullCollector` is the zero-cost no-op when `--telemetry` not passed. |
| L5 | **HL SDK construction MUST use `hl_meta.make_info()`.** Never call `Info()` or `Exchange()` directly — the spotMeta sanitizer is required. |
| L6 | **BQ dataset name: `hlq_telemetry` (canonical per context pack §5, renaming the existing `trading_telemetry`).** Migration plan for the rename must be addressed (can be deferred, but must be stated). |
| L7 | **GCS path pattern is locked:** `gs://{bucket}/telemetry/{table}/{symbol}/{date}/{session_id}_{seq:06d}.ndjson`. Do not change this pattern. |
| L8 | **Candle fetch hard cap:** HL `candleSnapshot` returns ≤ ~5000 candles per response (~3.5d at 1m). Never request more in a single call; chunk by day (existing pattern). |
| L9 | **BQ `ticks` table is the gold source for long-window analysis** (15M rows, full bot history). Per-minute MIN/MAX aggregation via SQL is the required pattern for assembling >3.5d windows. |
| L10 | **Python 3.11, UV workspace monorepo**, package `hyperliquid-trading-bot`. |

---

## 4. Scope & Non-Goals

**This prompt owns:**

- WebSocket connection lifecycle (connect, subscribe, heartbeat, reconnect, gap detection,
  dedup) for live market data from Hyperliquid.
- Normalization of raw HL WS messages into `IF-MARKETDATA-EVENT` objects (ticks, candles,
  DC events).
- Data quality gates: staleness detection, out-of-order rejection, clock skew tolerance.
- Historical candle fetch and warmup (backfill on worker start).
- Telemetry ingest pipeline (the emit side): what gets written, when, buffering strategy,
  GCS upload, BQ load job submission, local fallback.
- BQ schema reconciliation for the stale `trades` table.
- Latency budget from HL wire → strategy `on_market_event()` call.
- Ordering guarantees within a single symbol's event stream.

**This prompt explicitly does NOT own (non-goals):**

- Strategy logic, DC detection algorithm, signal generation — owned by prompt 12. This
  component delivers _raw + normalized market data_ to the strategy; the strategy decides
  what to do with it.
- Metrics design, SLOs, alerting rules, alert thresholds — owned by prompt 17. This component
  emits telemetry events; prompt 17 decides what to measure and alert on from them. Exception:
  the _schema_ of `IF-TELEMETRY-EVENT` is co-owned.
- Dashboard layout or P&L reporting — owned by prompt 18.
- Order execution, fill reconciliation — owned by prompt 14.
- Risk gate logic — owned by prompt 16. This component may _signal degraded data quality_ to
  gate 16 (via a status flag or event), but it does not enforce the gate itself.
- GCP resource provisioning, Terraform, IAM — owned by prompts 11 and 15.
- CI/CD, deployment artifacts — owned by prompt 19.

---

## 5. Open Questions & Defaults

For each question, use the default unless you have a clear reason to deviate based on the
upstream specs you've read. Anything that truly requires Paul's input must be flagged
`@paul` — do NOT silently guess.

| # | Question | Default | Flag? |
|---|----------|---------|-------|
| Q1 | **Per-worker WS vs shared ingest process?** One WS connection per strategy worker vs one ingest process multiplexing data to all workers. | **Per-worker WS** — isolation wins at pilot scale (≤10 workers). Note cost at 10 workers. | Only flag if prompt 10 substrate forces a different model. |
| Q2 | **In-process vs message bus?** Should the WS callback deliver events in-process (direct method call) or via an async queue / Pub/Sub? | **In-process for pilot** (direct asyncio queue within the worker process). Document upgrade path: swap the queue adapter to Pub/Sub when going multi-machine or multi-process. | Flag `@paul` if prompt 12 worker model implies multi-process per symbol. |
| Q3 | **WS subscription granularity?** Subscribe to `allMids` (all symbols, one feed) vs per-symbol `trades` / `bookUpdates`? | **Per-symbol `trades` feed** for the symbols the worker cares about. `allMids` if the worker needs mid prices for symbols it is not actively trading. State the exact subscription messages used. | — |
| Q4 | **Candle interval for warmup?** What candle resolution feeds the DC detector warmup on worker start? | **1m candles** for warmup (matches existing `CandleFetcher` default). Warmup window = enough candles to seed the longest DC threshold's rolling window (spec must state the formula: `warmup_candles ≥ dc_lookback_periods`). | — |
| Q5 | **Staleness threshold (no data → degrade)?** After how many seconds of silence does the worker degrade signal quality and notify gate 16? | **30 seconds** for price staleness; **120 seconds** for "assume WS dead, force reconnect". | Flag `@paul` if HL exchange has known silent periods (e.g. thin markets on HYPE). |
| Q6 | **Clock skew tolerance?** HL timestamps vs local `time.time()` — how much skew is acceptable before flagging? | **500 ms** max acceptable skew. Log a WARNING at >200ms, CRITICAL at >500ms, emit a `RECONNECT`-type telemetry event at >500ms. | — |
| Q7 | **BQ `trades` table schema drift — reconcile how?** The live table is missing `trade_id`, `dc_event_type`, `dc_start_price`, `dc_end_price`, `dc_duration_s`, `dc_threshold`, `max_favorable_excursion_pct`, `max_adverse_excursion_pct`, `trade_duration_s` (9 columns added in enrichment work, per project memory). | Spec a **non-destructive `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`** migration (BQ supports this). `setup_bq.py` already has `exists_ok=True`; add a `migrate_schema()` function that adds missing columns. Never use `--recreate` in production. | Flag `@paul` before running migration on live BQ dataset. |
| Q8 | **Dataset rename `trading_telemetry` → `hlq_telemetry`?** Context pack §5 mandates `hlq_telemetry` but the existing running code uses `trading_telemetry`. | **Defer** the rename to a migration runbook step. All new spec references use `hlq_telemetry`; the migration runbook must: (1) create `hlq_telemetry` dataset, (2) copy tables, (3) update all env vars `TELEMETRY_BQ_DATASET=hlq_telemetry`, (4) retire `trading_telemetry`. Flag as a breaking change. | Flag `@paul` — confirm timing before the next bot deploy. |
| Q9 | **DC event detection: in ingest or in strategy?** The existing code does DC detection inside the strategy/bridge. Should the ingest layer emit raw DC events as `IF-MARKETDATA-EVENT` entries, or leave DC detection entirely to the strategy? | **Leave DC detection in the strategy** (consistent with existing architecture). The ingest layer emits `TICK` and `CANDLE` events only. DC events are emitted by the strategy into the telemetry pipeline via `IF-TELEMETRY-EVENT`. Document this explicitly so prompt 12 doesn't re-decide. | Flag if prompt 12 says otherwise. |
| Q10 | **Multiple symbols per worker?** Can one worker process handle > 1 symbol, or strictly one symbol per worker? | Consume from prompt 12's worker model. Default assumption: **one symbol per worker** (consistent with existing `TelemetryCollector` constructor taking a single `symbol`). Multi-symbol per worker requires changes to the collector. | — |

---

## 6. Spec Skeleton to Fill

The consumer agent MUST produce a spec that contains ALL of the following headings, filled
completely. Placeholders like `[TBD — see Q1]` are only acceptable where the answer depends
on an upstream spec that does not yet exist; in that case, provide both branches
(if/else on substrate or worker model).

---

### 6.1 Component Overview

- One-paragraph description of what this component does and where it sits in the lifecycle.
- ASCII diagram showing: HL WS feed → Ingest Worker → `IF-MARKETDATA-EVENT` → Strategy worker.
  Also show the telemetry side path: Ingest Worker → `TelemetryCollector` → GCS → BQ load job.
- Relationship to prompt 10's compute substrate decision (conditional on substrate).
- Relationship to prompt 12's worker model (one ingest per worker, or shared).

---

### 6.2 WebSocket Connection Management

Fill this section with exact decisions for all of the following. Do not leave gaps.

**6.2.1 Subscription model**

- Exact HL WS subscription message format for: (a) per-symbol live trades feed, (b) mid-price
  feed (`allMids`) if needed, (c) any additional feeds the DC strategies need.
- Reference the HL WS API: mainnet `wss://api.hyperliquid.xyz/ws`, testnet
  `wss://api.hyperliquid-testnet.xyz/ws`. Connection must be testnet-aware (env-controlled).
- Multi-symbol per connection (if Q10 allows): subscription management for adding/removing
  symbols at runtime without tearing down the connection.

**6.2.2 Heartbeat and keep-alive**

- HL WS ping/pong protocol (HL sends a `{"method":"ping"}` every 15s and expects a `pong` or
  the server closes the connection). Spec the exact response and timeout handling.
- Local heartbeat timer: if no message received for `staleness_threshold` seconds (default 30s
  from Q5), treat as stale. Action: emit staleness event to gate 16, attempt reconnect.

**6.2.3 Reconnect with exponential backoff**

- Reconnect trigger conditions: (a) socket close (any code), (b) staleness timeout, (c)
  sequence gap (see 6.2.4), (d) explicit kill-switch halt signal from gate 16.
- Backoff schedule: initial=1s, max=60s, multiplier=2, jitter=±25%. Cap at 5 consecutive
  attempts before emitting a CRITICAL log and notifying gate 16 to halt the worker.
- State preservation on reconnect: the worker must NOT lose its current position awareness
  across a WS drop. Position state lives in the strategy layer (prompt 12); the ingest layer
  must resume feeding events after reconnect without resetting any strategy state.
- Post-reconnect warmup: re-fetch the last N candles to patch the gap (see 6.4 for candle
  fetch pattern). Emit `RECONNECT` telemetry event before resuming normal event delivery.

**6.2.4 Sequence-gap detection and dedup**

- HL WS messages for the `trades` subscription include a sequence-like ordering within the
  websocket frame. Spec how the worker detects a gap (missed messages between reconnects).
- Gap detection strategy: compare the `time` field of the first post-reconnect message to the
  `time` field of the last pre-disconnect message. If gap > `staleness_threshold`, backfill
  candles for the gap window.
- Dedup: same-timestamp, same-price ticks from overlapping REST/WS during warmup must be
  deduplicated (existing `CandleFetcher._deduplicate()` pattern, applied to live tick stream
  as well). Use `(timestamp_ms, symbol, price)` as dedup key. Ring-buffer of last 200 seen
  keys is sufficient.

---

### 6.3 Normalization — `IF-MARKETDATA-EVENT`

This section defines the `IF-MARKETDATA-EVENT` contract. The consuming agent must complete
the full field table and then register it in context pack §6.

**6.3.1 Event types produced by this layer**

| Event subtype | Source | Cadence | Description |
|---------------|--------|---------|-------------|
| `TICK` | HL WS `trades` subscription | ~10/sec per active symbol | Last-trade price update |
| `CANDLE_CLOSE` | Derived from tick stream (1m boundary) | 1/minute | Closed 1m candle assembled from ticks |
| `WARMUP_CANDLE` | REST `candleSnapshot` during warmup | Batch on startup | Historical candle for strategy seeding |
| (others if needed per upstream specs) | — | — | — |

Note: DC events are NOT emitted by this layer. See Q9.

**6.3.2 `IF-MARKETDATA-EVENT` schema (the consumer agent fills every field)**

```python
@dataclass
class MarketDataEvent:
    # --- Identity ---
    event_subtype: str          # "TICK" | "CANDLE_CLOSE" | "WARMUP_CANDLE"
    symbol: str                 # e.g. "HYPE", "SOL" — HL coin name, no "-PERP" suffix
    worker_id: str              # worker/<strategy>/<symbol>/<env> per context pack §5

    # --- Timing ---
    exchange_ts_ms: int         # [FILL: exact HL field name providing this timestamp]
    local_ts_ns: int            # local monotonic clock at receive time (nanoseconds)
    latency_ms: float           # local_ts_ms - exchange_ts_ms (signed; negative = clock skew)

    # --- Price data (all prices in USD, tick size per symbol metadata) ---
    price: float                # last trade price (TICK) or close price (CANDLE_*)
    # For candle events only (None for TICK):
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: float | None        # base asset volume for the interval
    num_trades: int | None      # number of trades in the candle (HL field "n")

    # --- Symbol metadata (resolved once at startup via hl_meta) ---
    tick_size: float            # minimum price increment for the symbol
    lot_size: float             # minimum trade size
    max_leverage: int           # exchange-reported max leverage

    # --- Data quality ---
    is_warmup: bool             # True for WARMUP_CANDLE events (strategy should not trade)
    sequence_gap: bool          # True if a gap was detected before this event
```

**Consumer agent: complete the schema.** Fill in the exact HL API field names. Add any
fields that prompt 12's `IF-STRATEGY-API` requires (check the upstream spec). Remove fields
that are not available from HL's WS API. Add a `candle_interval` field if multiple intervals
are supported. Add `side` (buy/sell) if the strategy needs trade direction.

**6.3.3 Symbol metadata resolution**

- On worker startup, call `hl_meta.make_info()` (mandatory per L5) and cache the `sz_decimals`,
  tick size, and lot size for the worker's symbol.
- Refresh metadata at reconnect (exchange parameters can change after contract updates).
- Populate `tick_size`, `lot_size`, `max_leverage` in every `MarketDataEvent`.
- Spec the exact HL API call that returns per-symbol contract metadata
  (`info.meta()` returns `{"universe": [...]}` with `szDecimals` and `maxLeverage`).

**6.3.4 Timestamp handling**

- HL WS `trades` messages carry a `time` field in milliseconds (exchange time).
- Spec the exact clock discipline: record `local_ts_ns = time.monotonic_ns()` at message
  receipt (before deserialization), compute `latency_ms = (local_ts_ns/1e6) - exchange_ts_ms`.
- Skew handling: per Q6, log WARNING at >200ms, CRITICAL at >500ms, emit telemetry event.
- Ordering guarantee: within a single WS connection, HL sends messages in exchange-timestamp
  order. Spec states: the ingest layer preserves this order; no reordering is performed.
  Out-of-order detection: if `exchange_ts_ms < last_seen_ts_ms`, log WARNING, drop the event
  (do not deliver to strategy). The `last_seen_ts_ms` resets on each reconnect.

---

### 6.4 Data Quality Gates

**6.4.1 Staleness detection**

- Maintain a `last_message_wall_clock` timestamp updated on every WS message receipt.
- Every `stale_check_interval_s` (default: 5s) a background coroutine checks the age.
- At age ≥ `stale_warn_s` (default: 15s): log WARNING, set `data_quality = DEGRADED`.
- At age ≥ `stale_halt_s` (default: 30s): log CRITICAL, set `data_quality = STALE`,
  emit a `DEGRADED_DATA` status event to risk gate 16 (prompt 16 decides whether to halt).
- At age ≥ `reconnect_force_s` (default: 120s): force reconnect regardless of WS status.

**6.4.2 Data quality status enum**

```python
class DataQuality(Enum):
    GOOD    = "good"      # normal operation
    DEGRADED = "degraded" # warning threshold crossed; strategy continues
    STALE    = "stale"    # halt threshold crossed; gate 16 notified
    FAILED   = "failed"   # reconnect exhausted; worker should be killed
```

Emit this status in every `MarketDataEvent` so strategies can act on it. Gate 16 (prompt 16)
owns the halt decision; this layer only reports quality.

**6.4.3 Out-of-order and bad data handling**

- Out-of-order price (timestamp regression): drop + log WARNING. Do not deliver to strategy.
- Price sanity check: if `abs(price - last_price) / last_price > 0.10` (10% single-tick move),
  log WARNING and flag `sequence_gap=True` on the event. Do NOT drop — large fast moves are
  real on crypto. The strategy must handle them.
- NaN / null price: drop + log ERROR. Count toward `bad_tick_count` telemetry metric.
- Missing symbol in metadata: log ERROR, halt subscription for that symbol, notify gate 16.

**6.4.4 Fail-closed principle**

If the ingest worker cannot establish a WS connection after max retries, it must:
1. Log CRITICAL with full context.
2. Emit a `SESSION_END` telemetry event with `reason=failed`.
3. Exit with non-zero status so the compute substrate (Cloud Run / CE MIG) can restart it.
It must NOT silently sit idle delivering no events. Fail loudly so the infrastructure layer
(prompt 10/11) can detect and restart it.

---

### 6.5 Historical / Backfill Candles

**6.5.1 Worker warmup sequence**

On every worker start (including after a crash or deploy), the ingest layer must seed the
strategy with enough historical candles before delivering live events:

```
Warmup sequence:
1. Resolve symbol metadata (hl_meta.make_info).
2. Compute warmup_candles = max(dc_lookback_periods for all configured thresholds) + buffer.
   Conservative default: 500 candles at 1m = ~8h of history.
3. Fetch warmup candles via CandleFetcher (disk cache, daily chunks, 24h TTL).
4. Deliver warmup candles to strategy as WARMUP_CANDLE events (is_warmup=True).
5. Open WS connection and begin live subscription.
6. Gap-stitch: if gap between last warmup candle and first live tick > 0, backfill with REST.
7. Set is_warmup=False. Strategy may now generate signals.
```

**6.5.2 CandleFetcher constraints and the 5000-candle cap**

- The HL `candleSnapshot` endpoint is **hard-capped at ~5000 candles per response** (~3.5 days
  at 1m resolution). This is NOT a configurable limit — it is enforced by the exchange.
- Mitigation: the existing `CandleFetcher` fetches in 1-day chunks. Never request more than
  1 day per REST call. The spec must document this constraint explicitly so implementers do
  not assume longer single-call fetches are possible.
- For windows > 3.5 days: use the BQ `ticks` table (gold source, 15M rows). Query pattern:

```sql
-- Bucket per-minute MIN/MAX from ticks for longer windows
SELECT
  TIMESTAMP_TRUNC(TIMESTAMP_SECONDS(CAST(timestamp AS INT64)), MINUTE) AS candle_ts,
  symbol,
  MIN(price) AS low,
  MAX(price) AS high,
  -- BQ doesn't have FIRST/LAST natively; use ARRAY_AGG with ORDER BY
  ARRAY_AGG(price ORDER BY timestamp LIMIT 1)[OFFSET(0)] AS open,
  ARRAY_AGG(price ORDER BY timestamp DESC LIMIT 1)[OFFSET(0)] AS close,
  COUNT(*) AS num_ticks
FROM `{project}.hlq_telemetry.ticks`
WHERE symbol = @symbol
  AND timestamp >= UNIX_SECONDS(@start_ts)
  AND timestamp < UNIX_SECONDS(@end_ts)
GROUP BY 1, 2
ORDER BY 1
```

- Document this as the `HistoricalCandleService.fetch_long_window()` method interface
  (separate from `CandleFetcher`). Spec must define: input params, return type (same candle
  dict format as `CandleFetcher.fetch()`), and which auth pattern to use (ADC).

**6.5.3 Disk cache**

- Cache location: `~/.cache/hyperliquid-backtest/{symbol}_{interval}_{days}d.json`
  (existing `CandleFetcher` pattern — keep unchanged for compatibility).
- TTL: 24h for intervals < 1h. For 1h+ intervals: 4h TTL (less churn).
- Cache invalidation: `force_refresh=True` param for when the strategy needs fresh data
  (e.g. post-crash warmup on the same calendar day).

---

### 6.6 Telemetry Ingest Pipeline (`IF-TELEMETRY-EVENT`)

This section defines the ingest side of `IF-TELEMETRY-EVENT`. Prompt 17 defines the
observability side. The two sides must be consistent; flag any conflict to `@paul`.

**6.6.1 The 12 EventTypes → 7 BQ tables mapping (authoritative)**

The consumer agent must reproduce this table in the spec, confirming it matches
`trading-agent/src/telemetry/collector.py`:

| EventType | BQ table | Buffer size | Notes |
|-----------|----------|-------------|-------|
| `TICK` | `ticks` | 1000 | High-volume; batch flush reduces GCS write ops |
| `TICK_SNAPSHOT` | `ticks` | 1000 | Snapshot tick (same table) |
| `DC_EVENT` | `dc_events` | 1 | Flush immediately — low-frequency, time-sensitive |
| `MOMENTUM_UPDATE` | `dc_events` | 1 | Flush immediately |
| `SIGNAL` | `signals` | 1 | Flush immediately |
| `TRADE_ENTRY` | `trades` | 1 | Flush immediately |
| `TRADE_EXIT` | `trades` | 1 | Flush immediately |
| `FILL` | `fills` | 1 | Flush immediately |
| `SESSION_START` | `sessions` | 1 | Flush immediately |
| `SESSION_END` | `sessions` | 1 | Flush immediately |
| `RECONNECT` | `sessions` | 1 | Flush immediately |
| `ACCOUNT_SNAPSHOT` | `account_snapshots` | 1 | Flush immediately |

**6.6.2 GCS blob path (locked — do not change)**

```
gs://{TELEMETRY_GCS_BUCKET}/telemetry/{table}/{symbol}/{date}/{session_id}_{seq:06d}.ndjson
```

- `date` = `YYYY-MM-DD` in UTC.
- `seq` is per-table, monotonically increasing per session.
- Each flush creates a NEW blob (no append). BQ can load each independently.
- Local fallback: `~/.cache/hyperliquid-telemetry/{table}/{symbol}/{date}/{session_id}.ndjson`
  (append mode when GCS is unavailable).

**6.6.3 BQ load job pattern**

- Fire-and-forget: submit `bq.load_table_from_uri()` after each GCS write. Do NOT call
  `.result()` — this would block the event loop.
- Source format: `NEWLINE_DELIMITED_JSON`. Write disposition: `WRITE_APPEND`.
- `ignore_unknown_values=True` — extra fields in NDJSON are silently dropped. This is
  intentional: it allows schema evolution without crashing live bots.
- BQ job failure is non-fatal: data is safe in GCS. Spec a `make load-telemetry` Makefile
  target (already exists) that bulk-loads any GCS files that didn't auto-load.

**6.6.4 BQ `trades` table schema reconciliation**

The live BQ `trades` table is stale: it was created before the telemetry enrichment work
(March 2026) and is missing 9 columns compared to `setup_bq.py`. The consumer agent must
spec a migration:

Columns present in `setup_bq.py` but MISSING from the live table:
- `trade_id` (STRING) — UUID linking `TRADE_ENTRY` ↔ `TRADE_EXIT`
- `dc_event_type` (STRING)
- `dc_start_price` (FLOAT64)
- `dc_end_price` (FLOAT64)
- `dc_duration_s` (FLOAT64)
- `dc_threshold` (FLOAT64)
- `max_favorable_excursion_pct` (FLOAT64) — MFE
- `max_adverse_excursion_pct` (FLOAT64) — MAE
- `trade_duration_s` (FLOAT64)

Migration spec:
1. Implement `migrate_schema()` in `setup_bq.py` using `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`
   (BQ DDL; supported without data loss).
2. Run as part of the deployment runbook for any environment where the live table exists.
3. Flag to `@paul` before running on the production `derivatives-417104` dataset.
4. Add to `make setup-telemetry-bq` Makefile target so it is idempotent on re-run.

**6.6.5 `NullCollector` and telemetry opt-in**

- When `--telemetry` flag is NOT passed to the worker, use `NullCollector` (zero overhead).
- When `--telemetry` is passed, instantiate `TelemetryCollector` with the symbol and
  `bridge_type` (e.g. `"dc_adaptive"`).
- The `TelemetryCollector` constructor reads `TELEMETRY_GCS_BUCKET`, `TELEMETRY_GCS_PREFIX`,
  `GCP_PROJECT_ID`, `TELEMETRY_BQ_DATASET` from env. Pass `gcs_bucket=""` to force local-only.

---

### 6.7 Latency Budget and Ordering Guarantees

**6.7.1 Latency budget**

The consumer agent must fill this table with values consistent with the compute substrate
latency budget from prompt 10's spec. The ingest component owns the first two rows.

| Stage | Budget | Measured how |
|-------|--------|-------------|
| HL exchange → WS message received | [from prompt 10] | `latency_ms` in `MarketDataEvent` |
| WS message → `IF-MARKETDATA-EVENT` constructed | ≤ 2 ms | local monotonic clock diff |
| `IF-MARKETDATA-EVENT` → strategy `on_market_event()` called | ≤ 1 ms (in-process queue) | asyncio task schedule time |
| Strategy `on_market_event()` → signal generated | [prompt 12 owns] | — |
| **Total ingest-to-strategy** | **≤ 3 ms** | sum of above |

If Pub/Sub is used (upgrade path from Q2): add ~5-20ms for serialization + topic publish +
subscribe latency. Document this tradeoff explicitly.

**6.7.2 Ordering guarantees**

- Within a single WS connection: HL sends messages in exchange-timestamp order. The ingest
  layer preserves this order. No reordering.
- Across reconnects: the first event after reconnect may represent a time gap (sequence_gap=True).
  The strategy must handle this gracefully (existing DC detector already handles gaps via
  warmup candle replay).
- Across multiple symbols (if Q10 allows multi-symbol worker): events from different symbols
  are interleaved in arrival order, not exchange-timestamp order. Strategies that need
  cross-symbol correlation must handle this. Single-symbol workers have no ordering issue.
- Telemetry events: emitted in the same asyncio loop as market events. No cross-event
  ordering guarantee between different `EventType`s, but within a single symbol, telemetry
  events are emitted in the order the strategy emits them.

---

### 6.8 Configuration Reference

The consumer agent must produce a complete configuration table. These are the env vars and
constructor parameters for the ingest layer. Follow context pack §5 naming (`HLQ_` prefix
for new vars; keep existing `HYPERLIQUID_*`, `TELEMETRY_*` as-is).

| Config key | Type | Default | Source | Description |
|------------|------|---------|--------|-------------|
| `HYPERLIQUID_TESTNET` | bool | false | env | Use testnet WS/REST endpoints |
| `MAINNET_ACCOUNT_ADDRESS` | str | — | env | Main wallet for fill queries (priority over API wallet) |
| `TELEMETRY_GCS_BUCKET` | str | "" | env | GCS bucket for telemetry; empty = local only |
| `TELEMETRY_GCS_PREFIX` | str | "telemetry" | env | GCS path prefix |
| `TELEMETRY_BQ_DATASET` | str | "hlq_telemetry" | env | BQ dataset name |
| `GCP_PROJECT_ID` | str | (runtime) | env | Never hardcode; discover at runtime |
| `HLQ_WS_STALE_WARN_S` | int | 15 | env | Seconds of silence before DEGRADED |
| `HLQ_WS_STALE_HALT_S` | int | 30 | env | Seconds of silence before STALE + notify gate 16 |
| `HLQ_WS_RECONNECT_FORCE_S` | int | 120 | env | Force reconnect after this many seconds |
| `HLQ_WS_MAX_RECONNECT_ATTEMPTS` | int | 5 | env | Before CRITICAL + halt notification |
| `HLQ_WS_BACKOFF_INITIAL_S` | float | 1.0 | env | Initial reconnect backoff |
| `HLQ_WS_BACKOFF_MAX_S` | float | 60.0 | env | Maximum reconnect backoff |
| `HLQ_WARMUP_CANDLES` | int | 500 | env | 1m candles to fetch on startup |
| `HLQ_CLOCK_SKEW_WARN_MS` | int | 200 | env | Log WARNING at this skew |
| `HLQ_CLOCK_SKEW_CRIT_MS` | int | 500 | env | Log CRITICAL + emit event at this skew |
| (add rows as needed from upstream specs) | | | | |

---

### 6.9 Testing Requirements

Follow TDD (context pack CLAUDE.md). The spec must list the test files and test cases to
write **before** any implementation. Minimum required:

**Unit tests** (`trading-agent/tests/strategies/` or a new `tests/ingest/` directory):

| Test module | Key test cases |
|-------------|---------------|
| `test_ws_reconnect.py` | Reconnect on socket close; backoff schedule; max-retry CRITICAL; state preserved across reconnect |
| `test_normalization.py` | TICK event from raw HL WS message; CANDLE_CLOSE assembled from ticks; timestamp/latency fields; symbol metadata fields; dedup of duplicate timestamps |
| `test_data_quality.py` | Staleness detection triggers at correct thresholds; out-of-order tick dropped; large price move flagged but NOT dropped; DataQuality enum transitions |
| `test_candle_fetcher.py` | (Already has tests; extend with) warmup gap-stitch; force_refresh; >3.5d window rejects single-call (documents the cap) |
| `test_bq_schema_migration.py` | `migrate_schema()` is idempotent; adds all 9 missing columns; does not drop existing data |
| `test_telemetry_collector.py` | (Already has tests; extend with) `RECONNECT` event emitted on reconnect; `data_quality` field in telemetry; local fallback when GCS unavailable |

**Integration / smoke tests:**

- One smoke test that opens a real WS to HL **testnet**, receives at least one tick, and
  verifies the `MarketDataEvent` schema. This test is skipped in CI unless
  `HLQ_INTEGRATION_TEST=1` is set.

---

### 6.10 Module Layout

The consumer agent must specify the exact files to create/modify. Follow the existing
package structure under `trading-agent/src/`.

Proposed layout (consumer agent may adjust based on upstream specs):

```
trading-agent/src/
  ingest/                          # new package (or trading-agent/src/market_data/)
    __init__.py
    ws_client.py                   # WebSocket connection, reconnect, heartbeat, dedup
    normalizer.py                  # raw HL message → MarketDataEvent
    data_quality.py                # DataQuality enum, staleness monitor
    historical.py                  # HistoricalCandleService (BQ long-window + CandleFetcher)
    worker.py                      # IngestWorker: orchestrates WS + normalizer + telemetry
    config.py                      # IngestConfig dataclass, loads from env
  backtesting/
    candle_fetcher.py              # Existing — no changes required
  telemetry/
    setup_bq.py                    # Add migrate_schema() function
    events.py                      # Existing — no changes required
    collector.py                   # Existing — no changes required
  utils/
    hl_meta.py                     # Existing — no changes required
```

Note: the package name (`ingest` vs `market_data`) should be consistent with whatever prompt
10 names the component in the system architecture. Check the upstream spec and use the same
name.

---

## 7. Interface Contracts to Register

After reading the upstream specs and filling the skeleton, the consumer agent must update
the Interface Contract Registry in `01-shared-context-pack.md` §6 by changing the Status
and filling the Summary for the rows this prompt owns. Do NOT edit other rows.

**Row 1 — `IF-MARKETDATA-EVENT` (sole owner: prompt 13)**

```
| Contract ID        | Owner prompt | Consumers | Status    | Summary |
| IF-MARKETDATA-EVENT | 13          | 12, 17    | DEFINED   | MarketDataEvent dataclass: symbol, worker_id,
|                    |              |           |           | exchange_ts_ms, local_ts_ns, latency_ms,
|                    |              |           |           | price, OHLCV (candle events), tick_size,
|                    |              |           |           | lot_size, max_leverage, is_warmup,
|                    |              |           |           | sequence_gap, data_quality. Subtypes:
|                    |              |           |           | TICK | CANDLE_CLOSE | WARMUP_CANDLE.
|                    |              |           |           | Full schema in spec 13 §6.3.2. |
```

**Row 2 — `IF-TELEMETRY-EVENT` (co-owner: prompts 13 and 17)**

```
| Contract ID        | Owner prompt | Consumers | Status    | Summary |
| IF-TELEMETRY-EVENT  | 13/17       | all       | DEFINED   | 12 EventTypes → 7 BQ tables. Ingest side
|                    |              |           |           | (prompt 13): emit pattern, buffer sizes,
|                    |              |           |           | GCS path, BQ load job, NullCollector.
|                    |              |           |           | Observability side (prompt 17): metrics,
|                    |              |           |           | alerts, SLOs. Full schema in setup_bq.py.
|                    |              |           |           | Migration: 9 missing trades columns per
|                    |              |           |           | spec 13 §6.6.4. |
```

The consumer agent must physically append these updated rows to the registry table in
`01-shared-context-pack.md`. If the context pack has already been updated by another agent
running in parallel, append rather than overwrite.

---

## 8. Acceptance Criteria

Paul verifies the spec is complete when all of the following are true. The consumer agent
should self-check against this list before declaring done.

- [ ] All 10 sub-sections of §6 are fully filled (no `[TBD]` except those conditional on
      prompt 10 substrate decision, which must provide both branches).
- [ ] `IF-MARKETDATA-EVENT` schema table is complete: every field has a name, type, unit,
      and the exact HL API source field name.
- [ ] `IF-TELEMETRY-EVENT` table reproduces the 12 EventType → 7 BQ table mapping exactly
      as it exists in `collector.py`, plus any additions.
- [ ] WS reconnect logic specifies: trigger conditions, backoff schedule, max attempts,
      state preservation, and post-reconnect warmup.
- [ ] The 5000-candle cap is explicitly documented and the BQ long-window SQL query is
      present (or cited from this prompt's skeleton).
- [ ] The BQ `trades` table migration is specced: all 9 missing columns named, migration
      function named, idempotency guarantee stated.
- [ ] Dataset rename (`trading_telemetry` → `hlq_telemetry`) is addressed (even if deferred).
- [ ] Latency budget table is filled (conditionally on substrate).
- [ ] All open questions Q1–Q10 are resolved (or escalated to `@paul` with a reason).
- [ ] `IF-MARKETDATA-EVENT` and `IF-TELEMETRY-EVENT` rows are updated in the context pack
      registry.
- [ ] Test file list and key test cases are complete (§6.9).
- [ ] Module layout is specified (§6.10) and matches prompt 10's component naming.
- [ ] No decisions within another prompt's ownership domain have been made silently. Any
      cross-boundary dependency is referenced by contract ID.

---

## 9. Handoff

**Downstream prompts that consume this spec:**

| Prompt | What they need from spec 13 |
|--------|-----------------------------|
| 12 — Strategy runtime | `IF-MARKETDATA-EVENT` schema (the `on_market_event()` input type) |
| 14 — Order execution | Latency budget (ingest contributes to the total order-round-trip time) |
| 16 — Risk gates | The `DataQuality` status enum and how STALE/FAILED is signalled to gates |
| 17 — Observability | `IF-TELEMETRY-EVENT` co-ownership (ingest side); metric namespace for WS reconnects, tick lag, bad tick count |
| 11 — GCP provisioning | GCS bucket policy, BQ dataset/table config for the `hlq_telemetry` dataset, IAM for ADC access |
| 19 — CI/CD | The new `ingest/` package must be in the test matrix; integration smoke test gating |
| 20 — Verification | Warmup candle fetch and gap-stitch need a validation gate before live signal delivery |

**One-paragraph summary for downstream agents:**

> Spec 13 defines the Market Data Ingestion layer: per-worker WebSocket connections to
> Hyperliquid with exponential-backoff reconnect, staleness detection, and sequence-gap
> handling. Raw HL messages are normalized into `IF-MARKETDATA-EVENT` (TICK / CANDLE_CLOSE /
> WARMUP_CANDLE) with exchange + local timestamps, symbol metadata, and a DataQuality status
> flag. Historical candles are fetched via the existing `CandleFetcher` (5000-candle cap per
> call, chunked by day), with BQ `ticks` as the gold source for windows > 3.5 days. The
> telemetry ingest pipeline emits the existing 12 EventTypes into 7 BQ tables via GCS,
> with a `migrate_schema()` function to reconcile the stale live `trades` table (9 missing
> columns). Delivery to the strategy is in-process (asyncio queue) for the pilot, with a
> Pub/Sub upgrade path documented. All telemetry is non-crashing; `NullCollector` is the
> zero-overhead opt-out. The co-owned `IF-TELEMETRY-EVENT` contract's ingest side is fully
> defined here; prompt 17 defines the observability side.

---

## Appendix: Cross-Prompt Conflicts Flagged for @paul

The following are potential conflicts or ambiguities that the consuming agent should check
when it reads the upstream specs. Add entries here (do not silently resolve them):

1. **`IF-TELEMETRY-EVENT` co-ownership with prompt 17:** The ingest layer defines *what* is
   emitted and *how* it reaches BQ. Prompt 17 defines *what* to monitor and *alert* on.
   If prompt 17's spec changes the NDJSON schema (adds/removes fields), it must coordinate
   with prompt 13's BQ schema. **Conflict rule:** prompt 13 owns the schema; prompt 17 may
   only add derived metrics/alerts, not change the raw event schema. Any schema change must
   be proposed in prompt 17's spec and approved by Paul before modifying `setup_bq.py`.

2. **Worker isolation model (prompt 12 dependency):** This spec assumes one ingest worker
   per strategy×symbol worker. If prompt 12 specifies a different worker topology (e.g. a
   shared data-fan-out process), the WS subscription model in §6.2 must be revisited.
   The consumer agent must check prompt 12's spec and flag `@paul` if the topology conflicts
   with the per-worker WS default (Q1).

3. **Compute substrate cold-start (prompt 10 dependency):** Cloud Run with min-instances=0
   has cold-start latency incompatible with WS-based ingest (a WS connection cannot be held
   across a cold start). Prompt 10's substrate decision is binding. If Cloud Run is chosen,
   min-instances MUST be ≥ 1 per worker. The consumer agent must verify prompt 10's spec
   confirms this and flag `@paul` if it is silent.

4. **Dataset rename timing:** The rename from `trading_telemetry` → `hlq_telemetry` is a
   breaking change for any running bot. It must not happen while the `patient` screen or
   any live bot is running. Coordinate with Paul before executing. This is flagged here as
   a `@paul` decision point.
