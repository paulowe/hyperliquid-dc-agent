# Prompt 12 — Strategy Runtime Framework

> **Tier 2 — Runtime.** You are authoring one production spec for the Hyperliquid trading
> system. Follow every instruction in this file precisely. The spec you produce lands in
> `trading-agent/docs/production/specs/12-strategy-runtime-framework.md`.

---

## 1. Role & mission

You are a senior systems engineer designing the **Strategy Runtime Framework** for a
production Hyperliquid crypto trading system. Your single deliverable is a complete,
unambiguous spec that answers: "given that a normalized market-data event arrives at a
strategy worker, what is the exact Python interface it must implement, what does a Signal
look like, how are workers started and stopped, how does capital get divided, and how do
we prevent any two workers from interfering with each other?"

This spec is the contract every downstream team leans on:
- **Prompt 13** (market data) produces events that conform to `IF-MARKETDATA-EVENT` and
  hands them to the method you specify here.
- **Prompt 14** (execution) consumes the `Signal` objects you define here.
- **Prompt 16** (risk gates) interrogates the `Signal` object and the per-worker capital
  allocation you define here.
- **Prompts 20/21** use the state snapshot and param-reload hooks you define here for
  verification and retuning.

---

## 2. Required reading

Read these in full before writing a single line of spec:

1. `trading-agent/docs/production/01-shared-context-pack.md` — **locked decisions,
   naming conventions, Interface Contract Registry, risk envelope**. This file wins
   over everything else when there is any conflict.
2. **Upstream spec:** `trading-agent/docs/production/specs/10-system-architecture.md`
   when it exists — read it to learn: chosen compute substrate, process model
   (process-per-worker vs shared async loop), and any component-boundary decisions that
   constrain how workers are packaged. If the spec does not yet exist, fall back to the
   locked decision D6 and the open-question defaults in §5 of this prompt.

Ground yourself in the existing code **before** designing the interface; it prevents
spec–code misalignment:

- `trading-agent/src/interfaces/strategy.py` — current `TradingStrategy` base class,
  `MarketData`, `TradingSignal`, `Position` dataclasses. Your new `IF-STRATEGY-API`
  replaces/extends this; document what changes and what is preserved.
- `trading-agent/src/strategies/dc_adaptive/dc_adaptive_strategy.py` — most complete
  existing strategy; note how `generate_signals()` / `on_trade_executed()` / `get_status()`
  work today.
- `trading-agent/src/strategies/dc_adaptive/adaptive_bridge.py` — shows how a bridge
  wires `MarketData` → `strategy.generate_signals()` → signals → execution, plus
  reconnect / reconcile logic you must formalize.
- `trading-agent/src/strategies/dc_trend_adaptive/dc_trend_adaptive_strategy.py` and
  `trading-agent/src/strategies/dc_vol_adaptive/dc_vol_adaptive_strategy.py` — show the
  inheritance chain; your framework must accommodate layered guard strategies without
  requiring the interface to change.
- `trading-agent/src/strategies/archon/bridge.py` — shows a Claude-augmented strategy
  that calls out to an LLM; the interface must not assume strategies are stateless.

---

## 3. Locked decisions (must not be relitigated)

| # | Decision |
|---|----------|
| D1 | Deliverable = prompt with embedded spec skeleton. The consumer fills the skeleton. |
| D3 | Greenfield redesign; existing code is the foundation to map onto the new interface, not the new interface itself. |
| D4 | Strategy-agnostic framework; multiple strategies × multiple symbols run concurrently. |
| D6 | Process model is an **open question deferred to spec 10**. Design the interface to work in both process-per-worker and shared-async-loop modes. |
| D7 | Risk envelope values (`MAX_TOTAL_CAPITAL_USD`, `MAX_DAILY_LOSS_PCT`, etc.) are canonical in context pack §4; reference them by name, do not re-define values. |
| D8 | Secrets accessed via `IF-SECRET-REF` (owned by prompt 15); never put a private key or wallet address in this spec's code snippets. |
| D11 | Source of truth for position state = Hyperliquid exchange. On crash/restart, reconstruct from HL. |
| — | Naming: worker identity = `worker/<strategy>/<symbol>/<env>` (context pack §5). |
| — | Python 3.11, type hints everywhere, UV workspace monorepo. |
| — | HL candle cap is ~5,000 candles per API response (~3.5 days at 1 m resolution); warmup must respect this. |

---

## 4. Scope & non-goals

**You OWN — spec must fully define:**
- `IF-STRATEGY-API`: the strategy-agnostic Python protocol / abstract base class
- `IF-SIGNAL-SCHEMA`: the `Signal` dataclass (replaces the current `TradingSignal`)
- Worker lifecycle (startup, warmup, steady state, hot-reload, graceful shutdown, crash recovery)
- Multi-worker concurrency model and isolation rules
- Capital allocation across workers (static-weight pilot model with hooks for dynamic)
- Per-worker YAML configuration schema
- Param-versioning hooks (consumed by prompt 21)

**You do NOT own — reference by contract name or "deferred to prompt N":**
- Compute substrate (process-per-worker vs shared loop, VM vs Cloud Run) → **deferred to spec 10**
- How market-data events are produced and routed to the worker → **`IF-MARKETDATA-EVENT` owned by prompt 13; consume it, do not redefine it**
- Exchange API calls and order idempotency → **`IF-ORDER-REQUEST` owned by prompt 14; strategies emit Signals, never call the exchange directly**
- Numeric risk limits (`MAX_POSITION_USD_PER_STRATEGY`, `MAX_LEVERAGE`, etc.) → **limit names from context pack §4; gate semantics owned by prompt 16**
- Secret access details → **`IF-SECRET-REF` owned by prompt 15**
- Observability instrumentation details → **`IF-METRIC-NAME` owned by prompt 17**
- Deployment / container packaging → **prompt 19**

---

## 5. Open questions & defaults

The consumer must make a decision on each of these. A default is provided so the spec is
never blocked; flag anything that truly needs Paul's input with `@paul`.

| # | Question | Default if Paul does not decide | Flag? |
|---|----------|--------------------------------|-------|
| OQ1 | Process model: one OS process per worker, or all workers share one async event loop? | **Defer to spec 10.** Design interface to be agnostic: each worker has an isolated `run()` coroutine that can be run in its own process or as a task in a shared loop. | @paul after spec 10 exists |
| OQ2 | Capital allocation policy: static configured weight, or dynamic (e.g., Kelly-scaled by recent Sharpe)? | **Static configured weights for pilot.** Each worker YAML declares `capital_weight: float` in `(0, 1]`; the orchestrator enforces `sum(weights × MAX_TOTAL_CAPITAL_USD) ≤ MAX_TOTAL_CAPITAL_USD`. Dynamic allocation is a future extension. | — |
| OQ3 | State store for warmup: always reconstruct from HL REST API + local disk cache, or require a persistent store (Redis, Firestore)? | **Reconstruct-from-HL + local disk cache** (`~/.cache/hyperliquid-backtest/` pattern already in use). No additional managed service required for pilot. | — |
| OQ4 | Param hot-reload: push (orchestrator notifies worker) or pull (worker polls config file/Secret Manager on interval)? | **File-watch + SIGHUP.** Worker watches its YAML config file; SIGHUP triggers re-read and calls `on_param_update()`. Orchestrator sends SIGHUP after writing new config. | — |
| OQ5 | Graceful shutdown: flatten all open positions, or hold and let exit logic continue on restart? | **Configurable per worker** via `shutdown_mode: flatten | hold`. Default `hold` (restart-safe). `flatten` used for intentional decommissions. | — |
| OQ6 | Warmup candle source: only HL candleSnapshot (~5000 candle cap), or also replay from BQ ticks? | **HL candleSnapshot as primary; BQ ticks as optional enrichment** if `TELEMETRY_BQ_DATASET` is configured and available. Worker must function without BQ. | — |
| OQ7 | Minimum warmup period: how many DC lifecycles must the strategy observe before it is allowed to trade? | **Configurable per strategy via `min_warmup_events: int` (default 0 = no gate, trade immediately).** DC-based strategies should set ≥ 3 lifecycle minimums in their YAML. | — |
| OQ8 | Signal idempotency: should the Signal carry a dedup key, or does prompt 14 own dedup entirely? | **Signal carries an `idempotency_key: str` field (strategy-generated UUID seed + sequence number). Prompt 14 owns actual dedup logic; the key is the input.** | — |

---

## 6. Spec skeleton to fill

> **Instructions for the consumer agent:** Replace every `[FILL: ...]` placeholder with
> complete, production-quality content. Every code block must be syntactically valid
> Python 3.11. Every table must be complete — no `TBD` cells in the final spec unless
> explicitly marked as an open item with a rationale.

---

### 6.1 Overview

[FILL: 1–2 paragraph summary of the framework's responsibilities in the system. Reference
the trading lifecycle diagram from context pack §3. Explain the two contracts this spec
owns (`IF-STRATEGY-API` and `IF-SIGNAL-SCHEMA`) and how they fit between prompts 13
(upstream) and 14/16 (downstream).]

---

### 6.2 `IF-SIGNAL-SCHEMA` — the Signal object

This is the atomic unit of output a strategy produces. Everything downstream (execution,
gates, observability) consumes only this object. Strategies never call exchange APIs
directly.

[FILL: Complete Python 3.11 dataclass with type-annotated fields, docstrings, and a
worked construction example. Must include at minimum:]

```python
# trading-agent/src/strategies/signal.py
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
import time
import uuid


class SignalIntent(Enum):
    """What the strategy wants the execution layer to do."""
    ENTER   = "enter"    # Open a new position
    EXIT    = "exit"     # Close an existing position
    ADJUST  = "adjust"   # Modify size/stops of existing position
    CANCEL  = "cancel"   # Cancel a previous still-pending signal


@dataclass
class DCContext:
    """DC-theory context attached to every Signal from DC-family strategies.

    Consumed by prompt 17 (observability) and BQ telemetry.
    Fields are Optional so non-DC strategies can set them to None.
    """
    event_type: Optional[str]           # e.g. "PDCC_Down", "PDCC2_UP"
    start_price: Optional[float]        # DC lifecycle start price
    end_price: Optional[float]          # DC confirmation price
    duration_s: Optional[float]         # DC phase duration in seconds
    threshold: Optional[float]          # DC threshold used (decimal, e.g. 0.02)
    overshoot_pct: Optional[float]      # Observed overshoot magnitude (decimal)


@dataclass
class Signal:
    """Strategy output. The ONLY object strategies emit; never call exchange APIs directly.

    [FILL: complete all remaining fields; annotate units; clarify which fields are
    mandatory vs optional; document the idempotency_key format]
    """
    # --- Identity ---
    strategy_id: str           # worker identity: "worker/<strategy>/<symbol>/<env>"
    signal_id: str             # unique per signal; = uuid4().hex
    idempotency_key: str       # <strategy_id>:<sequence_number> — dedup input for prompt 14

    # --- What to do ---
    intent: SignalIntent
    symbol: str                # Hyperliquid asset name, e.g. "HYPE"
    side: str                  # "LONG" or "SHORT"; None for EXIT/CANCEL
    target_size_usd: float     # Notional size in USD (not contracts/coins); 0.0 for full EXIT

    # --- Confidence & sizing hints (gates in prompt 16 may adjust) ---
    confidence: float          # [0.0, 1.0]; 1.0 = max conviction

    # --- DC theory context (None for non-DC strategies) ---
    dc_context: Optional[DCContext]

    # --- Timing ---
    ts: float                  # Unix timestamp (seconds) when signal was generated
    valid_for_s: float         # Signal expires after this many seconds (0.0 = no expiry)

    # --- Strategy-specific metadata (passed through to fills/telemetry) ---
    metadata: dict[str, Any]   # [FILL: document expected keys per strategy family]

    # [FILL: add any additional fields the consumer determines are needed,
    #  e.g. suggested_limit_price, reduce_only, leverage_hint]
```

[FILL: Add a table listing each field, its type, who sets it (strategy / framework / gate),
and which downstream prompts consume it. Example row format:]

| Field | Type | Set by | Consumed by |
|-------|------|--------|-------------|
| `strategy_id` | `str` | framework (injected at worker startup) | 14, 16, 17 |
| `signal_id` | `str` | strategy | 14, 17 |
| `idempotency_key` | `str` | strategy | 14 |
| `intent` | `SignalIntent` | strategy | 14, 16 |
| `symbol` | `str` | strategy | 14, 16, 17 |
| `side` | `str \| None` | strategy | 14, 16 |
| `target_size_usd` | `float` | strategy (allocation-bounded by framework) | 14, 16 |
| `confidence` | `float` | strategy | 16 (may scale size) |
| `dc_context` | `DCContext \| None` | strategy | 17 (BQ telemetry) |
| `ts` | `float` | strategy | 14, 17 |
| `valid_for_s` | `float` | strategy | 14 (rejects stale signals) |
| `metadata` | `dict` | strategy | 17 |
| [FILL remaining fields] | | | |

---

### 6.3 `IF-STRATEGY-API` — the strategy-agnostic protocol

[FILL: A Python 3.11 `Protocol` (preferred for structural subtyping) or `ABC` that every
strategy must satisfy. Use the existing `TradingStrategy` ABC in
`trading-agent/src/interfaces/strategy.py` as the starting point; document precisely which
methods are preserved, which are replaced, and which are added. The interface must cover:]

```python
# trading-agent/src/strategies/base.py
from __future__ import annotations
from typing import Protocol, Any
# ... [FILL: all necessary imports]


class StrategyProtocol(Protocol):
    """
    Strategy-agnostic interface. Every strategy the framework runs must satisfy
    this protocol. Strategies MUST NOT import any exchange adapter or call any
    HTTP/WebSocket endpoint directly — they emit Signals only.

    Worker identity and capital bounds are injected at construction time via
    WorkerContext (see §6.4). Strategies must NOT read environment variables
    directly; they receive everything they need through WorkerContext and params.
    """

    # --- Lifecycle ---

    def on_start(self, ctx: "WorkerContext") -> None:
        """
        Called once when the worker starts, before any market events arrive.
        Implementations should initialize internal state, subscribe to needed
        event types, and log readiness.

        [FILL: specify what `ctx` provides; specify any ordering guarantees
        (e.g., warmup completes before on_start is called)]
        """
        ...

    def on_warmup_candle(self, candle: "CandleEvent") -> None:
        """
        Called for each historical candle during the warmup/backfill phase.
        Order: oldest → newest. No Signals should be emitted here — the
        framework silently drops any returned Signals during warmup.

        [FILL: define CandleEvent type reference; specify the warmup window
        (HL ~5000-candle cap); specify when warmup ends and steady state begins]
        """
        ...

    def on_market_event(self, event: "MarketEvent") -> list["Signal"]:
        """
        Core method. Called on every normalized market event during steady state.
        Must return a list of Signal objects (empty list = no action).

        The framework calls this method in the worker's event loop. Implementations
        must be non-blocking. Any I/O (e.g., Archon's Claude call) must be
        async-safe or run via an injected async executor in WorkerContext.

        [FILL: define MarketEvent type reference to IF-MARKETDATA-EVENT;
        specify latency SLO for this method; specify thread-safety requirements]
        """
        ...

    def on_fill(self, fill: "FillEvent") -> None:
        """
        Called when an order placed in response to a Signal is confirmed filled
        by prompt 14 (execution layer). Strategies use this to update internal
        position tracking, adaptive parameters (e.g., OvershootTracker), and
        guard state (e.g., LossStreakGuard).

        [FILL: define FillEvent; specify which fields from IF-ORDER-REQUEST
        are echoed back here; note that fill price may differ from signal price]
        """
        ...

    def on_param_update(self, new_params: dict[str, Any]) -> None:
        """
        Called when a param hot-reload is triggered (SIGHUP / file-watch event).
        Implementations must validate params before applying; invalid params must
        be rejected and logged — the worker must NOT crash on bad params.

        [FILL: specify which params are hot-reloadable vs require restart;
        specify validation contract; note interaction with prompt 21 tuner]
        """
        ...

    def on_stop(self, reason: str) -> None:
        """
        Called before the worker shuts down. Implementations should flush any
        pending state (e.g., overshoot window to disk cache) and log final metrics.
        The `shutdown_mode` (flatten | hold) is handled by the framework, not here.

        [FILL: specify what "flush to disk cache" means in practice — file path,
        format, and reload on startup]
        """
        ...

    # --- Query methods (framework polls these, never calls exchange) ---

    def get_state(self) -> dict[str, Any]:
        """
        Return a serializable snapshot of all strategy state relevant for
        monitoring, reconciliation, and crash recovery. Must be side-effect-free.

        [FILL: specify required keys that the framework depends on (e.g.,
        "has_position", "position_side", "entry_price", "position_size_usd");
        specify optional strategy-specific keys]
        """
        ...

    def get_open_signal_intent(self) -> "SignalIntent | None":
        """
        Return the intent of the currently tracked position, or None if flat.
        Used by the framework during graceful shutdown and reconciliation.
        """
        ...
```

[FILL: Add a second code block showing `WorkerContext` — the dependency-injection
container the framework passes to `on_start`. Must include at a minimum:]
- `worker_id: str` — the canonical `worker/<strategy>/<symbol>/<env>` identity
- `symbol: str` — trading pair
- `env: str` — "prod" | "stage" | "testnet"
- `max_position_usd: float` — capital cap for this worker (from allocation; see §6.6)
- `emit_signal: Callable[[Signal], None]` — alternative push model for async strategies
  (Archon pattern); strategies may call this instead of returning from `on_market_event`
- `emit_telemetry: Callable[[str, dict], None]` — thin wrapper over `IF-TELEMETRY-EVENT`
- `async_executor: Any` — for strategies needing async I/O (Archon's Claude calls)
- `logger: logging.Logger` — pre-configured with worker identity labels

---

### 6.4 Adapter pattern — mapping existing strategies

The framework must be **provably strategy-agnostic**. Show how each existing strategy
satisfies `StrategyProtocol` — either natively or via a thin adapter wrapper — without
rewriting the strategy's core logic. This is the evidence that the interface is sound.

[FILL: Complete the table. For each strategy, state: what adapter/shim is needed (if any),
which `StrategyProtocol` methods map to existing methods, and any gaps to fill.]

| Strategy class | Adapter needed? | `on_market_event` maps to | `on_fill` maps to | `get_state` maps to | Notes / gaps |
|---|---|---|---|---|---|
| `DCAdaptiveStrategy` | [FILL] | `generate_signals(MarketData, positions, balance)` → translate `MarketData` to `MarketEvent` | `on_trade_executed(signal, price, size)` | `get_status()` → translate to required keys | [FILL: list gaps, e.g., `on_warmup_candle` not yet implemented] |
| `DCTrendAdaptiveStrategy` | [FILL] | Inherits from above | Inherits from above | Inherits from above | [FILL] |
| `DCVolAdaptiveStrategy` | [FILL] | Inherits from above | Inherits from above | Inherits from above | [FILL: note volatility band selection requires warmup to populate VolatilityBandSelector] |
| `ArchonStrategy` | [FILL] | [FILL: note Claude proxy call is async — must use WorkerContext.async_executor] | [FILL] | [FILL] | [FILL: note heuristic fallback when Claude API unavailable] |

[FILL: For each gap identified, specify whether it is (a) a thin shim in the adapter,
(b) a new method the strategy class should implement, or (c) a framework responsibility.]

[FILL: Provide a minimal Python snippet showing one complete adapter example, e.g.,
`DCAdaptiveAdapter(StrategyProtocol)` that wraps `DCAdaptiveStrategy` and translates
`on_market_event(event) → generate_signals(MarketData, ...)`, demonstrating that zero
changes to the existing strategy class are required.]

---

### 6.5 Worker model — lifecycle

One worker = one `worker/<strategy>/<symbol>/<env>` instance. This section specifies the
full lifecycle from first launch to crash recovery. The compute substrate (how the worker
process is scheduled, restarted, and scaled) is deferred to spec 10; this section specifies
only the logical lifecycle that the substrate must support.

#### 6.5.1 Startup sequence

[FILL: Ordered list of steps from process launch to first live `on_market_event` call.
Must cover:]
1. Load worker YAML config (see §6.7 for schema).
2. Resolve secrets via `IF-SECRET-REF` (no keys in config files).
3. Connect to market-data feed (handshake with `IF-MARKETDATA-EVENT` provider from prompt 13).
4. Warmup / backfill (see §6.5.2).
5. Reconcile position state with Hyperliquid REST (source of truth = HL).
6. Call `strategy.on_start(ctx)`.
7. Enter steady-state event loop.

Specify any timeout for each step. Specify what happens on failure at each step (retry,
abort, alert).

#### 6.5.2 Warmup / backfill

[FILL: Specify precisely how warmup works given the HL ~5,000-candle cap.]
- How many candles are fetched, at what resolution, for which symbol.
- How candles are fed to `on_warmup_candle()` (oldest→newest).
- How the strategy signals "warmup complete" (minimum DC lifecycles seen, minimum samples
  in OvershootTracker, etc.). Reference `min_warmup_events` from OQ7.
- What happens if HL returns fewer candles than the strategy needs (e.g., new coin with
  limited history): proceed with available data and log a warning.
- BQ ticks as optional enrichment (OQ6): how this path is activated, and what happens when
  BQ is unavailable.
- Warmup must complete within a configurable `warmup_timeout_s` (default: 60 s). After
  timeout, worker proceeds with whatever warmup data was collected.

#### 6.5.3 Steady state

[FILL: Describe the steady-state event loop. Must cover:]
- How `IF-MARKETDATA-EVENT` events are routed to `on_market_event()`.
- How returned `Signal` objects are handed off to prompt 14 (execution) and prompt 16
  (gates) — specify the call order.
- How `on_fill()` is called back after execution confirms a fill.
- Heartbeat / health check: what the worker emits every N seconds to `IF-METRIC-NAME` to
  prove it is alive.
- WebSocket reconnect: when the market-data connection drops, how the worker handles the
  gap (pause signal emission, reconcile on reconnect, resume).

#### 6.5.4 Param hot-reload

[FILL: Specify the exact hot-reload mechanism (file-watch + SIGHUP as per OQ4).]
- Who writes the new config file (prompt 21 tuner agent).
- What the worker does on SIGHUP: re-read YAML, validate, call `on_param_update()`,
  log the diff of changed params.
- Which params are hot-reloadable vs restart-required. Provide a table.
- Versioning hook: new YAML must include a `param_version: int` field (monotonically
  increasing); worker rejects a reload if `param_version ≤ current_param_version`.
  Prompt 21 owns incrementing this value.

[FILL: Table of params with hot-reload status:]

| Param category | Example params | Hot-reloadable? | Restart required? |
|---|---|---|---|
| DC thresholds | `threshold`, `sensor_threshold` | [FILL] | [FILL] |
| Risk params | `sl_pct`, `tp_pct`, `trail_pct` | [FILL] | [FILL] |
| Guard params | `r_min_entry`, `max_consecutive_losses` | [FILL] | [FILL] |
| Capital params | `capital_weight`, `max_position_usd` | [FILL] | [FILL] |
| Direction filter | `direction_filter` | [FILL] | [FILL] |
| Observability | `log_level`, `telemetry_enabled` | [FILL] | [FILL] |

#### 6.5.5 Graceful shutdown

[FILL: Specify the shutdown sequence for both `shutdown_mode` values.]

**`shutdown_mode: hold`** (default — restart-safe):
1. Stop consuming new market events.
2. Call `strategy.on_stop("graceful_hold")`.
3. Flush state snapshot to local disk cache.
4. Do NOT close open positions — they survive the restart.
5. Exit process.

**`shutdown_mode: flatten`** (intentional decommission):
1. Stop consuming new market events.
2. Emit a `Signal(intent=EXIT, target_size_usd=0.0)` for any open position.
3. Wait for fill confirmation (up to `flatten_timeout_s`, default 30 s).
4. Call `strategy.on_stop("graceful_flatten")`.
5. Flush state + emit final `SESSION_END` telemetry.
6. Exit process.

[FILL: Specify what happens if `flatten` times out — log error, escalate to kill switch
(prompt 16 `IF-KILLSWITCH`), or manual intervention required.]

#### 6.5.6 Crash recovery

[FILL: Source of truth = Hyperliquid exchange state. Specify:]
- On restart after crash, worker repeats full startup sequence (§6.5.1).
- Reconcile step (step 5): compare HL positions for this symbol against strategy's
  reconstructed state from local disk cache. Four scenarios (same as `reconcile_on_reconnect`
  in `adaptive_bridge.py`): (a) both match — preserve, (b) strategy has position, HL
  doesn't — backstop fired, clear local state, (c) both flat — clean, (d) HL has position,
  strategy doesn't — external/manual position, log and ignore.
- Local disk cache format: JSON file at `~/.cache/hlq-workers/<worker_id>/state.json`.
  Specify required keys.
- If local cache is missing (first start or cache wiped), reconstruct from HL + warmup
  only — this is always safe because HL is the source of truth.

---

### 6.6 Multi-strategy / multi-pair concurrency

#### 6.6.1 Worker inventory

[FILL: A concrete example showing 3–4 workers running simultaneously (pilot config).
For each worker, show its `worker_id`, strategy, symbol, capital weight, and
`max_position_usd`. Demonstrate that weights sum to ≤ 1.0 × `MAX_TOTAL_CAPITAL_USD`.]

| `worker_id` | Strategy | Symbol | `capital_weight` | `max_position_usd` | Notes |
|---|---|---|---|---|---|
| `worker/dc_vol_adaptive/HYPE/prod` | `DCVolAdaptiveStrategy` | HYPE | [FILL] | [FILL] | Primary pilot |
| `worker/dc_adaptive/SOL/prod` | `DCAdaptiveStrategy` | SOL | [FILL] | [FILL] | [FILL] |
| `worker/dc_trend_adaptive/BTC/prod` | `DCTrendAdaptiveStrategy` | BTC | [FILL] | [FILL] | [FILL] |
| [FILL: add Archon example if sub-account is active] | | | | | |

[FILL: Show the allocation arithmetic: `sum(capital_weight × MAX_TOTAL_CAPITAL_USD) ≤
MAX_TOTAL_CAPITAL_USD`. Show what happens if weights are misconfigured to exceed 1.0 —
framework must reject at startup, not silently over-allocate.]

#### 6.6.2 Isolation rules

[FILL: Specify these isolation guarantees. Each must be concrete and verifiable:]

| Isolation property | Mechanism | What breaks if violated |
|---|---|---|
| No shared mutable state between workers | [FILL: e.g., each worker has its own strategy instance, own DC detector, own in-memory state — no global singletons] | [FILL] |
| No cross-worker position interference | [FILL: each worker trades only its own symbol × sub-account; position queries use `vault_address` or `account_address` scoped to that worker] | Ghost-closes (the "wallet delegation gotcha" from project memory) |
| Capital over-allocation prevention | [FILL: allocator enforces `Σ max_position_usd ≤ MAX_TOTAL_CAPITAL_USD` at startup; prompt 16 gates enforce per-worker cap at trade time] | Exceeding `MAX_TOTAL_CAPITAL_USD` |
| Independent kill switches | [FILL: per-worker `IF-KILLSWITCH` scope; stopping one worker does not affect others unless `KILL_SWITCH_SCOPE=global`] | [FILL] |
| Logging isolation | [FILL: each worker logger carries `worker_id` label; structured logs include `worker_id` field for Stackdriver filtering] | Mixed logs unattributable to worker |

#### 6.6.3 Adding a new pair (config-driven)

[FILL: Specify the exact steps to add a new `worker/dc_adaptive/ETH/prod` instance
without code changes. Must show:]
1. Create `trading-agent/bots/<worker_id>.yaml` with the schema from §6.7.
2. Allocate capital weight (verify Σ weights ≤ 1.0).
3. Provision the secret for the worker's API wallet (prompt 15 / `IF-SECRET-REF`).
4. Register the worker in the orchestrator inventory (specify where this lives).
5. Deploy (reference prompt 19 / `IF-DEPLOY-ARTIFACT` — no details here).
6. Verify it appears in the dashboard (reference prompt 18 — no details here).

This sequence must be completable by Paul in under 30 minutes.

---

### 6.7 Per-worker YAML configuration schema

[FILL: Complete YAML schema with every field, type, default value, and one-line description.
Model it on the existing `trading-agent/bots/` YAML pattern but extend it to cover all
framework requirements. Must include:]

```yaml
# trading-agent/bots/worker-dc_vol_adaptive-HYPE-prod.yaml
# Per-worker configuration. Consumed by the strategy runtime framework.
# DO NOT put private keys or wallet addresses here — use IF-SECRET-REF.

# --- Worker identity (matches naming convention §5) ---
worker_id: "worker/dc_vol_adaptive/HYPE/prod"
strategy: "dc_vol_adaptive"             # Must match a registered strategy class name
symbol: "HYPE"
env: "prod"                             # prod | stage | testnet
active: true                            # false = skip at startup

# --- Param version (monotonically increasing; framework rejects hot-reload if ≤ current) ---
param_version: 1

# --- Capital allocation ---
capital_weight: 0.4                     # Fraction of MAX_TOTAL_CAPITAL_USD (0 < weight ≤ 1)
# max_position_usd is computed by the framework: capital_weight × MAX_TOTAL_CAPITAL_USD
# Do not set it here — set it centrally via MAX_TOTAL_CAPITAL_USD.

# --- Strategy parameters (strategy-specific; validated by strategy on load) ---
strategy_params:
  # [FILL: list all params for dc_vol_adaptive with types and defaults]
  threshold: 0.02          # Trade-level DC threshold (decimal)
  sensor_threshold: 0.004  # Regime sensing DC threshold (decimal)
  sl_pct: 0.05             # Initial stop loss (decimal)
  tp_pct: 0.01             # Default take profit before adaptive override (decimal)
  trail_pct: 0.3           # Trailing ratchet fraction
  min_profit_to_trail_pct: 0.003
  direction_filter: "both" # "long" | "short" | "both"
  # [FILL: all remaining params, grouped by guard]

# --- Risk overrides (optional; if absent, framework applies context pack §4 defaults) ---
risk:
  max_leverage: 10          # ≤ MAX_LEVERAGE from context pack §4
  shutdown_mode: "hold"     # "flatten" | "hold"
  flatten_timeout_s: 30

# --- Warmup ---
warmup:
  candle_resolution: "1m"
  candle_count: 5000        # HL cap; use max available
  min_warmup_events: 3      # Min DC lifecycles before trading (0 = trade immediately)
  warmup_timeout_s: 60

# --- Observability ---
observability:
  telemetry_enabled: true
  log_level: "INFO"
  health_interval_s: 30     # How often to emit heartbeat metric

# --- Secret references (format per IF-SECRET-REF, owned by prompt 15) ---
secrets:
  api_wallet_secret: "hlq-prod-apiwallet-dc_vol_adaptive-HYPE"
  # vault_address_secret: "hlq-prod-vaultaddr-dc_vol_adaptive-HYPE"  # if sub-account
```

[FILL: Add a validation spec — what the framework checks at startup before calling
`on_start()`, and what errors are fatal vs warnings. Include:]
- `worker_id` must match `worker/<strategy>/<symbol>/<env>` pattern.
- `strategy` must be in the registered strategy registry.
- `param_version` must be ≥ 1.
- `capital_weight` must be in `(0, 1]`.
- `Σ capital_weight × MAX_TOTAL_CAPITAL_USD ≤ MAX_TOTAL_CAPITAL_USD` across all active workers.
- Strategy-specific param validation (delegated to strategy's `validate_params()` class method).

---

### 6.8 Capital allocation — detailed mechanics

[FILL: Complete this section with the allocation algorithm. Must cover:]

#### 6.8.1 Static weight allocation (pilot)

[FILL: Describe precisely how `max_position_usd` is derived for each worker at startup.
Show the formula. Clarify: does `MAX_TOTAL_CAPITAL_USD` represent deployed capital or
total capital including reserves? Default interpretation: `MAX_TOTAL_CAPITAL_USD` is the
ceiling on *sum of max_position_usd across all active workers*.]

Allocation formula:
```
max_position_usd(worker) = capital_weight(worker) × MAX_TOTAL_CAPITAL_USD
constraint: Σ max_position_usd(active workers) ≤ MAX_TOTAL_CAPITAL_USD
```

[FILL: What happens when a new worker is added and weights no longer sum to ≤ 1? Specify
startup rejection logic and the error message. Specify whether the framework normalizes
weights automatically or requires manual correction.]

#### 6.8.2 Per-strategy position cap interaction with prompt 16

[FILL: Specify how `max_position_usd` (set here) relates to `MAX_POSITION_USD_PER_STRATEGY`
(named in context pack §4, gate semantics owned by prompt 16). The Signal carries
`target_size_usd` which must be ≤ `max_position_usd`; the framework enforces this BEFORE
sending the Signal to prompt 16. Prompt 16 may further reduce size based on its own gates.
The strategy must not assume `target_size_usd` was honored exactly — it reads actual size
from the `FillEvent`.]

#### 6.8.3 Future dynamic allocation hook

[FILL: Describe the extension point for dynamic allocation (prompt 21). Specify: the
framework exposes a `set_capital_weight(worker_id, new_weight)` API that prompt 21's tuner
can call. Validation: same constraints as static allocation. The hook is a no-op in the
pilot phase; specify the flag or config that enables it.]

---

### 6.9 Strategy purity guarantee

[FILL: Specify the mechanism that ensures strategies never call exchange APIs directly.
This is a hard invariant — a strategy that places orders directly bypasses all risk gates.]

The guarantee must be enforced at the interface level, not by convention:

1. **`WorkerContext` does not expose an exchange adapter.** It exposes only `emit_signal()`
   and `emit_telemetry()`. If a strategy calls the exchange directly, it must import the
   adapter module explicitly — this is detectable in code review and CI (lint rule).

2. **[FILL: Specify a CI lint rule** (e.g., a `ruff` or `bandit` rule, or a custom AST
   check) that fails the build if any file under `trading-agent/src/strategies/` imports
   from `trading-agent/src/exchanges/` directly.]

3. **[FILL: Specify how Archon's LLM calls fit this model.** Archon calls Claude API, which
   is not an exchange call — this is allowed. Archon must still emit Signals and not call
   the exchange adapter. Document this explicitly.]

---

### 6.10 Testing requirements

[FILL: Specify the test surface this spec introduces, following TDD. Must include:]

| Test | Type | What it verifies |
|---|---|---|
| `test_signal_schema_required_fields` | unit | Signal construction fails if mandatory fields are absent |
| `test_strategy_protocol_conformance_dc_adaptive` | unit | `DCAdaptiveAdapter` satisfies `StrategyProtocol` (duck-type check) |
| `test_strategy_protocol_conformance_archon` | unit | `ArchonAdapter` satisfies `StrategyProtocol` |
| `test_worker_warmup_respects_candle_cap` | unit | Warmup requests ≤ 5000 candles; proceeds with fewer if HL returns less |
| `test_worker_warmup_min_events_gate` | unit | Worker does not emit live Signals until `min_warmup_events` DC lifecycles observed |
| `test_capital_allocation_sum_enforced` | unit | Framework rejects startup if Σ capital_weight × MAX > MAX |
| `test_param_hot_reload_version_gate` | unit | Worker rejects reload where `param_version ≤ current` |
| `test_param_hot_reload_invalid_param` | unit | Worker rejects and logs bad param; does not crash |
| `test_crash_recovery_hl_has_position` | integration | On restart with local cache missing, HL position correctly recognized |
| `test_crash_recovery_hl_flat_strategy_has_position` | integration | Backstop-fire scenario: strategy clears internal state |
| `test_multi_worker_isolation` | integration | Two workers trading different symbols produce no cross-interference in state |
| `test_strategy_purity_lint` | static analysis | No file in `strategies/` imports from `exchanges/` |
| [FILL: add test for on_fill adaptive TP update] | unit | [FILL] |
| [FILL: add test for graceful shutdown flatten mode] | integration | [FILL] |

[FILL: Specify the test location (`trading-agent/tests/strategies/framework/`) and the
`make` target (`make test-framework`). Note: test directory must have NO `__init__.py`
per existing pattern.]

---

## 7. Interface contracts you own

Register these two rows in context pack §6 (append-only). Replace `TBD` status with
`DEFINED`. Fill in the Summary column with the one-sentence definition from your spec.

[FILL: When writing the spec, also update `01-shared-context-pack.md` §6 for these rows:]

| Contract ID | Owner | Status after this spec | Summary |
|---|---|---|---|
| `IF-STRATEGY-API` | 12 | DEFINED | [FILL: one sentence — e.g., "Python 3.11 `StrategyProtocol` with methods `on_start`, `on_warmup_candle`, `on_market_event`, `on_fill`, `on_param_update`, `on_stop`, `get_state`; injected `WorkerContext` provides capital bound, signal emitter, and telemetry hook; strategies never import exchange adapters."] |
| `IF-SIGNAL-SCHEMA` | 12 | DEFINED | [FILL: one sentence — e.g., "Dataclass with fields: `strategy_id`, `signal_id`, `idempotency_key`, `intent` (enter/exit/adjust/cancel), `symbol`, `side`, `target_size_usd`, `confidence`, `dc_context`, `ts`, `valid_for_s`, `metadata`; emitted by strategies and consumed by execution (14) and risk gates (16)."] |

---

## 8. Acceptance criteria

The spec is complete when Paul can answer YES to all of the following:

- [ ] The `IF-SIGNAL-SCHEMA` dataclass is fully specified in Python 3.11 with every field
      typed, documented, and assigned to an owner (strategy / framework / gate).
- [ ] The `IF-STRATEGY-API` protocol is fully specified: all 7 methods have complete
      signatures, docstrings, and latency/threading contracts.
- [ ] `WorkerContext` is fully specified with all fields and their types.
- [ ] All 4 existing strategies (`dc_adaptive`, `dc_trend_adaptive`, `dc_vol_adaptive`,
      `archon`) have an adapter mapping — no gaps without a resolution plan.
- [ ] The worker lifecycle (§6.5) covers all 6 stages with failure modes specified.
- [ ] The capital allocation arithmetic is shown end-to-end with a worked example.
- [ ] The per-worker YAML schema is complete and validated.
- [ ] All isolation properties in §6.6.2 have concrete enforcement mechanisms.
- [ ] At least 14 test cases are specified in §6.10 with type and assertion.
- [ ] Both `IF-STRATEGY-API` and `IF-SIGNAL-SCHEMA` are updated from `TBD` to `DEFINED`
      in context pack §6.
- [ ] No prohibited decisions: spec does not specify compute substrate, does not define
      `IF-MARKETDATA-EVENT`, does not define `IF-ORDER-REQUEST`, and does not set numeric
      values for `MAX_POSITION_USD_PER_STRATEGY` or `MAX_LEVERAGE`.

---

## 9. Handoff

After the spec is complete, the following downstream prompts can proceed:

| Prompt | What it needs from this spec |
|---|---|
| **13** (market data) | `on_market_event(event: MarketEvent)` signature, so prompt 13 knows the exact type to produce for `IF-MARKETDATA-EVENT`. |
| **14** (execution) | Complete `IF-SIGNAL-SCHEMA` (all fields), so prompt 14 knows how to consume `Signal` objects and map them to `IF-ORDER-REQUEST`. |
| **16** (risk gates) | `IF-SIGNAL-SCHEMA` (`target_size_usd`, `confidence`, `strategy_id`) + `max_position_usd` per worker from §6.6, so prompt 16 can define gate semantics. |
| **20** (verification) | `get_state()` spec and param versioning hook, so prompt 20 can define promotion criteria based on observable strategy state. |
| **21** (param tuning) | `on_param_update()` spec + hot-reload versioning, so prompt 21 can define the retune loop. |

**One-paragraph summary for downstream agents:**

> Prompt 12 defines two contracts: `IF-STRATEGY-API` (a Python 3.11 `StrategyProtocol`
> with lifecycle methods `on_start`, `on_warmup_candle`, `on_market_event`, `on_fill`,
> `on_param_update`, `on_stop`, and `get_state`) and `IF-SIGNAL-SCHEMA` (a `Signal`
> dataclass carrying `strategy_id`, `idempotency_key`, `intent`, `symbol`, `side`,
> `target_size_usd`, `confidence`, `dc_context`, `ts`, and `metadata`). Workers are
> identified as `worker/<strategy>/<symbol>/<env>`; each has a `capital_weight`
> determining `max_position_usd = weight × MAX_TOTAL_CAPITAL_USD`. Workers run an
> isolated lifecycle (warmup from HL ~5000-candle data, steady state, SIGHUP hot-reload,
> graceful flatten/hold shutdown, crash recovery from HL as source of truth). The
> framework enforces that strategies never call exchange APIs directly — they emit
> `Signal` objects only. Capital isolation, per-worker kill switches, and purity linting
> are the three isolation mechanisms. Prompts 13, 14, 16, 20, and 21 are unblocked once
> the spec is complete.
