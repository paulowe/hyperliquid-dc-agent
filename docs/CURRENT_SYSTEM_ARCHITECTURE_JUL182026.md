# Current System Architecture — Hyperliquid DC Trading Agent

**Audit date:** 2026-07-19
**Scope:** The DC Adaptive strategy family and everything it invokes, plus the parallel "YAML/engine" grid stack documented for contrast.
**Method:** Executable code treated as source of truth. `DESIGN.md` and project docs used only to establish intent. Every material claim is labelled.

**Label legend**
- **`Verified`** — read directly in the cited code.
- **`Inferred`** — a reasonable conclusion from the code, not stated explicitly.
- **`Documented intent`** — asserted by `DESIGN.md`/docstrings/YAML comments; may or may not match code.
- **`Not found`** — searched for and absent.

All paths are relative to `trading-agent/` unless noted. Citations use `file:line`.

---

## 1. Executive summary

This repository is a **single-process, single-strategy-per-process trading agent** for Hyperliquid, plus offline research/backtest tooling. It is best described as a **collection of self-contained "bridge" scripts sharing a small library of domain components** — not a modular monolith with one orchestrator, and not a set of services. (`Verified`)

There are **three distinct runtime code paths**, and they do not share an execution core:

1. **DC Adaptive live stack (the primary system).** `strategies/dc_adaptive/adaptive_bridge.py` is a standalone async script: it opens its own raw WebSocket to Hyperliquid `allMids`, runs `DCAdaptiveStrategy` in-process, and executes orders through `HyperliquidAdapter`. It never touches `core/engine.py` or `core/risk_manager.py`. (`Verified` — `adaptive_bridge.py:40-44,287,916`)
2. **YAML/engine grid stack (legacy contrast).** `run_bot.py` → `core/engine.py` (`TradingEngine`) → `core/risk_manager.py`, configured by `bots/*.yaml`. This stack **always runs `BasicGridStrategy`** and cannot reach any DC strategy. (`Verified` — `run_bot.py:106`, `strategies/__init__.py:18-23`)
3. **Backtest / research paths.** `strategies/dc_adaptive/backtest_compare.py` hand-rolls its own candle loop (it does **not** use `backtesting/engine.py`), and `forward_observer/` is a counterfactual optimizer with its own DC engine. (`Verified`)

The DC Adaptive strategy itself is a clean, testable component: a `LiveDCDetector` (event detection) plus four adaptive guards and a `TrailingRiskManager`, wired by dependency injection. Its two production cousins, `dc_trend_adaptive` and `dc_vol_adaptive`, extend it by subclassing. (`Verified`)

**The largest structural risks** are operational, not algorithmic: no persistence of strategy state (a restart silently resets every guard), no order idempotency/duplicate-order prevention, execution frictions modelled nowhere in backtest, telemetry that flushes synchronously on the trading thread, and DC detection re-implemented three different ways with three different overshoot formulas. These are detailed in §10.

**Documentation drift is material.** `DESIGN.md` describes "three adaptive guards" gated by a `RegimeDetector`; the code has **four** guards and the `RegimeDetector` no longer gates anything. Treat `DESIGN.md` as historical intent. (`Verified` — see §4.)

---

## 2. Repository / component map

### 2.1 Modules in scope

| Module | Path | Role in the DC Adaptive system |
|---|---|---|
| DC Adaptive strategy | `strategies/dc_adaptive/` | The strategy, its four guards, live bridge, backtest harness |
| DC detector (canonical) | `strategies/dc_forecast/live_dc_detector.py` | `LiveDCDetector` — the shared event-detection primitive |
| Trailing risk manager | `strategies/dc_overshoot/trailing_risk_manager.py` | SL/TP/trailing exit engine (reused by adaptive) |
| Exchange adapter | `exchanges/hyperliquid/adapter.py` | Order construction/submission, position/account queries |
| Interfaces (ports) | `interfaces/strategy.py`, `interfaces/exchange.py` | Domain contracts: `MarketData`, `TradingSignal`, `Order`, `ExchangeAdapter` |
| Telemetry | `telemetry/collector.py`, `telemetry/events.py` | Append-only NDJSON → GCS → BigQuery observability |
| Cousin strategies | `strategies/dc_trend_adaptive/`, `strategies/dc_vol_adaptive/` | Subclasses of `DCAdaptiveStrategy` |
| Backtest library | `backtesting/` | Drives `DCOvershootStrategy`/`MultiScaleDCStrategy` only (not adaptive) |
| Forward observer | `forward_observer/` | Counterfactual replay optimizer with its own DC engine |
| **Stack A (contrast)** | `run_bot.py`, `core/` | Grid-bot engine; documented for boundary contrast |

### 2.2 Entry points (`Verified`)

| Entry point | Command | Strategy | Live? |
|---|---|---|---|
| `strategies/dc_adaptive/adaptive_bridge.py:1284` | `python -m strategies.dc_adaptive.adaptive_bridge` | `DCAdaptiveStrategy` | Yes |
| `strategies/dc_trend_adaptive/trend_bridge.py` | `python -m strategies.dc_trend_adaptive.trend_bridge` | `DCTrendAdaptiveStrategy` | Yes (reuses adaptive_bridge helpers) |
| `strategies/dc_adaptive/backtest_compare.py:127` | `make backtest-adaptive` | Adaptive vs Overshoot | No (backtest) |
| `strategies/dc_vol_adaptive/backtest_compare.py` | `python -m strategies.dc_vol_adaptive.backtest_compare` | `DCVolAdaptiveStrategy` | **No live bridge exists** |
| `forward_observer/__main__.py` | `python -m forward_observer` | Own `DCEngine` (counterfactual) | Observes only |
| `run_bot.py:208` | `make run-bot` | `BasicGridStrategy` (hardcoded) | Yes (Stack A) |

`dc_vol_adaptive` is **backtest/research-only** — no `__main__`, no bridge, no adapter usage. (`Verified`; `Inferred` that it is not yet production-wired.)

### 2.3 Process/network boundaries (`Verified`)

- **One OS process per bot.** Each bridge is launched under `screen`. Guards, detector, trailing RM, and strategy all live in the same process and share memory. No IPC, no message bus between components.
- **Network boundaries** are only to Hyperliquid (WebSocket `allMids` for prices; REST for orders/positions/account via the SDK's `Info`/`Exchange`) and to GCP (GCS/BigQuery for telemetry, BigQuery for forward-observer seed reads). (`adaptive_bridge.py:63,916`; `adapter.py:168-206`; `collector.py:259,285`)

---

## 3. Mermaid component diagram

```mermaid
graph TD
  subgraph Live["DC Adaptive live process (one per bot)"]
    WS["Raw websockets client<br/>allMids feed<br/>adaptive_bridge.main()"]
    STRAT["DCAdaptiveStrategy<br/>dc_adaptive_strategy.py"]
    DET["LiveDCDetector<br/>dc_forecast/live_dc_detector.py"]
    G0["Direction filter (Guard 0)"]
    G1["DCIndicatorTracker — R gate (Guard 1)"]
    REG["RegimeDetector (logging only)"]
    G2["OvershootTracker — adaptive TP (Guard 2)"]
    G3["LossStreakGuard (Guard 3)"]
    TRM["TrailingRiskManager<br/>dc_overshoot/trailing_risk_manager.py"]
    ADP["HyperliquidAdapter<br/>exchanges/hyperliquid/adapter.py"]
    TEL["TelemetryCollector<br/>telemetry/collector.py"]
  end

  WS -->|MarketData tick| STRAT
  STRAT --> DET
  DET -->|DC events| STRAT
  STRAT --> G0 --> G1 --> G3
  STRAT -.sensor events.-> REG
  STRAT --> G2
  STRAT --> TRM
  STRAT -->|TradingSignal| WS
  WS -->|execute_signal / backstops| ADP
  ADP -->|REST order/cancel/positions| HL[(Hyperliquid API)]
  WS -->|allMids subscribe| HL
  STRAT -.DC event callback.-> TEL
  WS -.emit events.-> TEL
  TEL -->|NDJSON| GCS[(GCS)]
  TEL -->|load job| BQ[(BigQuery)]

  subgraph StackA["Stack A — grid engine (separate, no DC)"]
    RB["run_bot.py"] --> ENG["core/engine.py TradingEngine"]
    ENG --> RM["core/risk_manager.py"]
    ENG --> MD["exchanges/.../market_data.py"]
    ENG --> GRID["BasicGridStrategy (hardcoded)"]
  end

  classDef dead fill:#eee,stroke:#999,color:#666;
  class REG dead;
```

`Verified` structure. Note `RegimeDetector` (grey) receives sensor events but does not gate. `market_data.py` is used **only** by Stack A, never by the adaptive bridge. (`Verified` — adapter agent confirmed no import in `adaptive_bridge.py`.)

---

## 4. End-to-end runtime flows

### 4.1 Live trading (DC Adaptive) — Mermaid sequence

```mermaid
sequenceDiagram
  participant U as CLI / screen
  participant M as adaptive_bridge.main()
  participant WS as Hyperliquid WS (allMids)
  participant S as DCAdaptiveStrategy
  participant D as LiveDCDetector
  participant RM as TrailingRiskManager
  participant A as HyperliquidAdapter
  participant HL as Hyperliquid REST
  participant T as TelemetryCollector

  U->>M: python -m ...adaptive_bridge --symbol HYPE ...
  M->>M: load_dotenv, parse_args, get_network
  M->>M: build config dict, DCAdaptiveStrategy(config), strategy.start()
  M->>A: create_adapter(vault/account/wallet) + set_leverage
  A->>HL: info.user_state(query_addr)  (initial equity/positions)
  M->>WS: websockets.connect(PRICE_WS_URL) then subscribe allMids
  M->>M: start hl_heartbeat task (ping every 25s)
  loop each WS message
    WS-->>M: {mids: {SYMBOL: price}}
    M->>T: emit(TICK)
    M->>S: generate_signals(MarketData, positions, balance)
    S->>D: process_tick(price, ts)
    D-->>S: DC events (PDCC_Down/PDCC2_UP/OSV_*)
    S->>S: route sensor→RegimeDetector, trade→overshoot+R tracker
    S->>RM: update(price, ts)  (SL/TP/trailing exit check)
    RM-->>S: CLOSE signal if SL/TP hit
    S->>S: entry gates: direction, R-gate, loss-streak, cooldown, reversal
    S-->>M: [TradingSignal]
    alt entry (BUY/SELL) and not observe-only
      M->>A: execute_signal → place_order (IOC marketable limit)
      A->>HL: exchange.order(...)
      M->>S: on_trade_executed → RM.open_position(adaptive TP)
      M->>A: place_backstop_sl + place_backstop_tp (trigger orders)
      M->>T: emit(TRADE_ENTRY, FILL, SIGNAL)
    else CLOSE
      M->>A: cancel backstops, then IOC reduce-only close
      M->>T: emit(TRADE_EXIT with MFE/MAE)
    end
  end
  Note over M,WS: on disconnect → reconcile_on_reconnect() then reconnect immediately
  U->>M: Ctrl+C (asyncio.CancelledError)
  M->>T: emit(SESSION_END), close()
  M->>A: disconnect()
```

**Stage-by-stage (all `Verified`):**

1. **Startup & config.** `main()` (`adaptive_bridge.py:650`) loads `.env` (`:37-38`), parses ~30 CLI flags (`:100-260`), reads `HYPERLIQUID_NETWORK` (`:91-97`). It assembles a plain-dict config (`:702-735`) and constructs `DCAdaptiveStrategy(config)` (`:736`). **`DESIGN.md` parameter defaults, `config.py` defaults, and bridge CLI defaults all differ** — see §4.5.
2. **Auth & connection.** `create_adapter` (`:276`) builds a `HyperliquidAdapter`, an `Info` client, and an `Exchange` client via sanitised `utils/hl_meta.make_info/make_exchange` (`:291`). Routing priority: `vault_address` → `account_address` (delegation) → direct API wallet (`:303-316`). Leverage set cross (`:322`). (`Verified`)
3. **Market-data ingestion.** The bridge opens its **own** `websockets.connect(PRICE_WS_URL)` to mainnet `allMids` (`:916`) — it does **not** use `exchanges/hyperliquid/market_data.py`. A JSON `ping` heartbeat runs every 25 s (`:881-890`) alongside the library's protocol ping (`:918-919`). (`Verified`)
4. **Normalization.** Each `allMids` message is filtered to the symbol; `price=float(mids[symbol])`, `ts=time.time()` (wall clock, **not** exchange time), wrapped in `MarketData(volume_24h=0.0)` (`:955-965`). (`Verified`)
5. **DC detection → features → signals → decision.** All inside `strategy.generate_signals` (`:976`). Detailed in §5–§6.
6. **Risk checks.** Entry gates run inside `generate_signals`; exchange-level backstop orders are placed post-fill by the bridge (`:1081-1088`). See §7.
7. **Order construction & submission.** `execute_signal` (`:574`): entries → `adapter.place_order` (a market order implemented as an IOC marketable limit with ±1% slippage, `adapter.py:319-331`); closes → a direct `exchange.order(... tif Ioc, reduce_only=True)` (`:601-608`). (`Verified`)
8. **Position/order monitoring.** Positions are fetched only every 10th tick (`:969-973`) and every ~3600 ticks for an account snapshot (`:1134-1145`). **The fetched `positions` are passed into `generate_signals` but the strategy ignores them** — it tracks position state purely inside its own `TrailingRiskManager`. (`Verified` — `dc_adaptive_strategy.py:114-116` never reads `positions`/`balance`.)
9. **Exit management.** `TrailingRiskManager.update` produces CLOSE signals on SL/TP; backstop trigger orders act as an exchange-side safety net. (`Verified`)
10. **Logging/state/shutdown.** Status log every 100 ticks (`:1148`); telemetry events throughout; `asyncio.CancelledError` breaks the loop and triggers `SESSION_END` + `strategy.stop()` + `adapter.disconnect()` (`:1201-1280`). **No strategy state is persisted.** (`Verified`)

### 4.2 Backtesting (DC Adaptive) — Mermaid sequence

```mermaid
sequenceDiagram
  participant U as make backtest-adaptive
  participant BC as backtest_compare.main()
  participant CF as CandleFetcher
  participant HL as Hyperliquid REST (candleSnapshot)
  participant L as run_strategy_on_candles()
  participant S as DCAdaptiveStrategy
  participant MET as compute_metrics()

  U->>BC: python -m strategies.dc_adaptive.backtest_compare --symbol HYPE --days 3
  BC->>CF: fetch(symbol, "1m", days)
  CF->>HL: POST candleSnapshot (1-day chunks, disk cache)
  HL-->>CF: 1m candles
  BC->>S: DCAdaptiveStrategy(adaptive_config)
  BC->>L: run_strategy_on_candles(strategy, candles, config)
  loop each candle
    L->>S: generate_signals(MarketData(price=close, ts=t/1000), [], 100000)
    S-->>L: signals (same guard pipeline as live)
    L->>L: simulate fill at close, apply 0.035%/side taker fee
    L->>S: on_trade_executed (adaptive TP into RM)
  end
  L-->>BC: List[TradeRecord]
  BC->>MET: compute_metrics(trades, days)
  BC->>BC: print side-by-side vs DCOvershoot baseline + guard stats
```

**Key facts (all `Verified`):**
- The adaptive backtest uses a **hand-rolled loop** `run_strategy_on_candles` (`backtest_compare.py:22`), **not** `backtesting/engine.py`. The `BacktestConfig, BacktestEngine` import at `backtest_compare.py:15` is **dead**.
- One `generate_signals` call per candle **close** — no intrabar high/low, so SL/TP fire on close only. Live uses fine-grained ticks. (`Inferred` divergence, strong.)
- Fee model: **0.035% per side** (`taker_fee_pct=0.00035`, hardcoded `backtest_compare.py:32`), duplicated from `engine.py:27`. No slippage, funding, partial fills, or rejects.
- The loop **does not capture MFE/MAE** (never reads water marks), so `max_equity_drawdown_usd` is degenerate for adaptive runs (`Verified`).
- All guards run in backtest because they live inside `generate_signals`; `get_status()` guard summary uses **wall-clock `time.time()`** for regime/loss-streak reporting (`dc_adaptive_strategy.py:433,440`), a reporting-only divergence from simulated time.
- This same hand-rolled loop is now the shared backtest engine for **four** families: `dc_adaptive`, `archon`, `dc_trend_adaptive`, `dc_vol_adaptive`. (`Verified`)

### 4.3 Forward-observation / replay mode (`Verified`)

`forward_observer/` is a **counterfactual optimizer that places no orders**:
1. `seed_from_bq` replays N hours (default 24) of per-minute BigQuery tick buckets (MIN/MAX as two ticks/min) through `ForwardObserver.process_tick` to warm DC state (`cli.py:88-126`; BQ table `` `{project}.{dataset}.ticks` `` via `exit_tuner/bq_ticks.py:68-98`).
2. It then streams live Hyperliquid `trades` (not `allMids`) for M hours (`ws_client.py:40-43`), feeding the same `process_tick`.
3. Every entry opens one watcher per forward window (`forward_tracker.py`), accumulating MFE/MAE along a sampled path.
4. `scorer.score_all_configs` sweeps `(threshold × window × SL × TP)` using `exit_tuner.optimizer.simulate` and ranks by net P&L; un-triggered entries are scored as flat-but-fee-charged (`scorer.py:63-73`).
5. Output is a text report that prints a suggested `adaptive_bridge` launch command (`cli.py:207-220`). No production module imports forward_observer. (`Verified`)

It uses **its own DC engine** (`forward_observer/dc_engine.py:44`), a symmetric single-threshold reimplementation — see §5.4.

### 4.4 Stack A (grid engine) — for contrast (`Verified`)

`run_bot.py` discovers the first `active: true` YAML in `bots/` (`:131-152`), converts it, and runs `TradingEngine`. `_convert_config` **hardcodes `"type":"basic_grid"`** (`:106`) and never reads the YAML `strategy:` section, so the engine can only ever run `BasicGridStrategy`. Worse, `EnhancedBotConfig._dict_to_dataclass` ends in `cls(**data)` (`enhanced_config.py:401`), which raises on unknown keys — so `btc_dc_forecast.yaml` and `btc_dc_overshoot.yaml` (which carry `strategy:` and `exchange.leverage`) **fail to load entirely**. Only `btc_conservative.yaml` parses. DC Adaptive is absent from this stack. (`Verified`)

### 4.5 Config-default drift (`Verified`)

Three different "defaults" exist for the same parameters:

| Parameter | `DESIGN.md` table | `config.py` dataclass default | `adaptive_bridge` CLI default |
|---|---|---|---|
| trade threshold | 0.015 | `dc_thresholds=[(0.001,0.001)]` (`config.py:18-20`) | `--threshold 0.015` (`:118`) |
| initial SL | 0.02 | `initial_stop_loss_pct=0.003` (`config.py:23`) | `--sl-pct 0.02` (`:126`) |
| default TP | 0.005 | `initial_take_profit_pct=0.002` (`config.py:24`) | `--tp-pct 0.005` (`:130`) |

The `config.py` dataclass defaults are effectively placeholders; live behaviour is governed entirely by CLI flags, which the bridge injects into the config dict (`:702-735`). Anyone constructing `DCAdaptiveConfig()` directly (e.g. a future caller) would get the small placeholder thresholds, not the documented ones. (`Verified`)

---

## 5. Directional Change implementation

### 5.1 Canonical detector — `LiveDCDetector` (`Verified`)

- **Location:** `strategies/dc_forecast/live_dc_detector.py:64`; algorithm `_update_snapshot` at `:120-282`; per-threshold state `TrendSnapshot` at `:22-61`.
- **Provenance:** docstring states it is **copied verbatim** from the Apache Beam pipeline `components/dataflow-components/.../directional_change_streaming.py` lines 184-338, to avoid a Beam dependency (`:1-13,117-119`). So the same algorithm exists in at least two repo locations.
- **Threshold representation:** a list of **`(down, up)` fraction pairs**, one `TrendSnapshot` each, keyed `"{down}:{up}"` (`:83-87`). This is the **only** DC implementation that supports **asymmetric** per-direction thresholds (`:131,210`).
- **Detection:** dual, independently-active trend machines. Down-DC fires when `max_price - price ≥ max_price*threshold_down` (`:127-132`); up-DC when `price - min_price2 ≥ min_price2*threshold_up` (`:206-211`). Running extremes `max_price`/`min_price2` (`:172-177,254-259`). Flips resolve via cross-cancellation in the overshoot sections (`:196-203,273-280`).
- **Overshoot (OSV):** normalized by threshold, measured from the confirmation (PDCC) price: `(down_pdcc_price - price)/(down_pdcc_price*threshold_down)` (`:192-194`); running max in `down_max_osv` (`:195`).
- **State maintained:** per direction — extreme price/time, `*_active`, confirmation price/time (`*_pdcc_*`), OS extreme, `*_osv_*`, `*_max_osv` (`:30-53`).
- **Output:** list of event **dicts**, `event_type ∈ {PDCC_Down, PDCC2_UP, OSV_Up, OSV_Down}` plus start/end price/time, symbol, thresholds (`:294-303`).
- **Input:** ticks, via `process_tick(price, timestamp)` (`:89`).
- **Consumers (`Verified` grep):** `dc_overshoot_strategy.py:46`, `multi_scale_strategy.py:45`, `dc_adaptive_strategy.py:51`, `dc_forecast_strategy.py:60`, `archon/strategy.py:48`, `testnet_demo.py:75`. `BacktestEngine` reaches it indirectly through `DCOvershootStrategy`.

### 5.2 Coupling (`Verified`)

DC detection is **decoupled from execution** — `LiveDCDetector` has zero exchange or SDK dependencies and consumes only `(price, timestamp)`. It **is** coupled to strategy consumption in that its output dict shape (`event_type`, `start_price`, `start_time`, `threshold_down/up`) is consumed by name across the guards (`dc_adaptive_strategy.py:129-154,393-413`). It is not coupled to live vs backtest — the same detector runs in both.

### 5.3 The four derived layers (`Verified`)

The system cleanly separates:
1. **Raw market data** — `MarketData(price, timestamp)` from WS ticks or candle closes.
2. **Derived DC events** — `LiveDCDetector` event dicts (PDCC/OSV).
3. **Derived features/measurements** — `OvershootTracker` (rolling overshoot distribution → adaptive TP), `DCIndicatorTracker` (TMV/T/R volatility indicators), `RegimeDetector` (event-rate/consistency regime label). These consume DC events, not raw prices.
4. **Trading signals** — `TradingSignal(BUY/SELL/CLOSE)` emitted by `generate_signals` after guard gating.
5. **Final trade decisions** — orders submitted by the bridge via `HyperliquidAdapter`.

### 5.4 Duplicate DC implementations (`Verified`)

There are **three independent DC detectors** with **incompatible overshoot math**, plus the verbatim Beam copy:

| Detector | Threshold | Overshoot formula | Input | Consumers |
|---|---|---|---|---|
| `LiveDCDetector` (`dc_forecast/live_dc_detector.py:64`) | asymmetric `(down,up)` pairs | normalized by threshold from PDCC | ticks | 6 live strategies + backtester |
| `DCEngine` (`forward_observer/dc_engine.py:44`) | symmetric single fraction | **none** (entry signals only) | ticks | forward_observer |
| `ScalingLawsAnalyzer` (`scaling_laws/analyzer.py:127`) | symmetric single fraction | `|os_end-dc_end|/dc_end` (fraction of conf price) | candles | scaling_laws CLI |
| Beam `directional_change_streaming.py` | (source of #1) | — | stream | Dataflow pipeline |

None import the others; each defines its own state dataclass and update loop. `exit_tuner/` computes MFE/MAE excursions, **not** DC events (correctly scoped out). This is a genuine reimplementation cluster, not shared code — consolidation would need a parameterized core (symmetric/asymmetric threshold, pluggable overshoot metric, tick/candle source). (`Verified`)

---

## 6. Adaptive strategy behaviour (`dc_adaptive_strategy.py`)

`DCAdaptiveStrategy(TradingStrategy)` (`:36`) reuses `LiveDCDetector` + `TrailingRiskManager` and **reimplements its own orchestration** — it does **not** wrap `DCOvershootStrategy` (contrary to prior notes). The `generate_signals` pipeline (`:114-328`) runs, per tick:

**Step 1 — detect.** `self._detector.process_tick(price, ts)` (`:125`).
**Step 2 — route.** Each event keyed by threshold. Sensor-threshold events feed `RegimeDetector.record_event` (`:141-145`); trade-threshold events feed `OvershootTracker` and `DCIndicatorTracker`, and queue for entry (`:147-154`). A telemetry callback fires per event (`:134-138`).
**Step 3 — exits.** `TrailingRiskManager.update(price, ts)` (`:157`); any CLOSE records the result into `LossStreakGuard` (`:161-170`).
**Step 4 — entries.** For each trade-level PDCC event, apply guards in order and emit at most one signal per tick (`:173-326`).

### 6.1 Guard-by-guard

| # | Guard | File / class | Inputs & state | Trigger / effect | Config (default) |
|---|---|---|---|---|---|
| 0 | **Direction filter** | inline (`dc_adaptive_strategy.py:190-224`) | `direction_filter ∈ {both,long,short}` | Blocks the disallowed side; if a position is open in the allowed side, emits `CLOSE` on the opposing DC (no reverse) | `direction_filter="both"` (`config.py:55`); CLI `--long-only/--short-only` |
| 1 | **R volatility gate** | `DCIndicatorTracker` (`dc_indicator_tracker.py:25`) | TMV/T/R from consecutive DC extremes; rolling deque `r_window_size` | If `mean_r < r_min_entry` → skip entry (`:228-235`). **Disabled by default** (`r_min ≤ 0` ⇒ always enter, `dc_indicator_tracker.py:116-120`) | `r_min_entry=0.0`, `r_window_size=20` (`config.py:49-50`) |
| — | **RegimeDetector** | `regime_detector.py:16` | sensor event (ts,dir) window | **Logging/telemetry only.** `should_trade()` exists (`:76-79`) but is **never called**; `_skipped_choppy` is never incremented yet still reported (`:105,430,1220,1237`) | `lookback=600, choppy_rate=4.0, trending=0.6` |
| 2 | **Adaptive TP** | `OvershootTracker` (`overshoot_tracker.py:17`) | rolling overshoot deque `os_window_size` | `adaptive_tp = max(p50(overshoots)*tp_fraction, min_tp)`; falls back to `default_tp` below `min_samples` (`:50-60`). Applied in `on_trade_executed` by temporarily swapping `TrailingRiskManager._tp_pct` (`:356-361`) | `os_window_size=20, os_min_samples=5, tp_fraction=0.4, min_tp_pct=0.003, default_tp_pct=0.005` (`config.py:38-42`) |
| 3 | **Loss-streak circuit breaker** | `LossStreakGuard` (`loss_streak_guard.py:16`) | consecutive-loss counter, cooldown-until | After `max` losses, cooldown `= base*consecutive_losses` (escalating); resets on any win (`:33-57`). Blocks entries while cooling (`:238-244`) | `max_consecutive_losses=3, base_cooldown_seconds=300` (`config.py:45-46`) |

### 6.2 Position, reversal, cooldown, sizing (`Verified`)

- **Single position** (`max_open_positions=1`); a same-direction DC while in position is skipped (`:250-257`).
- **Reversal** (`allow_reversals=True`, default): opposing DC while in position closes and flips atomically, combining sizes (`:268-284`). With `--no-reversal` the opposing signal is skipped and the position held (`:260-266`) — the memory-confirmed "patient" winning behaviour.
- **Cooldown** `cooldown_seconds` (bridge sets 10) between non-reversal entries (`:279-280`).
- **Sizing** is fixed notional: `position_size_usd / price` (`:283`); compounding is a **bridge-level** override that rescales `position_size_usd` from live equity before each entry (`adaptive_bridge.py:1030-1062`).
- **Adaptive TP applied only at fill:** `on_trade_executed` swaps TP into the RM (`:356-361`). **SL is never adapted** — this asymmetry (adaptive TP shrinks, fixed SL stays wide) is exactly the "patient" degradation the `dc_vol_adaptive` `RiskCoupler` was built to fix.

### 6.3 Cousins (`Verified`)

Linear inheritance: `DCAdaptiveStrategy` → `DCTrendAdaptiveStrategy` → `DCVolAdaptiveStrategy`. Both are thin overlays; the entire detector/guard stack comes from `super().__init__`.

- **`dc_trend_adaptive`** adds `PriceMomentumFilter` (`trend_direction_filter.py:21`): bias = `(newest-oldest)/oldest` over a 12h tick-price window; blocks/reduces/allows counter-trend entries and can close-on-trend-flip (`config.py:14-33`). Has its **own live bridge** `trend_bridge.py` that **reuses `adaptive_bridge`'s helpers wholesale** (`create_adapter`, `execute_signal`, backstops, reconciliation) and its own raw WS loop.
- **`dc_vol_adaptive`** adds `VolatilityBandSelector` (R-percentile → pick a DC threshold band from `[0.015,0.02,0.03,0.05]`), `ChangeDetector` (R-spike/collapse/trend-flip protective close), and **`RiskCoupler`** (`sl = clamp(sl_fraction*tp, min_sl, tp)`, enforcing reward:risk ≥ 1). It rewrites `dc_thresholds` to all bands before `super().__init__` so the inherited detector tracks every band at once. **No live bridge / no `__main__`** — backtest-only.
- **Duplication smell:** all three re-type the Step 1–4 tick-routing loop inline instead of calling `super().generate_signals()`, so the scaffold is copy-pasted across the family (~90-95% shared otherwise). (`Verified`)

---

## 7. Risk management

Risk controls on the **DC Adaptive live path**, by category. "Status" is relative to that path.

### 7.1 Risk-control matrix

| Category | Control | Location | Status |
|---|---|---|---|
| **Pre-trade** | Mainnet confirmation prompt (`--yes` to skip) | `adaptive_bridge.py:682-699` | `Verified` Fully implemented |
| Pre-trade | R volatility gate | `dc_indicator_tracker.py:108-120` | `Verified` Implemented; **disabled by default** (`r_min_entry=0`) |
| Pre-trade | Loss-streak cooldown | `loss_streak_guard.py` | `Verified` Fully implemented |
| Pre-trade | Regime "choppy" block | `regime_detector.py:76` | `Verified` **Configured but unused** — never called |
| Pre-trade | Balance/notional/max-position guard before order | — | `Not found` — **Missing** on adaptive path |
| **Entry** | Direction filter (long/short-only) | `dc_adaptive_strategy.py:190-224` | `Verified` Fully implemented |
| Entry | Entry cooldown | `dc_adaptive_strategy.py:279` | `Verified` Fully implemented |
| Entry | Single-position cap | `dc_adaptive_strategy.py:250-257` | `Verified` Fully implemented |
| **Position sizing** | Fixed USD notional / price | `dc_adaptive_strategy.py:283` | `Verified` Fully implemented |
| Position sizing | Compounding from live equity | `adaptive_bridge.py:1030-1062` | `Verified` Fully implemented (opt-in) |
| Position sizing | `max_position_size_usd` (= size×4) | `config.py:22`, `adaptive_bridge.py:707` | `Verified` **Configured but unused** — never enforced |
| Position sizing | Reward:risk coupling (SL from TP) | `dc_vol_adaptive/risk_coupler.py` | `Verified` — **only in `dc_vol_adaptive`**, not in base/live |
| **In-trade** | Trailing SL ratchet (profit-only) | `trailing_risk_manager.py:211-256` | `Verified` Fully implemented |
| In-trade | Fixed TP (primary exit) | `trailing_risk_manager.py:207-241` | `Verified` Fully implemented |
| In-trade | Adaptive TP (overshoot p50) | `overshoot_tracker.py:50-60` | `Verified` Fully implemented |
| In-trade | `min_profit_to_trail` gate | `trailing_risk_manager.py:213,245` | `Verified` Fully implemented |
| **Exit** | Software SL/TP → CLOSE signal | `trailing_risk_manager.py:204-241` | `Verified` Fully implemented |
| Exit | Exchange backstop SL (trigger, reduce-only) | `adaptive_bridge.py:331-389` | `Verified` Fully implemented |
| Exit | Exchange backstop TP (trigger, reduce-only) | `adaptive_bridge.py:403-461` | `Verified` Fully implemented |
| Exit | Backstop cancel on close/reversal | `adaptive_bridge.py:1016-1027` | `Verified` Fully implemented |
| Exit | Close-on-trend-flip | `dc_trend_adaptive_strategy.py:114-149` | `Verified` — cousins only |
| **Account-level** | Max drawdown circuit breaker | `core/risk_manager.py:197` | `Verified` — **Stack A only**, not on adaptive path |
| Account-level | Position-size reduce | `core/risk_manager.py:237` | `Verified` — **Stack A only** |
| **Operational** | Reconnect state reconciliation | `adaptive_bridge.py:475-571` | `Verified` Fully implemented |
| Operational | Reduce-only on all closes | `adapter.py:700`, `adaptive_bridge.py:607` | `Verified` Fully implemented |
| Operational | ±1% slippage cap (IOC) | `adapter.py:322,690` | `Verified` Fully implemented |
| Operational | Min-size floor / precision rounding | `adapter.py:134-166,315-317` | `Verified` Fully implemented |
| Operational | Order idempotency / dup-order prevention | — | `Not found` — **Missing** |
| Operational | Rate-limit / retry handling | — | `Not found` — **Missing** in adapter |
| Operational | Partial-fill handling | — | `Not found` — **Missing** (`OrderStatus.PARTIALLY_FILLED` defined, never produced) |

### 7.2 Duplicated / divergent risk logic (`Verified`)

Similarly-named risk controls exist in **four** places with **no shared implementation**:
1. **`core/risk_manager.py`** — `StopLossRule`/`TakeProfitRule`/`DrawdownRule`/`PositionSizeRule` (Stack A only; SL rule has an `abs()` bug that fires on gains too, `risk_manager.py:119-124`).
2. **`trailing_risk_manager.py`** — the actual SL/TP/trailing engine used by all DC strategies.
3. **`adaptive_bridge.py`** — exchange backstop SL/TP trigger orders.
4. **`adapter.py`** — min-size, slippage, reduce-only, price rounding.
5. **`risk_coupler.py`** — SL-from-TP coupling, only in `dc_vol_adaptive`.

The adaptive path deliberately bypasses `core/risk_manager.py` entirely; SL/TP live in the strategy + bridge, while the engine's rule-based risk manager governs only the grid stack. There is no single authority for "what is the stop loss."

---

## 8. Component boundaries, dependencies & responsibilities

### 8.1 Dependency & responsibility table

| Module | Public responsibility | Main symbols | Inputs → Outputs | Owns mutable state | Side effects | Called by | Calls |
|---|---|---|---|---|---|---|---|
| `dc_adaptive/adaptive_bridge.py` | Live orchestration for one bot | `main`, `create_adapter`, `execute_signal`, `reconcile_on_reconnect`, `place_backstop_*` | CLI+env → orders+telemetry | tick/trade counters, backstop OIDs, trade_id | WS I/O, REST orders, telemetry, stdout | shell/screen | strategy, adapter, telemetry, HL SDK |
| `dc_adaptive/dc_adaptive_strategy.py` | Signal generation + guard orchestration | `DCAdaptiveStrategy.generate_signals/on_trade_executed` | `MarketData` → `List[TradingSignal]` | detector, guards, trailing RM, counters, last-DC price/dir | logging | bridge, backtest loop | detector, 4 guards, trailing RM |
| `dc_forecast/live_dc_detector.py` | DC event detection | `LiveDCDetector`, `TrendSnapshot` | `(price, ts)` → event dicts | per-threshold snapshots | none | all DC strategies | — |
| `dc_adaptive/overshoot_tracker.py` | Adaptive TP from overshoot p50 | `OvershootTracker` | overshoot magnitudes → TP % | rolling deque | none | strategy | — |
| `dc_adaptive/dc_indicator_tracker.py` | TMV/T/R volatility indicators (R gate) | `DCIndicatorTracker` | extreme points → `(tmv,t,r)` | rolling deques, prev extreme | none | strategy | — |
| `dc_adaptive/loss_streak_guard.py` | Circuit breaker | `LossStreakGuard` | trade results → allow/block | streak counter, cooldown | none | strategy | — |
| `dc_adaptive/regime_detector.py` | Regime label (logging only) | `RegimeDetector` | sensor events → label | event window | none | strategy (telemetry) | — |
| `dc_overshoot/trailing_risk_manager.py` | SL/TP/trailing exits + MFE/MAE | `TrailingRiskManager` | `(price, ts)` → CLOSE signals | side, entry, SL/TP, water marks | none | DC strategies | — |
| `exchanges/hyperliquid/adapter.py` | Order/position/account REST | `HyperliquidAdapter` | `Order`/queries → OIDs/`Position` | clients, precision caches | REST, signing, `print` | bridges, engine | HL SDK, `hl_meta` |
| `interfaces/strategy.py`,`interfaces/exchange.py` | Domain contracts | `TradingStrategy`,`ExchangeAdapter`,`Order`,`MarketData`,`TradingSignal` | — | — | none | everything | — |
| `telemetry/collector.py` | Append-only observability | `TelemetryCollector`,`NullCollector` | events → NDJSON/GCS/BQ | per-table buffers, seqs | GCS/BQ/disk I/O | bridges | google-cloud SDKs |
| `backtesting/engine.py` | Candle backtest (overshoot/multiscale) | `BacktestEngine` | candles → `BacktestResult` | per-run position dict | none | sweep, CLI | `DCOvershootStrategy` |
| `forward_observer/*` | Counterfactual replay optimizer | `ForwardObserver`,`DCEngine`,`ForwardTracker`,`scorer` | BQ+WS → ranked configs | DC/tracker state | BQ read, WS read, disk | CLI | `exit_tuner` |
| `core/engine.py` | Grid-bot orchestration (Stack A) | `TradingEngine` | config → orders | positions, orders, pnl(=0) | REST, WS | `run_bot` | risk_manager, market_data, grid |
| `core/risk_manager.py` | Rule-based risk events (Stack A) | `RiskManager`, rules | positions/metrics → `RiskEvent` | rule list, unbounded history | none | engine | — |

### 8.2 Dependency-direction observations (`Verified`)

- **Ports are respected on the read side.** Strategies depend only on `interfaces/` dataclasses (`MarketData`, `TradingSignal`), not on the adapter — a clean port. (`Verified`)
- **The bridge violates the port on the write side.** `adaptive_bridge.execute_signal` and the backstop helpers call `adapter.exchange.order(...)` and import `hyperliquid.utils.signing` **directly** (`:337,578,601`), bypassing the `ExchangeAdapter.place_order` abstraction and hardcoding HL SDK specifics into the bridge. So business orchestration is mixed with exchange infrastructure. (`Verified`)
- **Cross-strategy coupling.** `trend_bridge.py` imports concrete helpers from `adaptive_bridge` (`create_adapter`, `execute_signal`, `PRICE_WS_URL`, …). A change to `adaptive_bridge`'s helpers ripples into the trend bridge. (`Verified`)
- **Backtest logic forked from library.** `backtest_compare.run_strategy_on_candles` duplicates `BacktestEngine`'s fill/fee math; a fee/fill change in `engine.py` will silently not propagate. (`Verified`)
- **No circular imports found.** The graph is a DAG: `interfaces` ← guards/detector ← strategy ← bridge. (`Verified`)
- **Adapter address inconsistency** (see §9): position/account queries resolve `vault→account→wallet`, but `cancel_order`/`get_order_status`/`get_open_orders`/`get_user_fills`/`get_balance` use the API `wallet.address` directly — a latent correctness gap for delegated/sub-account setups. (`Verified` — `adapter.py:370,416,516,579,243`.)

---

## 9. Software-pattern assessment (`Verified`)

| Pattern | Where | Assessment |
|---|---|---|
| **Strategy** | `TradingStrategy` ABC + `DCAdaptiveStrategy`/`DCOvershoot`/grid | Clean on the interface; **partial** in practice — Stack A hardcodes `basic_grid` so the factory's polymorphism is unused there (`run_bot.py:106`). |
| **Adapter** | `HyperliquidAdapter(ExchangeAdapter)` | Real adapter, but **leaky** — bridges bypass it and call the wrapped SDK directly. |
| **Port / interface** | `interfaces/exchange.py`, `interfaces/strategy.py` | Clean dataclass/ABC ports; respected for reads, bypassed for order writes. |
| **Factory** | `strategies.create_strategy`, `exchanges.create_exchange_adapter` | Present and used by the engine; **unreachable** for DC via `run_bot`. |
| **Dependency injection** | Guards/detector/trailing RM injected into `DCAdaptiveStrategy.__init__` | Clean, constructor-based, testable. |
| **Observer / callback** | `set_dc_event_callback` → telemetry (`dc_adaptive_strategy.py:110`) | Clean single-callback observer. |
| **State machine** | `TrendSnapshot` (DC), `LossStreakGuard`, `TrailingRiskManager` | Clear implicit state machines; `LiveDCDetector` dual-machine is the most complex. |
| **Template method** | Cousins subclass `DCAdaptiveStrategy` | **Nominal only** — they re-type `generate_signals` rather than overriding hook points, so inheritance shares state but not control flow. |
| **Repository** | telemetry write path (NDJSON→GCS→BQ) | Write-only; **no read/repository** side — not a true repository. |
| **Event-driven** | WS message loop → strategy → orders | Present within a process; no cross-process eventing. |
| **Plugin** | strategy registry `STRATEGY_REGISTRY` | Nominal; DC entries registered but not launchable via the engine entry point. |

No patterns are recommended here that the code does not already exhibit.

---

## 10. Reliability & operational behaviour

Assessed on the **DC Adaptive live path** unless noted.

| Concern | Behaviour | Evidence | Verdict |
|---|---|---|---|
| WS disconnect/reconnect | Reconnect-immediately loop; JSON heartbeat every 25s; library ping 20s; on reconnect runs `reconcile_on_reconnect` | `adaptive_bridge.py:881-934,1186-1206,475-571` | `Verified` robust for the price feed |
| Reconciliation | 4 scenarios (both/strategy-only/neither/exchange-only); clears strategy state if exchange flat, updates water marks | `adaptive_bridge.py:475-571` | `Verified` — but only reconciles **position existence**, not guard state |
| Duplicate/missing/out-of-order data | Latest-mid only; no sequence/dedup; trades lost during disconnect gaps (forward_observer) | `adaptive_bridge.py:951-956`; `ws_client.py:68-73` | `Not found` dedup/ordering guards |
| Exchange API errors | Broad `try/except` around `execute_signal` and each helper; logs and returns False | `adaptive_bridge.py:643-645`; `adapter.py` | `Verified` caught, `Inferred` some silently swallowed |
| Rate limits | None | `adapter.py`, `endpoint_router.py` | `Not found` — **Missing** |
| Order rejection | `place_order` raises on non-ok; close logs and returns False | `adapter.py:355`; `adaptive_bridge.py:621-623` | `Verified` reactive only |
| Partial fills | Enum value exists, never produced; parser reads only `resting`/`filled` | `adapter.py:345-353` | `Not found` — **Missing** |
| Position reconciliation | Yes, on reconnect (see above) | — | `Verified` |
| Process restart / recovery | Fresh process = all guard state reset; only exchange position is re-detected | `adaptive_bridge.py` (no load path) | `Verified` — **no recovery of R/overshoot/loss-streak windows** |
| State persistence | None — all in-memory; telemetry is append-only, not a state store | `collector.py` (no read path) | `Verified` — **Missing** |
| Idempotency / dup-order prevention | Order id is `bridge_{ms}` timestamp, not a client-order-id honoured by the exchange; no dedup | `adaptive_bridge.py:628` | `Not found` — **Missing** |
| Exceptions | Per-message loop continues; telemetry never raises (exception-isolated) | `collector.py:164-208` | `Verified` |
| Graceful shutdown | `CancelledError` → SESSION_END, `strategy.stop()`, `adapter.disconnect()`; **positions left open** | `adaptive_bridge.py:1201-1280` | `Verified` |
| Telemetry blocking | Non-tick buffers size 1 ⇒ **synchronous GCS PUT on the trading thread**; no client timeout | `collector.py:45-53,180-183,259` | `Verified` — can stall (not crash) the loop under GCS latency |
| Logging/metrics | Rich stdout logs; telemetry to 7 BQ tables | throughout | `Verified` |
| VM/process failure recovery | Relaunch under screen; no automatic restart, no state resume | operational | `Verified` — manual |

**The single greatest reliability gap** is the combination of (a) no persisted strategy state and (b) no order idempotency: a crash between `execute_signal` success and `on_trade_executed`/backstop placement leaves the exchange holding a position the restarted process knows nothing about beyond the coarse reconciliation, and the guard windows that shape sizing/exits start from zero. (`Inferred`, strong.)

---

## 11. Current architecture vs future product delivery

Keep the trading/research core and any future customer-delivery layer strictly separate. This section only identifies **candidate stable boundaries** — it does **not** design a multi-tenant platform.

### 11.1 (A) Core trading/research surfaces that could become stable outputs

These are already strategy-independent or nearly so, and are the natural extraction points **later, only if business need justifies it**:

| Candidate output | Where it exists today | Stability |
|---|---|---|
| **Normalized market events** (`MarketData` ticks) | `interfaces/strategy.py:39`; produced by WS loops | Strategy-independent; clean boundary |
| **Directional Change events** (PDCC/OSV dicts) | `LiveDCDetector` output | Strategy-independent — but **3 divergent producers** must be unified first (§5.4) |
| **Overshoot measurements** | `LiveDCDetector` OSV + `OvershootTracker`/`ScalingLawsAnalyzer` distributions | Partly strategy-independent; overshoot **formula differs by module** — normalize before exposing |
| **DC indicators (TMV/T/R)** | `DCIndicatorTracker` | Strategy-independent volatility analytics |
| **Scaling-law fits** | `scaling_laws/` | Fully strategy-independent research output |
| **Telemetry event stream** (7 BQ tables) | `telemetry/` | Already an append-only event log with a stable-ish schema; a natural delivery substrate |

### 11.2 (B) Delivery-layer concerns — **not present today, do not build yet**

Authentication (beyond a single private key), tenancy, entitlements, per-customer config, billing, subscriptions, Pub/Sub topics, usage tracking: **`Not found`** anywhere in the codebase. The only auth is `key_manager.py` resolving one wallet key. (`Verified`)

### 11.3 What must remain private (strategy-specific)

Guard internals and their tuning — `OvershootTracker` TP calibration, `DCIndicatorTracker` R-gate, `LossStreakGuard`, `RegimeDetector`, `RiskCoupler`, direction/reversal logic, and all bridge execution/backstop code — are **strategy alpha** and should **never** leak into a shared feature/delivery layer. The clean cut line is: **raw events + DC events + overshoot/indicator measurements** are potentially shareable; **anything that turns them into a signal or an order is private.** (`Inferred`.)

---

## 12. Architecture findings (prioritized)

### Critical

- **C1 — No persisted strategy state; guards reset on every restart.** A relaunch zeroes the R window, overshoot window, and loss-streak counter; reconciliation only checks whether an exchange position exists. Combined with no idempotency, a mid-trade crash can desync the process from the exchange. *Files:* `adaptive_bridge.py:475-571,1201-1280`; `collector.py` (no read path). (`Verified`/`Inferred`.)
- **C2 — No order idempotency / duplicate-order prevention.** Order ids are timestamps (`adaptive_bridge.py:628`); a retry-after-ambiguous-failure or a double signal could double-fill. No client-order-id dedup at adapter or bridge. (`Not found`.)

### High

- **H1 — Adapter wallet-address inconsistency.** Position/account queries use `vault→account→wallet`; cancel/order-status/open-orders/fills/balance use the API `wallet.address`. For delegated/sub-account bots this can cancel/inspect the wrong wallet's orders. *Files:* `adapter.py:370,416,516,579,243` vs `610-614,727-731`. (`Verified`.)
- **H2 — Telemetry flushes synchronously on the trading thread** with buffer size 1 for all non-tick tables and no client timeout — a slow GCS PUT stalls trading (isolated from crashes, not from latency). *Files:* `collector.py:45-53,180-183,259`. (`Verified`.)
- **H3 — Backtest fidelity gap.** Adaptive backtest is candle-close-only, no intrabar SL/TP, no slippage/funding/partial-fills/rejects, and captures no MFE/MAE — and it runs on a **forked** loop that can drift from `BacktestEngine`. Backtest results systematically understate execution risk. *Files:* `backtest_compare.py:22-125`. (`Verified`.)
- **H4 — DC detection reimplemented three ways with three overshoot formulas.** `LiveDCDetector` (canonical, itself a Beam copy), `forward_observer/dc_engine.py`, `scaling_laws/analyzer.py`. Divergent math means the "same" DC event/overshoot is not comparable across tools. *Files:* §5.4. (`Verified`.)

### Medium

- **M1 — `DESIGN.md` is stale.** Claims three guards gated by `RegimeDetector`; code has four guards and the regime detector no longer gates (`should_trade` uncalled, `_skipped_choppy` always 0 but still logged). *Files:* `dc_adaptive_strategy.py:105,226-235`; `regime_detector.py:76`; `DESIGN.md:38-64,128-153`. (`Verified`.)
- **M2 — Config-default drift across three sources** (DESIGN vs `config.py` vs CLI); constructing `DCAdaptiveConfig()` directly yields placeholder thresholds. *Files:* §4.5. (`Verified`.)
- **M3 — Order writes bypass the `ExchangeAdapter` port.** Bridges call `adapter.exchange.order(...)` and import HL signing directly, mixing orchestration with exchange infrastructure. *Files:* `adaptive_bridge.py:337,578,601`. (`Verified`.)
- **M4 — Cousins duplicate the tick-routing scaffold** (re-typed `generate_signals` instead of hook overrides), and `trend_bridge` hard-couples to `adaptive_bridge` internals. *Files:* `dc_trend_adaptive_strategy.py:66`, `dc_vol_adaptive_strategy.py:94`. (`Verified`.)
- **M5 — `SL` is never adapted while `TP` is** (base/live), producing the inverted reward:risk that degraded "patient"; the fix (`RiskCoupler`) exists only in the backtest-only `dc_vol_adaptive`. *Files:* `dc_adaptive_strategy.py:356-361`; `risk_coupler.py`. (`Verified`.)

### Low

- **L1 — `max_position_size_usd` configured but never enforced** on the adaptive path. *Files:* `config.py:22`. (`Verified`.)
- **L2 — Graceful shutdown leaves positions open** (by design) with backstop orders as the only protection until relaunch. *Files:* `adaptive_bridge.py:1201-1280`. (`Verified`.)
- **L3 — Stack A dead configuration:** two of three bot YAMLs cannot load; the engine ignores `strategy:` and always runs grid; SL rule has an `abs()` bug firing on gains. *Files:* `run_bot.py:106`; `enhanced_config.py:401`; `risk_manager.py:119-124`. (`Verified`.)
- **L4 — `positions`/`balance` passed to `generate_signals` are ignored;** the strategy trusts its own `TrailingRiskManager` state rather than exchange truth. *Files:* `dc_adaptive_strategy.py:114-116`. (`Verified`.)
- **L5 — Telemetry `_date_str` frozen at construction;** long multi-day sessions write all data under the start date. *Files:* `collector.py:129`. (`Verified`.)

### What is structurally sound

- Guard components are small, pure, dependency-injected, and unit-tested (`tests/strategies/dc_adaptive/`). (`Verified`.)
- `interfaces/` ports are clean and honoured on the read path.
- `TrailingRiskManager` and `LiveDCDetector` are cohesive, side-effect-free, reusable primitives.
- Reconnect + reconciliation for the price feed is genuinely robust.

### What should stay in the monolith vs become an extraction point

- **Stay in-process:** strategy, guards, trailing RM, execution/backstops — latency-sensitive and strategy-private.
- **Potential later extraction (only if operational/business need justifies):** the DC-event/overshoot/indicator producers (after unifying the three implementations) and the telemetry event stream, as read-only analytics outputs behind a stable schema. Do not extract execution or guard logic.

---

## 13. Glossary

| Term | Meaning in this codebase |
|---|---|
| **DC (Directional Change)** | A confirmed price reversal of at least `threshold` from a running extreme. Emitted as `PDCC_Down`/`PDCC2_UP` events by `LiveDCDetector`. |
| **PDCC** | Point of Directional Change Confirmation — the price/time where a DC is confirmed. |
| **OSV / Overshoot** | The price extension beyond the PDCC before the next reversal. `LiveDCDetector` reports it normalized by threshold; `ScalingLawsAnalyzer` as a raw fraction. |
| **Sensor threshold** | A small DC threshold (default 0.4%) used only to feed the `RegimeDetector`; its DC events do **not** trade. |
| **Trade threshold** | The DC threshold (e.g. 1.5–3%) whose events trigger entries and feed the overshoot/R trackers. |
| **Adaptive TP** | Take-profit set to `p50(recent overshoots) × tp_fraction`, floored at `min_tp` (`OvershootTracker`). |
| **TMV / T / R** | Total price Movement, Trend duration, and time-adjusted Return (`|ΔP/P|/T`) — DC volatility indicators (`DCIndicatorTracker`); R is the (default-off) entry gate. |
| **Regime** | `trending`/`choppy`/`neutral`/`quiet` label from sensor-event rate + directional consistency. **Logging only.** |
| **Loss-streak guard** | Escalating cooldown after N consecutive losing trades. |
| **Reversal** | An opposing DC while in a position; by default closes+flips atomically. `--no-reversal` holds instead. |
| **Backstop SL/TP** | Exchange-side reduce-only trigger orders placed after entry as crash protection, distinct from the software trailing SL/TP. |
| **Trailing RM** | `TrailingRiskManager` — the SL/TP/trailing-stop engine; TP fixed, SL ratchets only in profit. |
| **Bridge** | A standalone async script (`*_bridge.py`) that wires WS prices → strategy → adapter for one live bot. |
| **Stack A** | The `run_bot.py` → `core/engine.py` grid-bot path; separate from the DC bridges. |
| **Forward observer** | A counterfactual optimizer that replays BQ ticks + live trades to score parameter grids without trading. |
| **MFE / MAE** | Maximum Favorable / Adverse Excursion — best/worst unrealized move during a trade. |
| **Delegation vs vault** | Delegation = API wallet trades for a main wallet (`account_address`); vault = orders routed to an isolated sub-account (`vault_address`). |

---

*End of audit. No production code was modified. Where documentation conflicted with code, the code was treated as the current implementation and the discrepancy reported (see M1, M2).*
