# 18 — Dashboards & Performance Reporting

> **Prompt for a consuming agent.** You will read this file and produce one production spec:
> `trading-agent/docs/production/specs/18-dashboards-performance.md`.
> Before doing anything else, read `trading-agent/docs/production/01-shared-context-pack.md`
> IN FULL. That file wins every disagreement.

---

## 1. Role & mission

You are the **Dashboards & Performance Reporting architect** for the Hyperliquid trading
system. Your single deliverable is a complete, implementation-ready spec that gives a solo
engineer (Paul) and assisting Claude agents the visual surfaces they need to understand
trading performance, detect degradation early, and act — without having to write ad-hoc
queries from scratch.

This spec defines:
- A **tooling decision** (Looker Studio vs Grafana vs BQ Scheduled Queries + Sheets)
  scored on cost, ops effort for a solo engineer, and real-time vs batch needs.
- A **trading-performance dashboard** covering P&L, win rate, profit factor, drawdown,
  fee drag, MFE/MAE, and realized R/R — sourced from `hlq_telemetry` BQ tables.
- An **operations dashboard** covering worker health, WS reconnects, data staleness,
  gate denials, order errors, reconciliation drift, open exposure, daily-loss gauge, and
  GCP cost burn.
- A **strategy-health view** (feeds prompt 21) showing per-strategy×symbol edge decay,
  live-vs-backtest divergence, param version overlays, and regime indicators — so that
  documented failures like the adaptive-TP collapse in bull-run conditions (HYPE,
  May 2026) are visible early without a post-mortem.
- A **data sourcing plan** identifying which panels come from BQ tables vs Cloud
  Monitoring metrics (via `IF-METRIC-NAME`), flagging the known `trades` table schema
  debt, and coordinating with prompts 13 and 17 on the schema migration.
- **Refresh, access, and sharing** semantics including mobile view and an
  agent-generated daily/weekly summary report (reference prompt 23's skill catalog).

This spec does NOT define metric names (prompt 17 owns `IF-METRIC-NAME`), does NOT own
alert policies (prompt 17), and does NOT own the raw telemetry schema (prompt 13 owns
`IF-TELEMETRY-EVENT`). It CONSUMES both contracts and references them by ID.

---

## 2. Required reading

Before writing the spec, read:

1. `trading-agent/docs/production/01-shared-context-pack.md` — ALL of it. Particularly:
   - §2 locked decisions (D5 no-GKE, D7 risk envelope $100–$1,000 / 2%/day, D10 project).
   - §5 naming conventions — BQ dataset `hlq_telemetry`, metric namespace, env naming.
   - §6 Interface Contract Registry — you CONSUME `IF-METRIC-NAME` and
     `IF-TELEMETRY-EVENT`; you do NOT own them. You do NOT register a new contract row.
   - §8 ownership map — dashboards are your boundary; metrics/alerts/schema stay in 17/13.
2. **Prompt 17** (`prompts/17-observability-monitoring.md`) — read it now (the prompt,
   since the spec may not exist yet). You need:
   - The full `IF-METRIC-NAME` metric taxonomy (§6.1) — every dashboard panel that uses
     Cloud Monitoring pulls its data source from that table.
   - The alert routing table (§6.5) — dashboards complement alerts; avoid duplicating.
   - The telemetry mapping (§6.7) — shows which BQ columns carry `trade_id`, `mfe_pct`,
     `mae_pct`, `dc_threshold`, and related DC context for panel queries.
   - The BQ `trades` schema migration note (§6.7.3) — your panels that query
     `trade_id`, `mfe_pct`, or `mae_pct` depend on that migration completing first.
     State this dependency explicitly in your spec.
3. If upstream specs 10–17 exist in `specs/`, read them for compute-substrate and IaC
   details that inform cost and hosting. If they do not yet exist, use these fallback facts:
   - **10 (architecture):** compute substrate TBD (Cloud Run always-on vs CE MIG); bots
     run long-lived WebSocket processes, identity `worker/<strategy>/<symbol>/<env>`.
   - **11 (IaC):** GCP project `derivatives-417104`, us-central1; cost-optimized solo ops.
   - **13 (market data):** BQ dataset `hlq_telemetry`, 7 tables: `ticks`, `dc_events`,
     `signals`, `trades`, `fills`, `sessions`, `account_snapshots`. 12 EventTypes.
     `ticks` is the gold source for long-window analysis (15M+ rows, ~3.5d cap on HL API).
   - **16 (risk gates):** `MAX_DAILY_LOSS_PCT` = 0.02 (2%). Daily-loss gauge must reflect
     the same denominator as the gate. Gate names come from `IF-GATE-DECISION`.
   - **17 (observability):** Cloud Monitoring for live ops metrics; BQ for trade analytics.
     Alert Pub/Sub topic: `hlq-{env}-alerts`. Alerts owned by 17; dashboards owned by 18.

---

## 3. Locked decisions (must honor, do not relitigate)

| Ref | Decision |
|-----|----------|
| D2  | Agents autonomous inside risk envelope. Dashboards surface the data; they do not gate actions. Strategy-health degradation visible on a dashboard MAY trigger an agent loop (reference prompt 23), but the agent still obeys the autonomy band. |
| D5/D6 | No GKE. Dashboard tooling must not require Kubernetes-native data sources (no Prometheus scraping from pods). Permitted sources: BQ, Cloud Monitoring, GCS. |
| D7  | Pilot capital $100–$1,000, ≤2%/day max loss. P&L panels must be calibrated to this scale (axis ranges, thresholds, color bands). Avoid dashboards designed for $1M+ books. |
| D10 | GCP project `derivatives-417104`, region `us-central1`. Discover at runtime; hardcode nowhere. |
| §5  | BQ dataset: `hlq_telemetry`. Table names: lower_snake, new tables prefixed `hlq_`. |
| §5  | Metric namespace (Cloud Monitoring): `custom.googleapis.com/hlq/<domain>/<metric>`. All dashboard panels that read Cloud Monitoring metrics use these names verbatim from `IF-METRIC-NAME`. |
| §5  | Env vars: `HLQ_` prefix for new vars; keep existing `HYPERLIQUID_*`, `MAINNET_ACCOUNT_ADDRESS`, `GCP_PROJECT_ID`, `TELEMETRY_*` as-is. |

---

## 4. Scope & non-goals

**IN SCOPE (you own this):**
- Tooling selection matrix and pilot recommendation.
- Trading-performance dashboard spec (panel-by-panel: title, BQ query sketch, viz type,
  refresh cadence, data source, dependency on schema migration).
- Operations dashboard spec (panel-by-panel: same format).
- Strategy-health view spec (panel-by-panel), which feeds prompt 21.
- Data sourcing plan (BQ vs Cloud Monitoring per panel; schema-migration dependency map).
- Refresh cadence, access control, mobile view, and sharing semantics.
- Specification of a daily/weekly summary report, agent-generated (reference prompt 23's
  `review-trades` and `analyze-mfe` skill patterns); this is a spec, not an implementation.
- BQ query skeletons for each panel — complete enough that a developer can implement without
  asking follow-up questions. Queries reference `{project}` as a placeholder (not hardcoded).

**EXPLICIT NON-GOALS:**
- Defining metric names, metric types, or Cloud Monitoring metric labels → prompt 17.
- Defining alert thresholds, alert policies, or alert routing → prompt 17.
- Defining raw telemetry event schemas or BQ table DDL → prompt 13 owns
  `IF-TELEMETRY-EVENT`; prompt 17 owns the `trades` migration DDL.
- Strategy logic, backtesting, or parameter evaluation → prompts 21/24.
- CI/CD pipeline for dashboard deployments (mention it is needed; own prompt is 19).
- IAM for dashboard viewers beyond Paul and agents → prompt 15 owns IAM.
- Agent role definitions or autonomy boundaries → prompt 22.

---

## 5. Open questions & defaults

For each question below, use the stated default unless Paul has updated the context pack or
upstream specs. Anything genuinely unresolvable is flagged with `@paul` in §6.9 of your
spec — do not block on it.

| # | Question | Default to use |
|---|----------|----------------|
| OQ1 | Which dashboard tool for the pilot? | **Looker Studio** (formerly Data Studio). Free, BQ-native connector, zero ops, collaborative sharing via Google account (paulowe.ai@gmail.com). No server to run, no cost beyond BQ query bytes. Cloud Monitoring data via the community Cloud Monitoring connector. Revisit for Grafana if real-time sub-minute ops panels become necessary. |
| OQ2 | Real-time vs batch refresh for P&L panels? | **Batch, every 5 minutes** for P&L, win rate, fee ratio, drawdown — these come from BQ (NDJSON loaded on a schedule or streamed). **Cloud Monitoring live** (1-min refresh via the connector) for ops panels (worker/up, data staleness, daily-loss gauge, order errors). |
| OQ3 | Who owns the alert-vs-dashboard split? | **Alerts owned by prompt 17, dashboards owned by prompt 18.** Dashboards are for exploration and trend analysis; alerts are for immediate action. Do not duplicate alert threshold lines in dashboards unless they add orientation context (e.g. a reference line at 2% daily-loss cap is allowed on the P&L dashboard). |
| OQ4 | Does the strategy-health view require a separate dashboard page or a tab on the trading-performance dashboard? | **Separate page** (Looker Studio calls it a "report page"). Naming: Page 1 = "Trading Performance", Page 2 = "Operations", Page 3 = "Strategy Health". |
| OQ5 | How does the daily/weekly summary report get generated? | **Agent-generated via a scheduled skill invocation** (reference prompt 23's `review-trades` and `analyze-mfe` skill patterns). The spec defines the report schema and schedule; prompt 23 owns the skill implementation. Default: daily at 08:00 UTC, weekly on Monday 08:00 UTC, delivered as a structured message to paulowe.ai@gmail.com. |
| OQ6 | What is the lookback window for rolling metrics (win rate, profit factor, Sharpe-ish)? | **Rolling 30 trades** for win rate and profit factor (matches low-volume pilot). Rolling 28 days for Sharpe-ish and drawdown. Configurable via a Looker Studio date-range control. |
| OQ7 | How should the fee-ratio panel be defined? | `fee_ratio = total_fees_usd / ABS(gross_pnl_usd)` expressed as a percentage. Historical context: live HYPE runs showed fee drag as 275% of gross P&L at low thresholds — this panel is a primary health indicator, not a secondary metric. Alert reference line at 50% fee ratio (gross P&L halved by fees). |
| OQ8 | How should MFE/MAE analysis be presented? | Two panels: (a) scatter plot of MFE% vs MAE% per trade, colored by win/loss — shows if stop losses are too tight or exits too early; (b) a "profit left on table" bar = median(MFE% - exit_pct) — quantifies how much additional gain was available. Both panels depend on the `trades` schema migration (§6.7.3 in prompt 17). State the migration dependency explicitly. |
| OQ9 | How should live-vs-backtest divergence be shown? | A time-series panel overlaying live cumulative P&L vs the backtest baseline P&L curve for the same strategy×symbol×param_version, both indexed to the same start date. Requires a `param_version` label on trade records (flag as `@paul` if not yet available in the telemetry schema). |
| OQ10 | Mobile view? | Looker Studio reports are responsive in a browser. No native mobile app required. Paul accesses via phone browser when away from desk. Do not add separate mobile layouts; design panel grids to be readable at 375px width (single-column on mobile). |

---

## 6. Spec skeleton to fill

> This is the exact set of headings and tables your output spec must contain.
> Fill every section completely. Do not skip or rename headings.
> "TBD" is not acceptable in the final spec — use the defaults from §5 if uncertain.

---

### 6.1 Tooling decision matrix

Produce a concise scored matrix comparing the three candidates. Then state the recommended
tool for the pilot and the conditions under which that recommendation should be revisited.

**Matrix format — score each criterion 1 (worst) to 3 (best):**

| Criterion | Looker Studio | Grafana (Cloud Monitoring + BQ datasource) | BQ Scheduled Queries + Sheets |
|-----------|:---:|:---:|:---:|
| Cost (monthly, pilot scale) | | | |
| Ops effort (solo engineer, no infra to run) | | | |
| BQ query support (native, not BI Engine workaround) | | | |
| Cloud Monitoring live metrics support | | | |
| Real-time refresh (<1 min for ops panels) | | | |
| Sharing / mobile access without extra infra | | | |
| Agent-queryable API (for summary report generation) | | | |
| **Total score** | | | |

For each row, write one sentence of justification in the spec body below the matrix.

**Pilot recommendation:** state the chosen tool, its one-line rationale, and the
conditions that would trigger a switch (e.g. "switch to Grafana if sub-30s ops refresh
is required or if Looker Studio BQ connector costs exceed $X/month in query bytes").

---

### 6.2 Trading-performance dashboard

**Dashboard name:** `HLQ Trading Performance — {env}`
**Location:** Looker Studio report (or equivalent), Page 1.
**Default date range control:** last 7 days, changeable by Paul.
**Filters:** strategy (multi-select), symbol (multi-select), env.

For each panel below, provide:
- **Title**
- **BQ query sketch** (complete enough to implement; use `{project}` not a hardcoded project ID)
- **Viz type** (time series, scorecard, bar chart, scatter, table, gauge)
- **Refresh cadence** (from OQ2 defaults)
- **Data source** (BQ table(s) or Cloud Monitoring metric name from `IF-METRIC-NAME`)
- **Schema migration dependency** (state "requires `trades` migration" if the panel queries
  `trade_id`, `mfe_pct`, `mae_pct`, or DC context columns)

**Required panels (implement all; add more if they complete the story):**

#### P1 — Cumulative Net P&L

- **Description:** Running cumulative sum of net P&L (after fees) over time, per strategy
  and per symbol, with portfolio total. Three lines minimum: portfolio, per-strategy,
  per-symbol (driven by filter selects above).
- **Key columns:** `trades.net_pnl_usd`, `trades.closed_at` (or equivalent timestamp),
  `trades.strategy`, `trades.symbol`.
- **Viz:** time-series line chart, Y-axis in USD, reference line at $0.
- **Annotation:** mark dates where param version changed (overlay from `sessions` table or
  a param-version log event — reference OQ9).

#### P2 — Daily Net P&L (bar)

- **Description:** Day-by-day net P&L bars colored green (positive) / red (negative).
  Separate bars per strategy×symbol or stacked — specify which in the spec.
- **Key columns:** `DATE(trades.closed_at)`, `SUM(trades.net_pnl_usd)`.
- **Viz:** vertical bar chart.

#### P3 — Win Rate (rolling)

- **Description:** Rolling win rate over the last N closed trades (default N=30, OQ6).
  Line chart over time, reference line at 50% and at the backtest baseline win rate.
- **Key columns:** `trades.is_win` (or derived from `net_pnl_usd > 0`), rolling window.
- **Viz:** time-series line.

#### P4 — Profit Factor (rolling)

- **Description:** Rolling profit factor (gross wins / gross losses) over last N trades.
  Reference line at 1.0 (breakeven). Historically, values above 1.2 indicate edge.
- **Key columns:** `trades.gross_pnl_usd` (or derived), `trades.is_win`.
- **Viz:** time-series line.

#### P5 — Fee Ratio (primary health indicator)

- **Description:** `total_fees / ABS(gross_pnl)` as a percentage, daily and rolling.
  Reference line at 50% (fees eating half of gross). Historical context: HYPE live run
  at threshold 0.002 showed 275% fee ratio — this killed profitability. This panel is
  the #1 indicator of whether threshold calibration is correct.
- **Key columns:** `trades.fee_usd`, `trades.gross_pnl_usd`.
- **Viz:** dual panel — daily bar + rolling-30 line on the same chart.
- **Alert reference:** add a dashed line at 50% and 100% fee ratio for orientation.

#### P6 — Max Drawdown

- **Description:** Rolling maximum drawdown from equity peak to trough, 28-day window.
  Show both dollar drawdown and % of deployed capital.
- **Key columns:** `trades.cumulative_net_pnl_usd` (derived), `sessions.deployed_capital_usd`
  (or `account_snapshots.equity_usd`).
- **Viz:** time-series area chart, shaded between peak and current equity.

#### P7 — Sharpe-ish Ratio

- **Description:** Simplified daily-return Sharpe over 28 days: mean(daily_net_pnl) /
  std(daily_net_pnl). Note in spec that this is a rough proxy — sample sizes at pilot
  scale are small (few trades/day), so interpret with caution; show N (trade count) on
  the same panel. Label the panel "Return/Risk (28d)" to avoid implying statistical
  rigor.
- **Key columns:** daily net P&L aggregated from `trades`.
- **Viz:** scorecard + sparkline showing the rolling 28-day value.

#### P8 — Trade Count & Frequency

- **Description:** Total completed round-trip trades per day and cumulative. Helpful for
  confirming signal frequency matches backtest expectations (e.g. DC threshold 2.0%
  produces ~3–8 trades/day on HYPE at 7-day lookback).
- **Key columns:** `COUNT(trades.trade_id)`, `DATE(trades.closed_at)`.
- **Viz:** bar chart (daily count) + scorecard (cumulative total).
- **Schema migration dependency:** requires `trades` migration for `trade_id`.

#### P9 — Avg Win / Avg Loss / Win:Loss Ratio

- **Description:** Scorecard row showing avg winning trade P&L, avg losing trade P&L,
  and the ratio. Complements win rate — high win rate with low W/L ratio (e.g. 70% WR
  but 0.3 W/L) can still be unprofitable.
- **Key columns:** `AVG(CASE WHEN net_pnl_usd > 0 THEN net_pnl_usd END)`,
  `AVG(CASE WHEN net_pnl_usd < 0 THEN net_pnl_usd END)`.
- **Viz:** three scorecards side by side.

#### P10 — Reversal Count & Reversal Loss

- **Description:** Count of trades that were DC-reversal-triggered exits and their total
  loss. DC reversals are structurally unavoidable once a position is open — their
  frequency and cost are the key sensitivity. Historical: threshold 1.5% → 8 reversals
  / 7d (-$6.13); threshold 2.0% → 3 reversals / 7d (-$3.19).
- **Key columns:** `trades.exit_reason = 'reversal'` (or equivalent field from the
  DC context columns — coordinate with `IF-TELEMETRY-EVENT`).
- **Viz:** time-series count bar + scorecard for total reversal loss.

#### P11 — MFE/MAE Scatter (profit left on table)

- **Description:** Scatter plot of MFE% (X) vs MAE% (Y) per trade, colored green (win)
  / red (loss). Overlays a "breakeven line" at MFE = exit_pct. Points above the line
  indicate profit left on the table. Supports the `analyze-mfe` skill workflow.
- **Key columns:** `trades.mfe_pct`, `trades.mae_pct`, `trades.net_pnl_usd`,
  `trades.trade_id`.
- **Viz:** scatter plot.
- **Schema migration dependency:** requires `trades` migration for `mfe_pct`, `mae_pct`,
  `trade_id`.

#### P12 — MFE "Profit Left on Table" Summary

- **Description:** Bar chart showing `MEDIAN(mfe_pct - exit_pct)` per strategy×symbol —
  quantifies how much additional favorable movement was available beyond the actual exit.
  A positive value means exits are systematically early. Reference: median overshoot at
  δ=0.015 on HYPE is 1.774% (p50); if exits happen at 0.5%, ~1.27% is left.
- **Key columns:** `trades.mfe_pct`, derived exit percentage from `trades.net_pnl_usd /
  trades.entry_price / trades.size_usd`.
- **Viz:** horizontal bar chart, one bar per strategy×symbol, sorted descending.
- **Schema migration dependency:** requires `trades` migration.

#### P13 — Realized R/R vs Target

- **Description:** Overlay of realized risk/reward (actual win / actual loss per trade)
  vs the configured TP/SL ratio for each param version. When TP = 1.0% and SL = 2.0%,
  target R/R = 0.5; realized R/R should be ≥ 0.5 for the strategy to be net positive.
  Context: the adaptive-TP collapse in the May 2026 bull run drove TP → ~0.85% vs SL
  = 5%, inverting the R/R to ~0.17 — a precursor to the -$17.65/14d loss.
- **Key columns:** `trades.tp_pct`, `trades.sl_pct` (from DC context or sessions table),
  `trades.net_pnl_usd`.
- **Viz:** time-series line (rolling median realized R/R) with reference line at the
  configured target R/R.
- **Schema migration dependency:** depends on `dc_threshold` column and param_version
  overlay (flag if param_version is not yet in telemetry schema — OQ9).

---

### 6.3 Operations dashboard

**Dashboard name:** `HLQ Operations — {env}`
**Location:** Looker Studio, Page 2.
**Refresh cadence:** Cloud Monitoring panels at 1-min live refresh; BQ panels at 5-min.
**Filters:** worker_id (multi-select), env.

For each panel below, provide the same five fields as §6.2. Operations panels primarily
source from Cloud Monitoring `IF-METRIC-NAME` metrics; note the exact metric name.

**Required panels:**

#### O1 — Worker Health / Uptime

- **Description:** Table of all active workers (identity `worker/<strategy>/<symbol>/<env>`)
  showing current `up` status (green/red), uptime %, last restart time, and last
  heartbeat age. One row per worker.
- **Data source:** Cloud Monitoring `hlq/worker/up`, `hlq/worker/restarts`,
  `hlq/worker/heartbeat_age_s`.
- **Viz:** table with conditional formatting (red if `up=0` or `heartbeat_age_s > 60`).

#### O2 — WS Reconnects (rate)

- **Description:** Time-series of WebSocket reconnect rate per worker. Spikes indicate
  network instability or exchange-side issues. Reference: reconnects are currently
  tracked as a RECONNECT event in telemetry but not yet a Cloud Monitoring metric —
  this panel drives the requirement to add `hlq/data/ws_reconnects` (reference
  `IF-METRIC-NAME` row from prompt 17 §6.1).
- **Data source:** Cloud Monitoring `hlq/data/ws_reconnects`.
- **Viz:** time-series line, one line per worker.

#### O3 — Data Staleness

- **Description:** Gauge showing seconds since last tick received per worker. Green < 30s,
  yellow 30–120s, red > 120s (the alert threshold in prompt 17 §6.5).
- **Data source:** Cloud Monitoring `hlq/data/data_staleness_s`.
- **Viz:** gauge per worker + time-series history.

#### O4 — Gate Denials by Limit

- **Description:** Bar chart of gate denial count per gate name (from `IF-GATE-DECISION`)
  over the selected period. Helps diagnose which risk limit is most frequently triggered.
  A spike in `daily_loss_gate` denials is a leading indicator of a strategy going off-edge.
- **Data source:** Cloud Monitoring `hlq/strategy/gate_denials` (label: gate_name).
- **Viz:** stacked bar chart, one bar per day, stacked by gate_name.

#### O5 — Order Errors

- **Description:** Time-series of order error count per error type (timeout, reject,
  cancel, unknown). Persistent errors indicate API issues or risk-gate misconfigurations.
- **Data source:** Cloud Monitoring `hlq/execution/order_errors` (label: error_type).
- **Viz:** time-series line per error_type.

#### O6 — Reconciliation Drift & Freshness

- **Description:** Two panels side by side: (a) reconciliation_drift gauge (expected vs
  actual position size, in USD — alert fires at 10% drift per prompt 17 §6.5), and (b)
  reconciliation_age_s time series (how stale is the last reconciliation).
- **Data source:** Cloud Monitoring `hlq/execution/reconciliation_drift`,
  `hlq/execution/reconciliation_age_s`.
- **Viz:** (a) gauge with green/yellow/red bands, (b) time-series line.

#### O7 — Open Positions & Exposure vs Caps

- **Description:** Table showing current open position per strategy×symbol: notional USD,
  leverage, side (long/short), unrealized P&L, and % of `MAX_POSITION_USD_PER_STRATEGY`.
  Color-codes rows approaching or exceeding the cap.
- **Data source:** Cloud Monitoring `hlq/trading/open_position_usd` + BQ
  `account_snapshots` for cap reference.
- **Viz:** table with conditional formatting.

#### O8 — Daily-Loss Gauge vs MAX_DAILY_LOSS_PCT

- **Description:** A prominent gauge showing today's realized loss as % of deployed
  capital vs the 2% hard kill threshold (`MAX_DAILY_LOSS_PCT`). Three bands: green
  (0–1.6%), yellow (1.6–1.9%), red (≥1.9%). This panel must be visible "above the fold"
  on the operations page. Reference line at 2% with a label: "Kill switch fires here."
- **Data source:** Cloud Monitoring `hlq/trading/daily_loss_pct`.
- **Viz:** gauge, large, top of page.
- **Note:** the denominator for `daily_loss_pct` must match what prompt 16's gate uses.
  Coordinate with `IF-GATE-DECISION` to ensure the same deployed capital figure is used.

#### O9 — Fee Drag Today

- **Description:** Scorecard showing cumulative fees paid today in USD and as % of daily
  gross P&L. Resets at UTC midnight. Reference: fee drag is the #1 profitability killer.
- **Data source:** Cloud Monitoring `hlq/trading/fee_drag_usd` + BQ `fills` table for
  granular fee breakdown.
- **Viz:** scorecard pair (absolute USD, % of gross).

#### O10 — GCP Cost Burn

- **Description:** Daily GCP spend vs the $5/day pilot ceiling alert (prompt 17 §6.5
  item 9). Time-series + today's total scorecard. Shows spend per service (BQ query bytes,
  Cloud Run / CE, Cloud Monitoring, Cloud Logging) if available from billing export.
- **Data source:** Cloud Monitoring `hlq/cost/gcp_daily_usd`. Optionally also GCP Billing
  export to BQ (if configured — flag as `@paul` OQ if billing export is not yet set up).
- **Viz:** time-series line + scorecard.

---

### 6.4 Strategy-health view

**Dashboard name:** `HLQ Strategy Health — {env}`
**Location:** Looker Studio, Page 3.
**Purpose:** feeds prompt 21 (param tuning). This page is the early-warning surface for
edge decay and live-vs-backtest divergence. It must be readable by both Paul and agent
loops that check it before proposing retuning.
**Refresh cadence:** BQ panels at 5–15 min (lower urgency than ops).
**Filters:** strategy, symbol, param_version (if available).

**Required panels:**

#### S1 — Edge Over Time (per strategy×symbol)

- **Description:** Rolling profit factor (28-day window) time series per strategy×symbol.
  A downward trend signals edge decay. Reference lines at 1.0 (breakeven) and at the
  backtest baseline profit factor for the current param version. When the live profit
  factor crosses below 1.0 for > 3 consecutive days, this panel should visually flag
  it (color the area red).
- **Key columns:** `trades.net_pnl_usd`, `trades.strategy`, `trades.symbol`,
  `trades.closed_at`.
- **Viz:** time-series line, shaded area below 1.0 in red.

#### S2 — Live vs Backtest P&L Divergence

- **Description:** Overlay of (a) live cumulative P&L indexed to strategy start date,
  and (b) backtest expected cumulative P&L for the same strategy×symbol×param_version
  over the same calendar period. The gap between them quantifies live-vs-backtest
  divergence. A growing gap in either direction warrants investigation.
  Depends on OQ9 (param_version in telemetry) — flag as `@paul` if unavailable.
- **Key columns:** live: `trades` table; backtest: requires a `hlq_backtest_results`
  reference table (new table — specify schema in §6.5 of your spec).
- **Viz:** dual-line time series with shaded divergence area.
- **Schema note:** define `hlq_backtest_results` table schema below.

#### S3 — Param Version Overlay

- **Description:** Vertical event markers on the cumulative P&L chart (S2) showing when
  param versions changed. Correlates param changes with P&L trajectory shifts. Example:
  the switch from threshold 1.5% → 2.0% on 2026-03-07 should appear as a marker.
- **Key columns:** `sessions` table (session start events with param metadata), or a
  dedicated `hlq_param_changes` log table (flag as new instrumentation needed if absent).
- **Viz:** overlay on S2 as event markers / vertical lines.

#### S4 — Regime Indicator Timeline

- **Description:** A heatmap or color-coded timeline showing the regime classification
  per strategy×symbol over time (trending/choppy/quiet, derived from DC indicator TMV,
  T, R values in `dc_events` table). Purpose: correlates regime with P&L to diagnose
  why a strategy degrades in certain conditions (e.g. the documented adaptive-TP collapse
  in the HYPE bull run of May 2026 was a regime-driven failure — counter-trend shorts
  in a trending-up market).
- **Key columns:** `dc_events.regime` (or `dc_events.r_value`, `dc_events.tmv`),
  `dc_events.event_type`, `dc_events.symbol`.
- **Viz:** stacked area chart (% time in each regime) + time-series of R value.

#### S5 — Adaptive TP vs Fixed SL (R/R health)

- **Description:** Time-series showing the rolling median of the adaptive TP value vs the
  fixed SL for each trade. When TP collapses below SL (R/R < 1.0), the strategy is
  structurally unprofitable regardless of win rate. This panel is the specific early-
  warning for the May 2026 degradation pattern: adaptive TP dropped to ~0.85% against
  a 5% SL, giving R/R ≈ 0.17.
- **Key columns:** `trades.tp_pct`, `trades.sl_pct` (DC context columns from `trades`
  migration), `trades.closed_at`.
- **Viz:** dual time-series, one line for median TP%, one for SL%. Add a reference line
  at TP = SL (R/R = 1.0) and shade the region where TP < SL in red.
- **Schema migration dependency:** requires `trades` migration DC context columns.

#### S6 — Trade Frequency vs Expected (threshold check)

- **Description:** Daily trade count vs the expected range from backtest at the current
  threshold. Systematic over/under-trading vs backtest expectations indicates either
  a threshold miscalibration or a data/signal issue. Example: DC threshold 2.0% at 7-day
  lookback on HYPE produces ~3–8 trades/day; fewer than 1 for 3+ days warrants checking.
- **Key columns:** `COUNT(trades.trade_id)` per day, `trades.strategy`, `trades.symbol`.
  Expected range from `hlq_backtest_results` table.
- **Viz:** bar chart with min/max expected range shaded.

---

### 6.5 Data sourcing plan

Produce a table mapping each dashboard panel to its data source(s), refresh mode, schema
migration dependency, and any known data gaps.

| Panel ID | Data source | BQ table(s) or CM metric name | Refresh | Schema migration required? | Known gap / action needed |
|----------|-------------|-------------------------------|---------|---------------------------|---------------------------|

**Required coverage:** every panel from §6.2, §6.3, §6.4 must appear as a row.

**Key sourcing notes to incorporate in the table (do not omit):**

1. **BQ `ticks` as gold source for long-window analysis:** when a panel requires >3.5 days
   of candle history, it must query `hlq_telemetry.ticks` using the canonical per-minute
   OHLC bucketing SQL from prompt 17 §6.7.4, NOT the HL `candleSnapshot` API (hard-capped
   at ~5000 candles). State this for any panel with a default 28-day window.

2. **BQ `trades` schema migration dependency:** panels P8, P11, P12, P13, S5 all require
   the `trade_id`, `mfe_pct`, `mae_pct`, and DC context columns added in the migration
   specified in prompt 17 §6.7.3. Until that migration runs, these panels must fall back
   to a degraded view (e.g. no MFE/MAE scatter, trade count without UUID linkage). State
   the fallback behavior explicitly.

3. **Cloud Monitoring vs BQ boundary:** live ops panels (O1–O10) primarily source from
   Cloud Monitoring `IF-METRIC-NAME` metrics. Trading analytics panels (P1–P13) primarily
   source from BQ. Strategy health panels (S1–S6) source from BQ with a param_version
   reference to a new `hlq_backtest_results` table. Do not mix sources in a single panel
   if it can be avoided (performance and consistency reasons).

4. **New BQ table required — `hlq_backtest_results`:** panels S2 and S6 need a table
   storing backtest P&L curves and trade frequency expectations by strategy×symbol×
   param_version×date_range. Define the schema for this table in the spec. It is a new
   table (prefix `hlq_`) to be populated by the backtesting module or by prompt 21.

5. **`hlq_param_changes` log table (conditional):** panel S3 needs param-version change
   events. If `sessions` table already captures param metadata on SESSION_START events
   (check against `IF-TELEMETRY-EVENT`), use that. Otherwise specify a new
   `hlq_param_changes` table. Flag as `@paul` if the current sessions schema is
   insufficient.

6. **Fills table for fee detail:** panel O9 can use Cloud Monitoring `hlq/trading/fee_drag_usd`
   for the summary scorecard, but granular per-fill fee breakdown needs `hlq_telemetry.fills`.
   Note that fill records are on the main/account wallet (`MAINNET_ACCOUNT_ADDRESS`), not
   the API wallet — ensure queries use the correct wallet identifier.

---

### 6.6 Refresh, access & sharing

Define operational semantics for the dashboard system.

#### 6.6.1 Refresh cadence summary

Produce a table:

| Panel group | Cadence | Mechanism |
|-------------|---------|-----------|
| Live ops (O1–O10) | 1 min | Looker Studio Cloud Monitoring connector (auto-refresh) |
| Trading analytics (P1–P13) | 5 min | Looker Studio BQ connector, scheduled refresh |
| Strategy health (S1–S6) | 15 min | BQ connector, scheduled refresh |
| Daily/weekly summary report | Daily 08:00 UTC / Weekly Mon 08:00 UTC | Agent-generated (see §6.6.3) |

State explicitly that Looker Studio's minimum refresh interval for BQ-sourced charts is
5 minutes. For ops panels requiring sub-1-minute data, use the Cloud Monitoring connector
(which polls Cloud Monitoring at its native refresh rate).

#### 6.6.2 Access control

- **Primary viewer/editor:** Paul (paulowe.ai@gmail.com) — editor access to the Looker
  Studio report and the underlying BQ dataset.
- **Agent access:** Claude Code agents query BQ directly via ADC (service account on the
  Vertex AI VM); they do not need Looker Studio access to generate reports.
- **BQ dataset IAM:** `hlq_telemetry` dataset — Paul + the trading bot service account
  get `roles/bigquery.dataViewer` for dashboard queries. The bot service account needs
  `roles/bigquery.dataEditor` for telemetry writes. Coordinate exact grants with
  prompt 15 (`IF-SECRET-REF`).
- **External sharing:** default to private (no public URL). If Paul wants to share a
  snapshot, use Looker Studio's built-in "share with specific people" or export to PDF.

#### 6.6.3 Mobile view

- Looker Studio reports render in any browser including mobile. No native mobile app needed.
- Design all panel grids to be readable at 375px viewport width (single-column stacking).
  In practice: use large font scorecards for the most critical metrics (daily-loss %, P&L,
  worker up/down status) and keep time-series charts tall enough (≥ 200px) to read on a
  phone screen.
- The daily/weekly summary report (§6.6.3 below) is delivered as a structured email or
  structured message, making it readable on mobile without a dashboard login.

#### 6.6.4 Daily/weekly summary report

- **Purpose:** gives Paul a concise daily digest without requiring him to open dashboards.
  Also serves as the primary input for agents reviewing performance before proposing
  parameter adjustments (feeds prompt 21 retune loop).
- **Content spec (daily):**
  - Portfolio net P&L for the last 24 hours and 7-day rolling.
  - Win rate and profit factor (rolling 30 trades).
  - Fee ratio today.
  - Any reversal events and their cost.
  - Worker health summary (N workers up, any down or stuck).
  - Any gate denials or order errors in the last 24h.
  - One-line narrative: "Strategy X on SYMBOL is trending below backtest baseline —
    recommend review."
- **Content spec (weekly):**
  - All daily metrics aggregated for the week.
  - MFE/MAE summary (median profit left on table).
  - Realized R/R vs target for each strategy×symbol.
  - Live-vs-backtest divergence score per strategy×symbol.
  - Param-change events during the week and their P&L impact.
  - Recommendations for prompt 21 to evaluate.
- **Generation mechanism:** a Claude agent invokes the `review-trades` and `analyze-mfe`
  skills (existing, reference prompt 23), queries BQ for the summary tables, formats the
  output, and sends via the notification channel defined in prompt 17 §6.5 (email to
  paulowe.ai@gmail.com). Prompt 23 owns the skill implementation; this spec owns the
  report schema and schedule requirements.
- **Schedule:** defined as a Cloud Scheduler job (or a cron entry in the agent scheduler,
  reference prompt 23's loop/schedule patterns). Daily: 08:00 UTC. Weekly: Monday 08:00 UTC.

---

### 6.7 New BQ table schemas

Define the schemas for any new BQ tables this spec requires that are not already covered
by the existing 7 `hlq_telemetry` tables or the `trades` migration in prompt 17.

#### 6.7.1 `hlq_backtest_results`

Purpose: stores backtest P&L curves and trade frequency expectations per
strategy×symbol×param_version×date_range, used by panels S2 and S6.

| Column | Type | Description |
|--------|------|-------------|
| `run_id` | STRING | UUID for the backtest run |
| `strategy` | STRING | Strategy name (e.g. `dc_adaptive`) |
| `symbol` | STRING | Trading pair (e.g. `HYPE`) |
| `param_version` | STRING | Param version tag (e.g. `v2026-03-07`) |
| `start_date` | DATE | Backtest start date |
| `end_date` | DATE | Backtest end date |
| `threshold_pct` | FLOAT64 | DC threshold used |
| `sl_pct` | FLOAT64 | Stop-loss % used |
| `tp_pct` | FLOAT64 | Take-profit % used |
| `cumulative_pnl_usd` | FLOAT64 | Final cumulative net P&L |
| `win_rate` | FLOAT64 | Backtest win rate |
| `profit_factor` | FLOAT64 | Backtest profit factor |
| `trade_count` | INT64 | Total round-trip trades |
| `expected_trades_per_day` | FLOAT64 | Average daily trade frequency |
| `pnl_curve_json` | JSON | Array of `{date, cumulative_pnl}` — for chart overlay |
| `created_at` | TIMESTAMP | When this backtest was run |

Partitioned by `start_date`. Clustered by `strategy`, `symbol`.

#### 6.7.2 `hlq_param_changes` (conditional)

Purpose: records param version changes for panel S3 event markers. Only needed if the
`sessions` table does not capture param metadata on SESSION_START. Consuming agent: verify
against `IF-TELEMETRY-EVENT` before defining this table; omit if redundant.

| Column | Type | Description |
|--------|------|-------------|
| `change_id` | STRING | UUID |
| `strategy` | STRING | Strategy name |
| `symbol` | STRING | Symbol |
| `changed_at` | TIMESTAMP | When the param change took effect |
| `param_version_old` | STRING | Previous param version tag |
| `param_version_new` | STRING | New param version tag |
| `changed_by` | STRING | `human` or `agent/<role>` |
| `params_json` | JSON | Full param snapshot (threshold, sl, tp, etc.) |
| `notes` | STRING | Human or agent-provided rationale |

---

### 6.8 Implementation notes & rollout order

State the recommended implementation order for standing up dashboards incrementally,
so the most actionable surfaces are available earliest. Flesh out each step:

1. **BQ connectivity & test query (day 1):** confirm Looker Studio can connect to
   `hlq_telemetry` and return rows from `trades` and `fills`. Verify ADC / service account
   is authorized. This unblocks all BQ-sourced panels.

2. **Daily-loss gauge + worker health table (day 1–2):** implement O8 and O1 first —
   these are the safety-critical panels. Wire Cloud Monitoring connector to
   `hlq/trading/daily_loss_pct` and `hlq/worker/up`. These panels have no schema-migration
   dependency and can go live immediately once Cloud Monitoring metrics are being emitted
   (see prompt 17 §6.8 rollout order).

3. **Cumulative P&L and trade count (day 2–3):** implement P1, P2, P8 — the core trading
   analytics. Only P8 requires `trade_id`; P1 and P2 do not. Build P8 with a fallback
   `COUNT(*)` path until the `trades` migration runs.

4. **Full ops dashboard (day 3–5):** implement O2–O10. These primarily source from Cloud
   Monitoring metrics; they go live as soon as prompt 17's metric emission is implemented.

5. **Full trading-performance dashboard (day 5–10):** implement P3–P13. After the `trades`
   schema migration (prompt 17 §6.7.3) runs, enable MFE/MAE panels P11–P13. Until then,
   mark those panels with a "Data available after schema migration" placeholder.

6. **Strategy-health view (day 10–14):** implement S1–S6. Requires `hlq_backtest_results`
   table to be populated (at least one backtest run per live strategy×symbol pair). Work
   with prompt 21 to ensure the backtesting module writes to this table.

7. **Daily/weekly summary report (day 14–21):** implement the Cloud Scheduler job and
   agent skill invocation. Verify report content matches §6.6.4. Test delivery to
   paulowe.ai@gmail.com.

8. **Param-version overlays (after S3 is live):** once `hlq_param_changes` or sessions
   metadata is confirmed in telemetry, add S3 event markers to S2. Backfill historical
   param change events from MEMORY/CLAUDE.md if feasible.

---

### 6.9 Open questions / cross-prompt conflicts

List all decisions remaining unresolved after applying §5 defaults, and any apparent
conflicts with other prompts' ownership domains. Flag with `@paul`.

**Seed questions for the consuming agent to resolve or flag:**

- `@paul OQ-18-A`: Panel S2 (live-vs-backtest divergence) and S6 (trade frequency check)
  require the `hlq_backtest_results` table to be populated. Who triggers the backtest
  runs that populate it — prompt 21 (param tuning agent) or a CI/CD step (prompt 19)?
  This spec defines the table schema; the populating mechanism needs coordination.

- `@paul OQ-18-B`: Panel S3 (param version overlay) needs param-change events in
  telemetry. The existing `sessions` table captures SESSION_START but may not store the
  full param dict. Confirm with prompt 13 / `IF-TELEMETRY-EVENT` whether the SESSION_START
  event already carries threshold, sl, tp, tp_fraction etc. If not, `hlq_param_changes`
  must be added to `IF-TELEMETRY-EVENT` — a cross-prompt change requiring prompt 13's
  agreement.

- `@paul OQ-18-C`: Panel P13 (realized R/R vs target) requires `tp_pct` and `sl_pct` per
  trade. The MEMORY notes DC context columns were added to the `trades` table in Mar 2026,
  but the BQ `trades` table is stale (missing these columns). Prompt 17 owns the migration
  DDL. Confirm prompt 17's spec includes `tp_pct` and `sl_pct` as named migration columns,
  or raise it with @paul before implementing P13.

- `@paul OQ-18-D`: Panel OQ9 — `param_version` label on trade records. No existing
  telemetry field named `param_version` is confirmed in the codebase MEMORY. If this label
  does not exist in `IF-TELEMETRY-EVENT`, the live-vs-backtest divergence overlay (S2)
  cannot be keyed by param version and will need to use session start time as a proxy.
  Flag this as a required addition to `IF-TELEMETRY-EVENT` (owned by prompts 13/17).

- `@paul OQ-18-E`: GCP Billing export to BQ is referenced in panel O10 for per-service
  cost breakdown. Confirm whether billing export is configured for project `derivatives-417104`.
  If not, O10 degrades to Cloud Monitoring `hlq/cost/gcp_daily_usd` only (aggregate, no
  per-service breakdown). The IaC spec (prompt 11) should enable billing export as part of
  the baseline setup.

- `@paul OQ-18-F`: The `analyze-mfe` skill (referenced in §6.6.4 and panel P11) currently
  exists in `.claude/skills/analyze-mfe/`. Confirm with prompt 23 that this skill will be
  formally registered in the skills catalog and wired to the daily summary report job.
  If the skill's interface changes in prompt 23's spec, the report schema in §6.6.4 may
  need updating.

- `@paul OQ-18-G` (cross-prompt conflict): Prompt 17 owns alert thresholds (e.g. the 50%
  fee-ratio reference line on panel P5 is an orientation guide, not an alert). If prompt 17
  defines a formal alert at a different fee-ratio threshold, confirm the two are consistent
  and the dashboard reference line is updated to match. The dashboard must NEVER silently
  override an alert threshold defined in prompt 17.

---

## 7. Interface contracts you own

Prompt 18 **does not register a new `IF-*` contract row** in the context pack §6 registry.
This prompt is a pure consumer of `IF-METRIC-NAME` (owned by prompt 17) and
`IF-TELEMETRY-EVENT` (owned by prompts 13/17). No new boundary exists between dashboards
and the rest of the system that requires a formal contract.

**Consuming agent note:** when writing the spec, do NOT add a new row to the Interface
Contract Registry. If in the course of writing the spec you discover a new interface that
is not covered by an existing contract (e.g. the `hlq_backtest_results` table being
written by prompt 21 and read by prompt 18), flag it as a `@paul` open question in §6.9
rather than self-assigning ownership.

---

## 8. Acceptance criteria

Paul verifies the spec is complete when ALL of the following are true:

- [ ] §6.1 tooling decision matrix has scores for all 7 criteria × 3 tools, one sentence of
  justification per row, a named pilot recommendation, and stated conditions for switching.
- [ ] §6.2 trading-performance dashboard has ≥ 13 panels (P1–P13), each with title, BQ query
  sketch, viz type, refresh cadence, data source, and schema-migration dependency noted.
- [ ] §6.3 operations dashboard has ≥ 10 panels (O1–O10), each sourced from `IF-METRIC-NAME`
  Cloud Monitoring metrics or named BQ tables; daily-loss gauge (O8) is marked as top-of-page.
- [ ] §6.4 strategy-health view has ≥ 6 panels (S1–S6) including adaptive-TP R/R health (S5)
  and regime indicator timeline (S4); live-vs-backtest divergence overlay (S2) is present.
- [ ] §6.5 data sourcing table has one row per panel (≥ 29 rows); `ticks` gold-source note,
  `trades` migration dependency, and new `hlq_backtest_results` table are all addressed.
- [ ] §6.6 covers refresh cadence (table), access control (Paul + agents + IAM reference to
  prompt 15), mobile view guidance, and a full daily/weekly report content spec with schedule.
- [ ] §6.7 defines `hlq_backtest_results` table schema (all required columns); optionally
  defines `hlq_param_changes` schema with a note on conditionality.
- [ ] §6.8 implementation rollout has ≥ 8 numbered steps, ordered by dependency and urgency,
  with the safety-critical panels (daily-loss gauge, worker health) first.
- [ ] §6.9 lists all cross-prompt conflicts with `@paul` tags; none silently override
  ownership boundaries of prompts 13, 17, 21, or 23.
- [ ] Every BQ query sketch uses `{project}` as a placeholder — no hardcoded project IDs.
- [ ] Every panel that sources from Cloud Monitoring names the exact metric from
  `IF-METRIC-NAME` (e.g. `hlq/trading/daily_loss_pct`); no invented metric names.
- [ ] The spec is self-consistent with the context pack: naming conventions, BQ dataset
  `hlq_telemetry`, table prefixes `hlq_`, env var conventions all match §5.
- [ ] No secrets, private keys, or sensitive values appear anywhere in the spec.

---

## 9. Handoff

**Downstream prompts that consume this spec's outputs:**

| Downstream prompt | What they need from this spec |
|-------------------|-------------------------------|
| 21 (Param tuning) | Strategy-health view spec (§6.4) — S1–S6 panels define what "degradation is visible" means; S2 live-vs-backtest divergence directly feeds the retune trigger. `hlq_backtest_results` table schema (§6.7.1) must be populated by prompt 21's backtesting workflow. |
| 22 (Agent roles) | The daily/weekly summary report spec (§6.6.4) — the ops agent role reads this to understand what structured data is available for automated performance reviews. |
| 23 (Agent skills) | Report schema, schedule, and skill invocation spec (§6.6.4) — prompt 23 implements the `review-trades` + `analyze-mfe` skill wiring and Cloud Scheduler job. Daily/weekly report schedule: 08:00 UTC daily, Monday 08:00 UTC weekly. |
| 19 (CI/CD) | No direct contract, but prompt 19 should include a step that validates Looker Studio data source connectivity and runs the BQ query skeletons as smoke tests after deployment. Note this as a recommendation. |

**One-paragraph summary to pass to downstream agents:**

Prompt 18 produces the dashboards and performance reporting spec. It recommends Looker
Studio as the pilot tool (free, BQ-native, zero ops), with Cloud Monitoring live-connector
for sub-1-minute ops panels and a 5-minute BQ refresh for trading analytics. The spec
defines three dashboard pages: (1) Trading Performance (13 panels — P&L curves, win rate,
profit factor, fee ratio as primary health indicator, MFE/MAE scatter, realized R/R),
(2) Operations (10 panels — worker health, daily-loss gauge top-of-page, WS reconnects,
gate denials by limit, reconciliation drift), and (3) Strategy Health (6 panels — edge
decay, live-vs-backtest divergence, param-version overlay, regime indicator, adaptive-TP
R/R health as early warning for bull-run degradation patterns). All Cloud Monitoring panels
consume `IF-METRIC-NAME` metric names verbatim from prompt 17; all BQ panels query
`hlq_telemetry` using `{project}` placeholders. Panels requiring `trade_id`/MFE/MAE are
gated on the `trades` schema migration from prompt 17 §6.7.3, with stated fallback
behavior. A new `hlq_backtest_results` table (schema defined in §6.7.1) is required for
live-vs-backtest divergence panels, to be populated by prompt 21. A daily/weekly
agent-generated summary report (spec in §6.6.4) ties the surface to Claude agent skills
(prompt 23) and feeds prompt 21's retune loop.
