# 17 — Observability & Monitoring

> **Prompt for a consuming agent.** You will read this file and produce one production spec:
> `trading-agent/docs/production/specs/17-observability-monitoring.md`.
> Before doing anything else, read `trading-agent/docs/production/01-shared-context-pack.md`
> IN FULL. That file wins every disagreement.

---

## 1. Role & mission

You are the **Observability & Monitoring architect** for the Hyperliquid trading system.
Your single deliverable is a complete, implementation-ready spec that makes every stage of
the trading lifecycle — data ingestion → strategy signal → risk gate → order execution →
reconciliation — independently observable, alertable, and diagnosable by a single operator
(Paul) with Claude agents assisting autonomously.

This spec defines:
- A **metric taxonomy** (`IF-METRIC-NAME`) covering the full lifecycle under
  `custom.googleapis.com/hlq/<domain>/<metric>`.
- A **structured logging** standard with correlation IDs, schema, sinks, and retention.
- An **end-to-end tracing** model from market-event to fill, attributing latency to each hop.
- **SLOs/SLIs** per lifecycle stage with pilot-scale error budgets.
- An **alerting policy table** with routing to Paul and to agent trigger loops.
- **Health check and heartbeat** semantics distinguishing alive-but-stuck from crashed.
- A **telemetry mapping** (`IF-TELEMETRY-EVENT`, co-owned with prompt 13) reconciling the
  existing 12 EventType → 7 BQ-table pipeline with the new metric + log layer.

This spec does NOT build dashboards (prompt 18 consumes `IF-METRIC-NAME`), does NOT own the
raw market-data schema (prompt 13 owns `IF-MARKETDATA-EVENT`), and does NOT own secrets or
IAM (prompt 15 owns `IF-SECRET-REF`). Coordinate redaction rules with 15.

---

## 2. Required reading

Before writing the spec, read:

1. `trading-agent/docs/production/01-shared-context-pack.md` — ALL of it. Particularly:
   - §2 locked decisions (D5 no-GKE, D7 risk envelope, D10 project/region).
   - §5 naming conventions — metric namespace, BQ table names, env naming.
   - §6 Interface Contract Registry — you register `IF-METRIC-NAME`; you co-define
     `IF-TELEMETRY-EVENT` jointly with prompt 13.
   - §8 ownership map — your boundary ends at metric/log/trace/alert. Dashboards → 18.
2. Upstream specs (Tier 1–2) when they exist: specs/10, 11, 12, 13, 14, 15, 16.
   If a spec does not yet exist, use these fallback facts from the context pack and MEMORY:
   - **10 (architecture):** compute substrate TBD (Cloud Run always-on vs CE MIG); workers
     are long-lived WebSocket processes, identity `worker/<strategy>/<symbol>/<env>`.
   - **11 (IaC):** GCP project `derivatives-417104`, region `us-central1`; cost optimized.
   - **12 (strategy runtime):** N concurrent `strategy×symbol` workers; common
     `IF-STRATEGY-API` interface; signals carry symbol, side, size, intent, meta.
   - **13 (market data):** existing telemetry emits NDJSON to GCS, loads into BQ dataset
     `hlq_telemetry` (existing alias `TELEMETRY_BQ_DATASET`); 7 tables: `ticks`,
     `dc_events`, `signals`, `trades`, `fills`, `sessions`, `account_snapshots`.
     12 EventTypes. WS reconnect events exist but are not yet a metric.
   - **14 (execution):** order idempotency key, reconciliation against HL source of truth.
     Reconciliation freshness is a key SLO.
   - **15 (keys):** Secret Manager, workload identity; no secrets in logs (your redaction
     rules must be coordinated here).
   - **16 (risk gates):** `IF-GATE-DECISION` (pass/deny + reason + which limit),
     `IF-KILLSWITCH`. Daily-loss gate fires at `MAX_DAILY_LOSS_PCT` (default 2%).
     An alert must warn Paul **before** the gate fires (e.g. at 80% of limit).

---

## 3. Locked decisions (must honor, do not relitigate)

| Ref | Decision |
|-----|----------|
| D2  | Agents autonomous inside risk envelope; breach → human gate. An alert CAN trigger an agent loop (reference prompt 23) but the agent must still respect the autonomy band. |
| D5/D6 | No GKE. Compute substrate Cloud Run (always-on) or CE MIG — spec must work for both since D6 is still open. Metrics + logs must not assume Kubernetes constructs (no pod labels). |
| D7  | Pilot: $100–$1,000 capital, ≤2%/day max loss. SLOs and alert thresholds must be calibrated to this scale (avoid alert fatigue on a tiny book). |
| D8  | GCP Secret Manager; no secrets in logs, traces, or metric labels. Coordinate redaction with prompt 15. |
| D10 | GCP project `derivatives-417104`, region `us-central1`. Discover at runtime; do not hardcode. |
| §5  | Metric namespace: `custom.googleapis.com/hlq/<domain>/<metric>`. Labels: strategy, symbol, env, worker_id (max cardinality budget in §5 below). |
| §5  | BQ tables are lower_snake in dataset `hlq_telemetry`. New tables prefixed `hlq_`. |

---

## 4. Scope & non-goals

**IN SCOPE (you own this):**
- Metric taxonomy table (full, every row implementation-ready).
- Structured log schema + correlation ID standard.
- Distributed tracing model (market-event → fill latency attribution).
- SLO/SLI definitions per lifecycle stage.
- Alerting policy table with conditions, thresholds, severities, and routing.
- Health check + heartbeat semantics per worker type.
- Telemetry mapping: existing 12 EventTypes × 7 BQ tables → metrics + log events + traces.
  Including the BQ `trades` schema debt (missing `trade_id`, `mfe_pct`, `mae_pct`).

**EXPLICIT NON-GOALS:**
- Dashboard layout, panel design, or visualization tooling → prompt 18 consumes your metrics.
- Raw market-data event schema definition → prompt 13 owns `IF-MARKETDATA-EVENT`.
- IAM roles, service account grants, or secret rotation → prompt 15 owns these.
- Strategy logic, param tuning, or performance evaluation → prompts 21/24.
- CI/CD pipeline metrics (deploy frequency, rollback rate) → prompt 19.
- Agent role definitions or autonomy boundary rules → prompt 22.

---

## 5. Open questions & defaults

For each question below, use the stated default unless Paul has updated the context pack or
upstream specs. If a question genuinely cannot be resolved with the default, flag it with
`@paul` in your spec's "Open Questions / Cross-Prompt Conflicts" section — do not block.

| # | Question | Default to use |
|---|----------|----------------|
| OQ1 | Cloud Monitoring native vs Grafana for metrics backend? | **Cloud Monitoring** (managed, no extra infra). Defer visualization tooling choice to prompt 18. Your spec targets Cloud Monitoring APIs. |
| OQ2 | Alert notification channel? | **Email (paulowe.ai@gmail.com) + Pub/Sub topic `hlq-{env}-alerts`**. Agent trigger: Pub/Sub message to topic causes an agent loop (prompt 23) to run. Include both routing paths in every severity-≥WARNING alert. |
| OQ3 | Metric label cardinality budget? | **Cap to strategy × symbol × env** (3 dimensions). `worker_id` is allowed as a 4th label only on worker-level metrics (not trading metrics). Do not add exchange, account, or sub-account as labels — keep total time series per metric < 50. |
| OQ4 | Tracing backend? | **Cloud Trace** (native GCP, zero infra). Use OpenTelemetry SDK with Cloud Trace exporter. Trace sampling: 100% for order-execution spans (low volume), 1% for tick-ingestion spans (high volume). |
| OQ5 | Log retention? | **30 days in Cloud Logging** for all log sinks. Export to GCS `hlq-{env}-logs-archive` bucket for 90-day cold retention. Structured JSON only; no plaintext log lines in production. |
| OQ6 | SLO error budget window? | **28-day rolling** for all SLOs (standard Cloud Monitoring SLO window). Pilot scale → set availability targets conservatively (e.g. 95%, not 99.9%). |
| OQ7 | Should BQ `trades` schema debt be fixed in this spec or deferred? | **Fix it here**: specify the migration DDL and migration guard (backward-compatible column ADD). Coordinate with prompt 13 on `IF-TELEMETRY-EVENT`. |
| OQ8 | How should heartbeat liveness be distinguished from strategy "alive but stuck" (no signals in N minutes despite market activity)? | Implement two probes per worker: **liveness** (process alive, last heartbeat ≤ 30s) and **activity** (signal or DC event emitted within configurable `HLQ_ACTIVITY_TIMEOUT_S`, default 300s). Stuck = liveness OK + activity timeout. |
| OQ9 | Cost monitoring scope? | Track Cloud Monitoring + BQ + GCS + Compute/Cloud Run costs separately. Alert on total daily GCP cost > $5 (pilot ceiling). |

---

## 6. Spec skeleton to fill

> This is the exact set of headings and tables your output spec must contain.
> Fill every section completely. Do not skip or rename headings.
> "TBD" is not acceptable in the final spec — use the defaults from §5 if uncertain.

---

### 6.1 Metric taxonomy (`IF-METRIC-NAME`)

Produce a complete table of **every** Cloud Monitoring custom metric this system emits.
Format:

| Metric name (under `custom.googleapis.com/`) | Type | Labels | Unit | Description | Lifecycle stage | Owned by worker type |
|----------------------------------------------|------|--------|------|-------------|-----------------|----------------------|

**Required coverage — at minimum one row per item below.** Add more rows as needed for
completeness. The consumer (prompt 18) uses this table directly to build dashboards.

**Data / ingestion domain** (`hlq/data/...`):
- `ws_reconnects` — counter; how many times the WebSocket reconnected.
- `data_staleness_s` — gauge; seconds since last tick received from exchange.
- `gap_count` — counter; detected gaps in the tick stream (missed candles or tick jumps).
- `tick_latency_ms` — distribution; exchange timestamp → strategy receipt latency.

**Strategy domain** (`hlq/strategy/...`):
- `signals_emitted` — counter; signals produced (label: side ∈ {long, short, flat}).
- `signal_latency_ms` — distribution; DC event confirmed → signal emitted latency.
- `gate_denials` — counter; signals blocked by a gate (label: gate_name — reference
  `IF-GATE-DECISION` gate names from prompt 16 without redefining them).
- `active_workers` — gauge; number of live strategy×symbol workers.

**Execution domain** (`hlq/execution/...`):
- `orders_placed` — counter.
- `order_errors` — counter (label: error_type ∈ {timeout, reject, cancel, unknown}).
- `fill_slippage_bps` — distribution; expected price vs fill price in basis points.
- `reconciliation_drift` — gauge; abs difference between expected and actual position size.
- `reconciliation_age_s` — gauge; seconds since last successful reconciliation.

**Trading / P&L domain** (`hlq/trading/...`):
- `net_pnl_usd` — gauge; realized net P&L in USD (reset at UTC midnight).
- `win_rate` — gauge; rolling win rate over last N closed trades (N configurable).
- `open_position_usd` — gauge; notional value of current open position.
- `daily_loss_pct` — gauge; today's loss as fraction of deployed capital (mirrors gate input).
- `fee_drag_usd` — gauge; cumulative fees paid today.
- `trade_count` — counter; completed round-trip trades.

**Worker / infrastructure domain** (`hlq/worker/...`):
- `up` — gauge; 1 if worker healthy, 0 if not (drives uptime SLO).
- `restarts` — counter; process restart events.
- `memory_bytes` — gauge; RSS memory of the worker process.
- `heartbeat_age_s` — gauge; seconds since last heartbeat ping.
- `activity_age_s` — gauge; seconds since last signal or DC event (detects "alive but stuck").

**Cost domain** (`hlq/cost/...`):
- `gcp_daily_usd` — gauge; estimated GCP spend today (sum across services).

For each metric, the spec must state:
- Which existing EventType(s) from the telemetry pipeline feed it (or "new instrumentation
  required").
- Whether it is emitted by the worker process directly (via Cloud Monitoring write API) or
  derived from a BQ query scheduled via Cloud Scheduler.

---

### 6.2 Structured logging

Define the **JSON log schema** every worker must emit. The spec must cover:

1. **Required fields in every log line:**
   - `timestamp` (ISO 8601, UTC)
   - `severity` (one of: DEBUG / INFO / WARNING / ERROR / CRITICAL)
   - `worker_id` (format: `worker/<strategy>/<symbol>/<env>`)
   - `trade_id` (UUID; present on all log lines within a trade lifecycle — null otherwise)
   - `event_type` (one of the 12 existing EventType names, or a new name if justified)
   - `message` (human-readable summary)
   - `payload` (structured dict of event-specific fields)
2. **Correlation ID rules:**
   - `trade_id`: generated at TRADE_ENTRY, propagated through all log lines and spans until
     TRADE_EXIT. This links TRADE_ENTRY ↔ TRADE_EXIT in BQ.
   - `worker_id`: present on all lines. Allows filtering one strategy×symbol stream.
   - `session_id`: from the existing SESSION_START event; spans a bot run.
3. **Log level per event type:** produce a mapping table `EventType → severity`. Examples:
   TICK → DEBUG, DC_EVENT → INFO, SIGNAL → INFO, TRADE_ENTRY → INFO, TRADE_EXIT → INFO,
   RECONNECT → WARNING, SESSION_START/END → INFO, ACCOUNT_SNAPSHOT → INFO,
   gate denial → WARNING, order error → ERROR, kill switch fired → CRITICAL.
4. **Cloud Logging sinks:**
   - Default sink: all logs → Cloud Logging (30-day retention per OQ5).
   - Archive sink: logs with severity ≥ INFO → GCS bucket `hlq-{env}-logs-archive`
     (90-day retention, NDJSON format, partitioned by date and `worker_id`).
   - BQ sink: TRADE_ENTRY, TRADE_EXIT, SIGNAL, GATE_DENIAL, KILL_SWITCH events →
     BQ table `hlq_telemetry.hlq_audit_log` (new table, schema specified below).
5. **Redaction rules** (coordinate with prompt 15 `IF-SECRET-REF`):
   - Private keys, mnemonics, and API secrets MUST NEVER appear in any log field.
   - Wallet addresses in `payload` are allowed (they are public on-chain); do not redact.
   - `HLQ_` env var values: redact in logs if the var name contains KEY, SECRET, or TOKEN.
6. **`hlq_audit_log` BQ table schema:** define columns.

---

### 6.3 Distributed tracing

Specify how a single market event flows end-to-end as a trace. The spec must define:

1. **Trace model:** one trace per signal attempt (from DC event detection to fill confirmation
   or gate denial). A trace has these spans:
   - `tick_receive`: exchange WS message received → normalized tick emitted.
   - `dc_detect`: tick → DC event confirmed (threshold crossed).
   - `strategy_signal`: DC event → Signal object produced.
   - `gate_check`: Signal → `IF-GATE-DECISION` verdict returned (one child span per gate).
   - `order_submit`: gate pass → order request sent to HL exchange.
   - `fill_confirm`: order submitted → fill acknowledged.
   Latency budget (inform, not enforce): total < 500 ms for a pilot system.
2. **Instrumentation approach:** OpenTelemetry Python SDK, Cloud Trace exporter (OQ4).
   Span context propagated via in-process context, NOT via network headers (same process).
3. **Sampling rates:** order-execution traces: 100%; tick-ingestion traces: 1% (OQ4).
4. **Trace → log correlation:** each log line MUST include `trace_id` and `span_id` fields
   (populated from the active OTel span context, or null when no span is active).
5. **Latency attribution table:** for each span, state: what clocks it, where the latency
   lives, and what a concerning threshold looks like at pilot scale.

---

### 6.4 SLOs / SLIs per lifecycle stage

For each stage, define the SLI (what is measured), the SLO target, the measurement window,
and the error budget implication. Use 28-day rolling window (OQ6). Calibrate to pilot scale.

Produce a table:

| Stage | SLI name | Measurement | SLO target | Error budget (28d) | Notes |
|-------|----------|-------------|------------|-------------------|-------|

**Required SLOs:**
1. **Data ingestion availability:** fraction of minutes with a live WS connection and
   non-stale data (staleness < 60s). Target: 95%.
2. **Signal-to-order latency:** p99 of `strategy_signal` + `gate_check` + `order_submit`
   span duration. Target: p99 < 2s.
3. **Reconciliation freshness:** fraction of 5-minute windows where a reconciliation
   completed within the last 5 minutes. Target: 95%.
4. **Order success rate:** fraction of submitted orders that result in a fill (not error or
   rejection). Target: 90% (exchange rejects are partially outside our control).
5. **Worker availability:** fraction of time `hlq/worker/up == 1` per worker.
   Target: 95% (pilot, not SLA-grade — this is a trading bot, not a customer product).

For each SLO: state the Cloud Monitoring SLO resource type (request-based vs window-based),
the good-event definition, and the total-event definition.

---

### 6.5 Alerting policies

Produce an alerting policy table. Every policy must have a name, condition, threshold,
severity, and routing. Routing follows OQ2: severity WARNING → email + Pub/Sub (agent-
triggered); severity ERROR/CRITICAL → email + Pub/Sub + (optionally) immediate page.

| Alert name | Condition | Threshold | Severity | Routing | Notes |
|------------|-----------|-----------|----------|---------|-------|

**Required alerts (minimum — add more as needed):**

1. **worker_down**: `hlq/worker/up == 0` for > 60s.
2. **ws_disconnected**: `hlq/data/data_staleness_s > 120` (2 min without data).
3. **daily_loss_warn**: `hlq/trading/daily_loss_pct > 0.016` (80% of the 2% kill threshold —
   warn before prompt 16's gate fires). Severity: WARNING so agent can investigate.
4. **daily_loss_critical**: `hlq/trading/daily_loss_pct > 0.019` (95% of kill threshold).
   Severity: CRITICAL; route to Paul immediately.
5. **reconciliation_stale**: `hlq/execution/reconciliation_age_s > 300`.
6. **reconciliation_drift_high**: `hlq/execution/reconciliation_drift > 0.1` (10% position
   size drift — tune this after understanding position sizes in prod).
7. **order_error_spike**: `hlq/execution/order_errors` rate > 3 per 5 min.
8. **secret_access_anomaly**: unusual Secret Manager access pattern — define how to detect
   (Cloud Audit Logs → log-based metric → alert). Coordinate with prompt 15.
9. **cost_overrun**: `hlq/cost/gcp_daily_usd > 5` (pilot ceiling per OQ9).
10. **strategy_stuck**: `hlq/worker/activity_age_s > HLQ_ACTIVITY_TIMEOUT_S` while
    `hlq/worker/up == 1` (alive but stuck; no signal/DC event for 5 minutes).

For each alert:
- State the Cloud Monitoring alerting condition type (metric threshold, MQL query, or
  log-based metric).
- Identify if the Pub/Sub-triggered agent loop should auto-remediate (e.g. restart a stuck
  worker) or only investigate and report to Paul.
- Reference the gate or kill-switch contract (`IF-KILLSWITCH`, `IF-GATE-DECISION`) where
  the alert is a precursor to a gate action.

---

### 6.6 Health checks & heartbeats

Define health semantics for every worker type. The spec must cover:

1. **Heartbeat emission:** each worker emits a `HEARTBEAT` log event (new EventType) and
   increments an internal counter every `HLQ_HEARTBEAT_INTERVAL_S` (default: 30s).
   The `hlq/worker/heartbeat_age_s` metric is derived from the last heartbeat timestamp.
2. **Liveness probe** (is the process alive?):
   - Cloud Run: built-in TCP health check on a `/healthz` HTTP endpoint (add a minimal HTTP
     server in each worker, even though the worker is primarily a WS client).
   - CE MIG: MIG autohealing checks the same `/healthz` endpoint.
   - Pass condition: HTTP 200 with `{"status": "alive", "worker_id": "..."}`.
   - Failure → restart (handled by compute substrate); emit `hlq/worker/restarts` counter.
3. **Readiness probe** (is the worker ready to trade?):
   - Additional endpoint `/readyz`.
   - Pass condition: WS connected, at least one tick received in last 60s, no active
     kill-switch on this worker, last secret fetch < 24h ago.
   - Failure → remove from any load balancer (if present); alert but do NOT restart (a not-
     ready worker may be in a legitimate startup or reconnect phase).
4. **"Alive but stuck" detection** (OQ8):
   - Liveness OK + `hlq/worker/activity_age_s > HLQ_ACTIVITY_TIMEOUT_S` (default 300s).
   - Triggers `strategy_stuck` alert (§6.5 item 10).
   - Agent loop investigates: check last DC event, check market data feed, check gate state.
   - Auto-remediation: if the cause is a stale data feed, the agent may restart the data
     feed component (within autonomy band, D2). If cause is unknown, notify Paul.
5. **Health state machine:** define states: `STARTING → READY → ACTIVE → STUCK → DEGRADED
   → STOPPED`. State transitions and the metric/log events that trigger each.

---

### 6.7 Telemetry mapping (`IF-TELEMETRY-EVENT`, co-owned with prompt 13)

This section fully specifies `IF-TELEMETRY-EVENT`. It is the canonical reference for how
the existing telemetry pipeline maps to the new observability layer. Prompt 13 owns the
upstream event production; prompt 17 (this spec) owns the downstream metric + log binding.

**Note to consuming agent:** this section is co-owned. When writing the spec, write the
mapping as clearly as possible. Flag any conflicts with prompt 13 as `@paul` items. Do NOT
silently redefine event fields that 13 may already define in `IF-MARKETDATA-EVENT`.

#### 6.7.1 Existing EventType → BQ table mapping (reconcile + extend)

Reproduce the existing 12 EventTypes and their BQ table destinations. Then add:
- Which metric(s) in §6.1 each EventType feeds.
- Which log severity it should carry (from §6.2 log-level table).
- Whether a trace span is associated with it (from §6.3).

| EventType | BQ table | Metrics fed | Log severity | Trace span |
|-----------|----------|-------------|--------------|------------|

The 12 existing EventTypes (from codebase MEMORY) are:
`TICK`, `DC_EVENT`, `SIGNAL`, `TRADE_ENTRY`, `TRADE_EXIT`, `RECONNECT`,
`SESSION_START`, `SESSION_END`, `ACCOUNT_SNAPSHOT`, `FILL`, `MOMENTUM_UPDATE`,
`KILL_SWITCH` (verify against actual code; note `KILL_SWITCH` may not be emitted yet).

#### 6.7.2 New EventTypes required

State any new EventTypes this spec requires that prompt 13 must add to its implementation.
At minimum: `HEARTBEAT`, `GATE_DENIAL` (if not already emitted by prompt 16's
`IF-GATE-DECISION`), `RECONCILIATION_RESULT`. For each new type, specify required fields.

#### 6.7.3 BQ `trades` schema debt — migration spec

The existing BQ `trades` table is missing columns introduced in Mar 2026:
- `trade_id` (STRING, UUID) — links TRADE_ENTRY ↔ TRADE_EXIT.
- `mfe_pct` (FLOAT64) — max favorable excursion percentage.
- `mae_pct` (FLOAT64) — max adverse excursion percentage.
- `dc_event_type` (STRING), `dc_start_price` (FLOAT64), `dc_end_price` (FLOAT64),
  `dc_duration_s` (INT64), `dc_threshold` (FLOAT64) — DC context columns.

Specify:
- Migration DDL (BigQuery `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`).
- Backward compatibility guarantee: existing rows get NULL for new columns (BQ default).
- Which service/job runs the migration (Cloud Build step in CI/CD → reference prompt 19).
- How the telemetry writer handles old vs new schema (emit new fields; BQ ignores extras
  for old schema, adds them for new schema — document the safe rollout).

#### 6.7.4 `ticks` table as gold source

Document that `hlq_telemetry.ticks` (15M+ rows) is the gold source for long-window analysis
when the HL `candleSnapshot` API cap (~5000 candles / ~3.5d at 1m) is insufficient.
Specify the canonical SQL pattern for bucketing ticks into per-minute OHLC:

```sql
-- Canonical pattern (consumer agents reference this)
SELECT
  DATE_TRUNC(timestamp, MINUTE) AS minute,
  symbol,
  MIN(price) AS low,
  MAX(price) AS high,
  ARRAY_AGG(price ORDER BY timestamp LIMIT 1)[OFFSET(0)] AS open,
  ARRAY_AGG(price ORDER BY timestamp DESC LIMIT 1)[OFFSET(0)] AS close,
  COUNT(*) AS tick_count
FROM `{project}.hlq_telemetry.ticks`
WHERE symbol = @symbol
  AND timestamp BETWEEN @start AND @end
GROUP BY 1, 2
ORDER BY 1
```

State partitioning/clustering recommendations for the ticks table to keep this query cheap.

---

### 6.8 Implementation notes & rollout order

State the recommended implementation order (what to build first to get observability
standing up incrementally). Example guidance for the spec writer to flesh out:

1. Structured logging (highest value first — enables everything else to be debugged).
2. Heartbeat + liveness/readiness endpoints (enables alerting on worker state).
3. Core metric emission (worker/up, data/staleness, trading/daily_loss_pct, execution/
   reconciliation_age_s — the four that tie to SLOs and alerts).
4. Alert policies for the critical path (worker_down, ws_disconnected, daily_loss alerts).
5. Tracing (add after the core metrics are stable — lower urgency for pilot).
6. Full metric taxonomy + all alert policies.
7. BQ `trades` schema migration (safe, backward-compatible, can run anytime).

---

### 6.9 Open questions / cross-prompt conflicts

The spec must list any decisions that remain unresolved after applying the defaults from §5
above, and any apparent conflicts with other prompts' ownership domains. Flag with `@paul`.

**Seed questions for the consuming agent to resolve or flag:**

- `@paul OQ-17-A`: Prompt 10's compute substrate decision (Cloud Run vs CE MIG) affects how
  liveness/readiness probes are wired. The spec provides both paths; confirm which once
  prompt 10's spec exists.
- `@paul OQ-17-B`: Prompt 16 may emit `IF-GATE-DECISION` events that are not currently in
  the 12 EventType list. Confirm with prompt 16 author whether `GATE_DENIAL` should be
  added to the telemetry pipeline (owned by 13) or handled as a log-only event (owned by
  17). Both specs need to agree.
- `@paul OQ-17-C`: `IF-TELEMETRY-EVENT` is co-owned with prompt 13. The consuming agent
  for this prompt should NOT redefine `IF-MARKETDATA-EVENT` fields. Any new fields on
  existing EventTypes must be proposed to 13 and flagged here.
- `@paul OQ-17-D`: Cloud Monitoring custom metrics have a per-project cost (~$0.01/metric
  series/month). At the cardinality budget in OQ3, total series ≈ strategy_count ×
  symbol_count × env_count × metric_count. Confirm this is acceptable at pilot scale.

---

## 7. Interface contracts you own

When writing your spec, append the following rows to the Interface Contract Registry
(context pack §6). Use the exact contract IDs. Fill the "Summary" column with the precise
definition from your spec.

### Contract: `IF-METRIC-NAME` (OWNER: prompt 17)

| Field | Value |
|-------|-------|
| Contract ID | `IF-METRIC-NAME` |
| Owner | Prompt 17 (this spec) |
| Consumers | Prompts 18 (dashboards), 21 (param tuning uses metrics for health signals), 22 (agent roles monitor via metrics) |
| Status | Define in your spec; mark TBD → DEFINED once spec is written |
| Summary | Full table of `custom.googleapis.com/hlq/<domain>/<metric>` metrics; labels (strategy, symbol, env[, worker_id]); types; units. See §6.1 of this spec. |

The consuming agent MUST add this row to the context pack §6 registry when writing the spec.

### Contract: `IF-TELEMETRY-EVENT` (CO-OWNED: prompts 13 and 17)

| Field | Value |
|-------|-------|
| Contract ID | `IF-TELEMETRY-EVENT` |
| Owner | Prompts 13 (event production, NDJSON→BQ pipeline) AND 17 (metric+log binding) |
| Consumers | All prompts (it is the telemetry backbone) |
| Status | TBD → DEFINED once both specs agree |
| Summary | 12 existing EventTypes → 7 BQ tables; new EventTypes (HEARTBEAT, GATE_DENIAL, RECONCILIATION_RESULT); BQ trades schema migration (adds trade_id, mfe_pct, mae_pct, DC context cols). See §6.7 of this spec. |

**Co-ownership protocol:** prompt 17's spec defines the metric + log binding half. Prompt
13's spec defines the event production + BQ schema half. Conflicts go to `@paul`.
The consuming agent for prompt 17 must NOT write schema definitions for the upstream
`IF-MARKETDATA-EVENT` fields — leave those rows owned by 13.

---

## 8. Acceptance criteria

Paul verifies the spec is complete when ALL of the following are true:

- [ ] §6.1 metric table has ≥ 20 rows, every lifecycle stage covered, no row is "TBD".
- [ ] §6.2 log schema has all required fields, a complete EventType → severity table, all
  four sink definitions (Cloud Logging default, GCS archive, BQ audit), and redaction rules.
- [ ] §6.3 trace model names every span in the order→fill path with a latency budget.
- [ ] §6.4 has exactly 5 SLO definitions, each with SLI, target, window, and error budget.
- [ ] §6.5 alerting table has ≥ 10 rows; every alert states auto-remediation intent and
  references a gate/kill-switch contract where applicable.
- [ ] §6.6 health check section defines liveness, readiness, and stuck probes; states the
  health state machine with all transitions.
- [ ] §6.7 telemetry mapping table is complete for all 12 EventTypes + ≥ 3 new EventTypes;
  BQ `trades` migration DDL is present; ticks gold-source SQL is present.
- [ ] §6.8 rollout order is spelled out (≥ 7 numbered steps).
- [ ] §6.9 lists all cross-prompt conflicts with `@paul` tags; none are silently resolved
  by overstepping ownership boundaries.
- [ ] Both contract rows (`IF-METRIC-NAME`, `IF-TELEMETRY-EVENT`) are present in §7 with
  non-empty Summary fields.
- [ ] No secrets, private keys, or sensitive values appear anywhere in the spec.
- [ ] The spec is self-consistent with the context pack (naming conventions, metric
  namespace, BQ table names, env vars all match §5).

---

## 9. Handoff

**Downstream prompts that consume this spec's outputs:**

| Downstream prompt | What they need from this spec |
|-------------------|-------------------------------|
| 18 (Dashboards) | The full `IF-METRIC-NAME` table (§6.1) — every metric name, type, label, and unit. 18 builds panels directly from these. |
| 21 (Param tuning) | `hlq/trading/*` and `hlq/strategy/*` metrics for strategy health signals; SLO definitions. |
| 22 (Agent roles) | Alert routing table (§6.5) — which alerts trigger which agent loops; autonomy-band check for auto-remediation. |
| 23 (Agent skills) | Alert Pub/Sub topic name (`hlq-{env}-alerts`), log sink patterns for agent queries, heartbeat/stuck semantics for the `monitor-ops` skill. |
| 19 (CI/CD) | BQ `trades` migration DDL (§6.7.3) — runs as a Cloud Build step. |

**One-paragraph summary to pass to downstream agents:**

Prompt 17 produces the observability layer spec. Its key outputs are: (1) `IF-METRIC-NAME` —
a full taxonomy of `custom.googleapis.com/hlq/<domain>/<metric>` custom metrics covering
data, strategy, execution, trading, worker, and cost domains, with labels capped to
strategy×symbol×env for cardinality control; (2) structured JSON logging with `trade_id`
and `worker_id` correlation IDs, Cloud Logging / GCS / BQ audit sinks, and redaction rules
coordinated with prompt 15; (3) OpenTelemetry Cloud Trace spans for the market-event→fill
path; (4) five SLOs (ingestion availability, signal-to-order latency, reconciliation
freshness, order success rate, worker availability) on a 28-day rolling window at pilot
scale; (5) ≥ 10 alert policies routing to Paul via email and to agent loops via Pub/Sub;
(6) liveness / readiness / stuck health probes per worker; and (7) the co-owned
`IF-TELEMETRY-EVENT` telemetry mapping — reconciling the existing 12 EventType → 7 BQ table
pipeline with the metric layer, specifying 3 new EventTypes, and providing the backward-
compatible DDL migration for the stale BQ `trades` table (adds `trade_id`, `mfe_pct`,
`mae_pct`, and DC context columns).

**Co-ownership note for @paul — `IF-TELEMETRY-EVENT`:**
This contract is jointly owned by prompts 13 and 17. Prompt 13 owns the upstream half
(event production, NDJSON serialization, GCS write, BQ load). Prompt 17 owns the downstream
half (metric binding, log severity, trace span association). Neither prompt should rewrite
the other's half. When running Sessions 2 and 3 (see orchestration guide §6), ensure the
specs for 13 and 17 are reviewed together for consistency before proceeding to Tier 4.
Any field-level conflicts on shared EventType schemas must be resolved by Paul before the
implementation phase begins.
