# Prompt 21 — Param Tuning & Strategy Monitoring

> **Tier 4 prompt.** Hand this file, plus the context pack path and the upstream spec paths
> listed below, to a fresh Claude agent. The agent fills the embedded spec skeleton (§6) and
> writes the result to `trading-agent/docs/production/specs/21-param-tuning-strategy-monitoring.md`.
> It also registers the one owned contract in the context pack §6 registry.

---

## 1. Role & mission

You are authoring the **Param Tuning & Strategy Monitoring spec** for the Hyperliquid
production trading system. This is the intelligence layer that watches live strategy
performance, detects when a param set has drifted from its optimum, and closes the
retune loop: monitor → detect → propose → validate → gate → apply → observe.

Your single deliverable is a complete, unambiguous spec that:

- Defines the **closed-loop retune cycle** with an explicit autonomy boundary (which steps an
  agent executes without approval, which steps require Paul to approve).
- Defines a **per-strategy×symbol health score** with numeric thresholds for HEALTHY /
  DEGRADED / HALT states — grounded in the real failure modes observed in this codebase.
- Defines **drift and regime detection** so the system knows _when_ a param set that was
  once optimal is no longer, before losses accumulate.
- Specifies **param versioning and provenance** so every change is auditable, attributed,
  and reversible.
- Enumerates **auto-retune-within-limits** — the exact autonomous adjustments permitted and
  their bounds — versus the human-gated ones.
- Specifies the **A/B and shadow testing** protocol before any live param switch.
- Defines **halt-a-strategy criteria** grounded in the repo's real halts (patient stopped,
  ethereum 0 trades, threshold-too-high).

This spec must produce something a build agent or engineer can implement from scratch with
no further design decisions. Pseudocode and tables are preferred to prose wherever logic is
involved.

---

## 2. Required reading

Read these documents **in full** before touching the spec skeleton:

1. `trading-agent/docs/production/01-shared-context-pack.md` — locked decisions, risk
   envelope §4, naming conventions §5, contract registry §6, ownership map §8, glossary §9.
   This file wins every conflict.

2. Upstream spec `specs/16-risk-gates-killswitch.md` — the limit table (§6.2), the
   autonomy-band enforcement logic (§6.8), `IF-GATE-DECISION` (§6.7), and `IF-KILLSWITCH`
   (§6.6). All autonomous retune actions must pass these gates before applying. If this spec
   does not yet exist, use the context pack §4 risk envelope and the context pack §6
   registry entry as the ground truth, and note the dependency explicitly.

3. Upstream spec `specs/17-observability-monitoring.md` — the `IF-METRIC-NAME` taxonomy
   (§6.1), the BQ telemetry mapping (§6.7), and the alerting policy table (§6.5). The health
   scorer consumes metrics and BQ; retune triggers integrate with the alert routing.
   If this spec does not yet exist, use the metric names in the context pack §5 naming
   convention, the existing 7 BQ tables (`ticks`, `dc_events`, `signals`, `trades`, `fills`,
   `sessions`, `account_snapshots`), and the MEMORY note on the `ticks` gold source.

4. Upstream spec `specs/20-verification-validation.md` — the `IF-PROMOTION-GATE` contract,
   promotion criteria, and the significance threshold (~30 trades). Retune validation MUST
   invoke the promotion gate before any candidate param set goes live. If this spec does not
   yet exist, use 30 trades as the default significance threshold and flag the dependency.

For grounding in the actual param space, skim before writing:
- `trading-agent/src/strategies/dc_adaptive/config.py` — the `DCAdaptiveConfig` dataclass;
  all tunable params are named here.
- `trading-agent/src/exit_tuner/` — the `joint_grid` / `sweep_sl` / `sweep_tp` optimizer;
  this is the retune engine for SL/TP candidates.
- `trading-agent/src/scaling_laws/` — the `analyzer.py` and `cli.py`; overshoot
  distributions from this module drive adaptive TP calibration.
- `trading-agent/src/forward_observer/` — the forward tracker and scorer; the shadow-test
  mechanism before a live param switch.

---

## 3. Locked decisions

Honor all context pack §2 locked decisions. Key ones for this spec:

| # | Decision | Implication for this spec |
|---|----------|--------------------------|
| D2 | Agents autonomous inside hard risk limits; breach → human gate | The autonomy boundary (§6.4) must be encoded as an explicit pass/deny rule, not a guideline. |
| D3 | Greenfield design, existing modules mapped in | `exit_tuner`, `scaling_laws`, `forward_observer`, `backtesting` are the retune engine building blocks — wrap, don't replace them. |
| D4 | Strategy-agnostic framework | Health scoring and retune cycle must generalize across `dc_adaptive`, `dc_trend_adaptive`, `dc_vol_adaptive`, `archon`; not hardcoded to one. |
| D7 | Pilot: $100–$1,000, ≤2%/day loss | Health thresholds and halt criteria must be calibrated to this scale; a $3 loss over 3 days is meaningful, not noise. |
| D11 | HL mainnet; testnet for validation | Shadow tests run on testnet; param candidates validated via `IF-PROMOTION-GATE` before live application. |
| Context pack §7 | Round-trip taker fee ≈ 0.07%; fee ratio is the #1 profitability killer | Health score MUST include a fee ratio dimension; fee ratio > 1.0 is a HALT condition. |

Additional local locked decisions for this spec:

| # | Decision |
|---|----------|
| L1 | Retune cadence is **on-degradation-trigger + weekly review**, NOT continuous. Continuous retuning overfits to noise. |
| L2 | Minimum observation before any retune: consume spec 20's significance threshold (~30 closed round-trip trades). Below this floor, the health score is PROVISIONAL and no autonomous retune is permitted. |
| L3 | This spec owns health scoring, drift detection, param versioning, and the retune loop. It does NOT set the risk limits (prompt 16), does NOT define the promotion gate criteria (prompt 20), and does NOT define the agent org (prompt 22). |
| L4 | Every param change, autonomous or human-approved, is written to a versioned param store with full provenance before the worker reloads it. Backward-in-time revert must be possible without code changes. |
| L5 | The health score is per-strategy×symbol worker. Aggregated portfolio health is prompt 22's escalation concern. |

---

## 4. Scope & non-goals

**This spec OWNS:**
- The closed-loop retune cycle definition, including the autonomy boundary map.
- Strategy-health scoring formula (per worker): dimensions, weights, thresholds, state machine.
- Drift and regime detection logic (overshoot distribution shift, regime change, param staleness).
- The param versioning and provenance schema (`IF-PARAM-VERSION`).
- Auto-retune-within-limits: exact permitted autonomous adjustments and their hard bounds
  for dc_adaptive params (`threshold`, `sensor`, `sl`, `tp`, `trail`,
  `min_profit_to_trail_pct`, `min_tp_pct`, `tp_fraction`).
- A/B and shadow testing protocol (how candidates are validated before live switch).
- Halt-a-strategy criteria (feeds `IF-KILLSWITCH` and prompt 22 escalation).
- The retune cadence and minimum-observation gate.

**Explicit non-goals (do NOT decide these — defer to the owning prompt):**
- Risk limits, gate semantics, kill-switch implementation → prompt 16. Reference by param
  name only (`MAX_DAILY_LOSS_PCT`, `MAX_POSITION_USD_PER_STRATEGY`, etc.).
- Promotion gate criteria and testnet validation → prompt 20. Consume `IF-PROMOTION-GATE`.
- Agent roles, approval workflows, escalation paths → prompt 22. This spec says "requires
  human approval" or "agent may act autonomously"; prompt 22 operationalizes that.
- Metric / log / alert infrastructure → prompt 17. This spec names the metrics it reads; it
  does NOT define how they are emitted or wired.
- Dashboard layout or P&L reporting → prompt 18.
- CI/CD, deployment, rollback mechanics for code changes → prompt 19. This spec handles
  param changes only, not code deployments.
- Evals of the agent's own tuning performance → prompt 24. This spec instruments the data;
  prompt 24 scores the agent.

---

## 5. Open questions & defaults

Decide each in the spec. Use the stated default unless you have strong evidence from upstream
specs or codebase history to choose differently. Flag anything genuinely requiring Paul's
input with `@paul` — do not block on it, use the default and move on.

| # | Question | Default | Rationale |
|---|----------|---------|-----------|
| OQ1 | How often does the scheduled weekly review run? | **Sunday 02:00 UTC** via Cloud Scheduler | Low-traffic window; aligns with the weekly review cadence in the orchestration guide. |
| OQ2 | What is the minimum number of closed trades before a retune is allowed? | **30 trades** (reuse spec 20's significance threshold) | Fewer trades → metrics are noise-dominated; matches the documented backtest significance bar. |
| OQ3 | What is the backtest window for retune candidates? | **7 days of 1m candles** (HL API cap is ~3.5d; fall back to BQ ticks if > 3.5d) | Matches existing backtest sweep defaults; covers multiple market regimes. |
| OQ4 | How is "degraded" vs "halt" threshold calibrated for the pilot ($100–$1,000 book)? | **Degraded: net P&L < −$2.00/week OR win rate (net of fees) < 45% over last 30 trades OR fee ratio > 0.7. Halt: net P&L < −$5.00/week OR fee ratio > 1.0 OR no trades in 7d** | Grounded in observed failures: patient −$17.65/14d in bull run; HYPE −$4.06/14d at 0.2% threshold; ethereum 0 trades/7d. |
| OQ5 | Which params are in the autonomous retune band vs human-gated? | See §6.4 autonomy table. Core: `tp_fraction`, `min_tp_pct`, `trail_pct`, `min_profit_to_trail_pct` are auto-adjustable within tight bounds. `threshold`, `sl`, `sensor`, `direction_filter`, `allow_reversals` are human-gated. | Threshold is the #1 parameter (MEMORY); changing it moves the strategy to a different regime. |
| OQ6 | Where does the param version store live? | **BQ table `hlq_telemetry.hlq_param_versions`** (new table, schema in §6.5) + in-memory hot config per worker | BQ for audit trail; in-memory for zero-latency reads. Hot-reload via `on_param_update` callback (coordinate with spec 12's worker model). |
| OQ7 | What is the shadow test duration before a param switch? | **24 hours of forward observation OR 10 completed trades on testnet**, whichever comes first | Matches `forward_observer` module's default 12h window; extended to 24h for safety. @paul: confirm if 24h is too long for fast-moving regimes. |
| OQ8 | How many retune proposals can be queued simultaneously per worker? | **1 (single pending proposal per worker)** | Prevents proposal-queue confusion; a new retune trigger replaces the pending one if DEGRADED state persists. |
| OQ9 | What triggers an immediate halt (skip DEGRADED, go straight to HALT)? | Fee ratio > 1.0, or net P&L loss rate exceeding `MAX_DAILY_LOSS_PCT` (triggers prompt 16's G5 gate independently), or 0 trades in 7 days | These are the real cases: HYPE fees 275% of gross, ethereum 0 trades/7d. |
| OQ10 | Is the health score public to other agents or internal only? | **Public via BQ `hlq_telemetry.hlq_health_scores` table** (schema in §6.3) | Prompt 22 (agent roles) and prompt 24 (evals) both need it. Read-only to consumers. |
| OQ11 | How does the spec detect the "sensor overshoot contamination" bug (sensor-threshold events inflating the overshoot tracker with tiny values)? | **Explicitly: only overshoots from events where `dc_threshold == trade_threshold` (not sensor_threshold) are fed to the OvershootTracker** | This is a documented, recurrent bug (MEMORY: sensor overshoots 0.1–0.3% pull TP to floor). The health check must verify this invariant in live telemetry. |
| OQ12 | Should adaptive TP collapse detection be an automated halt or a WARNING? | **WARNING + retune trigger** (not immediate halt) | The patient degradation in bull run (adaptive TP ~0.85% vs SL 5%) was not an emergency stop situation; it needed a param retune, not a kill. Immediate halt is reserved for fee ratio > 1.0 or no-trade conditions. |

---

## 6. Spec skeleton to fill

> **Instructions for the consuming agent:** Fill every `[FILL]` placeholder with concrete
> decisions, pseudocode, tables, or schema — not vague prose. Preserve all headings.
> "TBD" is not acceptable in the final spec. Apply the §5 defaults where indicated unless
> upstream specs provide better values. Flag any cross-prompt conflicts with `@paul`.

---

### 6.1 Overview & retune loop architecture

[FILL: 2–3 paragraphs covering:]
- [FILL: The role of this layer in the lifecycle: the feedback loop after execution and
  reconciliation that improves strategy performance over time without human micromanagement.]
- [FILL: The fundamental tension this spec resolves: agents must be autonomous enough to
  prevent degraded strategies from running indefinitely, but must not overfit to noise or
  exceed the risk envelope. The resolution: autonomy only inside a small, bounded param band;
  everything else is human-gated via the approval path defined in prompt 22.]
- [FILL: The PROVISIONAL state: below the minimum-observation threshold (~30 trades), no
  retune is allowed and health score is provisional. This prevents early-trade overfitting,
  which was the root cause of the 0.2% threshold disaster (79 trades, −$4.06, fees 275%
  of gross — threshold chosen without enough evidence).]

---

### 6.2 The closed-loop retune cycle

Draw the complete cycle as a labeled diagram in ASCII or Mermaid, then annotate each step
with (A) = agent-autonomous, (H) = human-gated, (G) = gate-checked (runs through
`IF-GATE-DECISION` from spec 16). The cycle has exactly these phases:

```
[MONITOR] → [SCORE] → [DETECT DRIFT] → [PROPOSE] → [SHADOW TEST] → [VALIDATE] → [GATE] → [APPLY] → [OBSERVE]
    ↑                                                                                                     |
    └─────────────────────────────────────── feedback ───────────────────────────────────────────────────┘
```

[FILL: For each phase in the cycle, produce a row in this table:]

| Phase | Agent or Human | Spec 16 gate required? | Description | Output |
|-------|---------------|------------------------|-------------|--------|
| MONITOR | [FILL: A] | No | [FILL: continuous polling of BQ + metrics for live performance data] | [FILL: health score update] |
| SCORE | [FILL: A] | No | [FILL: compute per-worker health score, classify HEALTHY/DEGRADED/HALT/PROVISIONAL] | [FILL: health score record written to BQ] |
| DETECT DRIFT | [FILL: A] | No | [FILL: overshoot distribution shift, regime change, param staleness checks] | [FILL: drift signal: none / soft / hard] |
| PROPOSE | [FILL: A for auto-band; H for out-of-band] | Autonomy check only | [FILL: run exit_tuner + scaling_laws to generate candidate params; classify as in-band or out-of-band] | [FILL: candidate param set + proposed delta + evidence bundle] |
| SHADOW TEST | [FILL: A] | No | [FILL: deploy candidate to testnet forward_observer; run for 24h or 10 trades] | [FILL: shadow scorecard] |
| VALIDATE | [FILL: A] | Invoke `IF-PROMOTION-GATE` | [FILL: run spec 20's promotion gate on the shadow scorecard + backtest results] | [FILL: promotion verdict: pass/fail] |
| GATE | [FILL: A for in-band; H for out-of-band] | Yes (`IF-GATE-DECISION`) | [FILL: spec 16 autonomy check; in-band proposals that pass gate proceed; out-of-band stops here and opens approval request] | [FILL: gate verdict] |
| APPLY | [FILL: A for in-band + gate pass; H otherwise] | Yes (write-back) | [FILL: write new param version to store; worker hot-reloads via on_param_update] | [FILL: new param version record] |
| OBSERVE | [FILL: A] | No | [FILL: monitor post-apply performance for one retune window; detect regression] | [FILL: if regression detected, auto-revert to prior version (in-band only)] |

[FILL: Mark the autonomy boundary explicitly on the diagram. The boundary is the line between
GATE and APPLY: in-band changes cross it autonomously; out-of-band changes require Paul's
approval action before APPLY may proceed.]

[FILL: Define regression detection in OBSERVE: if health score worsens by > X% relative to
the pre-apply baseline within the observation window, auto-revert to the prior param version.
Use the §5 defaults (OQ7 window, OQ2 trade count) to define "observation window" and
"enough data to assess regression".]

---

### 6.3 Strategy-health scoring

The health score is computed per `worker/<strategy>/<symbol>/<env>` on every
SCORE cycle. It gates the decision to stay HEALTHY, trigger a retune, or halt.

#### 6.3.1 Score dimensions

[FILL: Define each dimension with its formula, input data source, and the weight or
threshold used to classify the overall health state. Ground every threshold in the
documented empirical results in the MEMORY and codebase, not arbitrary round numbers.]

Produce a table:

| Dimension | Symbol | Formula | Data source | HEALTHY | DEGRADED | HALT |
|-----------|--------|---------|-------------|---------|----------|------|
| Net P&L rate | `pnl_rate` | [FILL: net_pnl_usd / calendar_days over last 30 trades] | BQ `trades` | [FILL: > −$2/week] | [FILL: −$5/week to −$2/week] | [FILL: < −$5/week] |
| Win rate (net of fees) | `win_rate_net` | [FILL: fraction of trades with net_pnl_usd > 0, over last 30 trades] | BQ `trades` | [FILL: > 55%] | [FILL: 45%–55%] | [FILL: < 45%] |
| Fee ratio | `fee_ratio` | [FILL: sum(total_fees_usd) / abs(sum(gross_pnl_usd)) over last 30 trades; if gross_pnl_usd = 0 then infinity] | BQ `trades` | [FILL: < 0.5] | [FILL: 0.5–1.0] | [FILL: ≥ 1.0] |
| Live vs backtest divergence | `lb_divergence` | [FILL: abs(live_win_rate_net − backtest_win_rate) over the matched param version's evaluation window] | BQ `trades` + param version record | [FILL: < 10pp] | [FILL: 10pp–25pp] | [FILL: > 25pp] |
| Adaptive TP / SL ratio | `tp_sl_ratio` | [FILL: median(effective_tp_pct) / sl_pct over last 30 trades; measures R/R inversion] | BQ `trades` telemetry + config | [FILL: > 0.5] | [FILL: 0.25–0.5] | [FILL: < 0.25] |
| Trade activity | `activity` | [FILL: trades completed in last 7 calendar days; scaled to expected_rate from backtest] | BQ `trades` | [FILL: ≥ expected_rate × 0.5] | [FILL: expected_rate × 0.1 to × 0.5] | [FILL: 0 trades in 7d] |
| Drawdown | `drawdown` | [FILL: peak-to-trough net_pnl_usd over the rolling window, normalized by deployed capital] | BQ `trades` | [FILL: < 1.5%] | [FILL: 1.5%–3%] | [FILL: > 3% or triggers G5 in spec 16] |

[FILL: Note the two specific failure modes this scoring MUST catch:]

**Failure mode 1 — Adaptive TP collapse (patient in bull run 2026-05-29):**
When `tp_sl_ratio < 0.25` (effective TP ~0.85% vs SL 5%), the strategy has inverted R/R and
every loss costs 6× every win. The `tp_sl_ratio` dimension catches this directly. The
health score classifies HALT at `tp_sl_ratio < 0.25`. Response: stop new entries, trigger
retune of `tp_fraction`, `min_tp_pct`, and `default_tp_pct`.

**Failure mode 2 — Sensor overshoot contamination (documented in MEMORY):**
When sensor-threshold DC events are incorrectly fed to the OvershootTracker, median tracked
overshoot collapses from ~1.25% (trade-threshold events only) to ~0.3% (mixed), pulling
adaptive TP toward `min_tp_pct`. The invariant checker (§6.7 invariant checks) detects this
via BQ `dc_events`: if `AVG(overshoot_pct) WHERE dc_threshold = sensor_threshold`
contributes to the OvershootTracker's rolling window, it is a bug. Classify as HALT for this
worker; the fix is a code bug, not a param change.

#### 6.3.2 Overall health state machine

[FILL: Define the aggregation rule. The overall state is the most severe single-dimension
state, with the exception that PROVISIONAL overrides all (below OQ2 minimum trades, no
state other than PROVISIONAL is assigned). Provide explicit pseudocode:]

```python
def compute_health_state(dims: dict[str, str], trade_count: int) -> HealthState:
    # [FILL: pseudocode — check PROVISIONAL first, then HALT conditions,
    # then DEGRADED, else HEALTHY]
    ...
```

[FILL: Define the HealthState enum values: PROVISIONAL, HEALTHY, DEGRADED, HALT.]

#### 6.3.3 Health score record schema

[FILL: Define the BQ table `hlq_telemetry.hlq_health_scores` schema. Every SCORE cycle
writes one row. Schema must include:]

| Column | Type | Description |
|--------|------|-------------|
| `scored_at` | TIMESTAMP | [FILL] |
| `worker_id` | STRING | [FILL: `worker/<strategy>/<symbol>/<env>`] |
| `param_version_id` | STRING | [FILL: FK to hlq_param_versions; which param set was active] |
| `trade_count` | INT64 | [FILL: trades in the scoring window] |
| `pnl_rate_usd_per_week` | FLOAT64 | [FILL] |
| `win_rate_net` | FLOAT64 | [FILL] |
| `fee_ratio` | FLOAT64 | [FILL] |
| `lb_divergence_pp` | FLOAT64 | [FILL: live vs backtest win rate divergence in percentage points] |
| `tp_sl_ratio` | FLOAT64 | [FILL] |
| `activity_trades_7d` | INT64 | [FILL] |
| `drawdown_pct` | FLOAT64 | [FILL] |
| `health_state` | STRING | [FILL: PROVISIONAL / HEALTHY / DEGRADED / HALT] |
| `drift_signal` | STRING | [FILL: none / soft / hard — from §6.4] |
| `notes` | STRING | [FILL: optional free-text from agent, e.g. "sensor contamination detected"] |

---

### 6.4 Drift and regime detection

Drift detection runs as part of DETECT DRIFT phase. It answers: is this param set still
appropriate for the current market regime?

#### 6.4.1 Overshoot distribution shift

[FILL: Define the test. The expected overshoot distribution is stored in the param version
record (captured at promotion time via `scaling_laws` module). At each scoring cycle:]

```python
def detect_overshoot_shift(
    current_overshoots: list[float],  # from BQ dc_events, last N events at trade_threshold
    baseline_p50: float,              # from param version record
    baseline_p75: float,
    window_min_events: int = 20,
) -> DriftSignal:
    # [FILL: if len(current_overshoots) < window_min_events: return DriftSignal.NONE (not enough data)]
    # [FILL: compute current p50 and p75 from current_overshoots]
    # [FILL: soft drift: current p50 < baseline_p50 * 0.6 OR current p50 > baseline_p50 * 1.8]
    # [FILL: hard drift: current p50 < baseline_p50 * 0.4 OR current p50 > baseline_p50 * 2.5]
    # [FILL: return DriftSignal.SOFT, HARD, or NONE]
    ...
```

[FILL: Explain the implication: if the overshoot distribution has shifted down (market is
choppier, overshoots are smaller), the current `tp` may be unreachable and the strategy
will rely on the trailing stop or `min_tp_pct` floor. Recommend retuning `tp_fraction` and
`min_tp_pct` downward. If shifted up (trending market), current TP is too conservative and
the strategy leaves profits on the table — recommend retuning upward. Reference the
empirical baseline from MEMORY: at δ=1.5%, p50 overshoot = 1.774%, p75 = 2.893%.]

#### 6.4.2 Regime change detection

[FILL: Define the DC-based regime classifier. This uses the existing `MOMENTUM_UPDATE`
telemetry events (emitted on sensor DC events with `regime`, `event_rate`, `adaptive_tp`
fields). Define:]

- **Trending regime:** [FILL: `consistency > trending_consistency_threshold` over last
  lookback_seconds, as computed by RegimeDetector in dc_adaptive. Reference the sensor
  threshold and consistency metrics from BQ signals/dc_events table.]
- **Choppy regime:** [FILL: `event_rate > choppy_rate_threshold` events/hour, or
  `consistency < 0.4`]
- **Quiet regime:** [FILL: event_rate < 0.5 events/hour]

[FILL: Define which regime transitions require a retune trigger vs just a WARNING:]

| Regime transition | Action |
|-------------------|--------|
| Healthy → trending (all strategies) | [FILL: WARNING if `direction_filter = "both"` — may want long-only. Retune trigger: direction_filter.] |
| Healthy → choppy | [FILL: soft drift signal; recommend threshold increase if fee_ratio rising] |
| Healthy → quiet | [FILL: activity DEGRADED state (0 trades expected); no retune needed — wait for regime to return] |
| Trending → bull-run spike | [FILL: adaptive TP collapse risk — check tp_sl_ratio immediately; if < 0.5, trigger retune of tp_fraction upward] |

#### 6.4.3 Param staleness

[FILL: Define the staleness rule. A param version is "stale" if:]
- It was validated on data from > 30 calendar days ago, AND
- The market has undergone at least one regime transition (detected via §6.4.2) since validation.

[FILL: Staleness triggers a soft drift signal (not DEGRADED state). It schedules a retune
review on the next weekly run, not immediately.]

---

### 6.5 Param versioning and provenance (`IF-PARAM-VERSION`)

Every param change — whether agent-initiated or human-initiated — MUST be written to the
param version store before the worker reloads. This section defines that store.

#### 6.5.1 `hlq_param_versions` BQ table schema

[FILL: Define every column. The schema must support:]

| Column | Type | Required | Description |
|--------|------|----------|-------------|
| `version_id` | STRING | yes | [FILL: UUID, primary key] |
| `worker_id` | STRING | yes | [FILL: `worker/<strategy>/<symbol>/<env>`] |
| `strategy_name` | STRING | yes | [FILL: e.g. `dc_adaptive`] |
| `symbol` | STRING | yes | [FILL] |
| `env` | STRING | yes | [FILL: `prod` / `testnet`] |
| `created_at` | TIMESTAMP | yes | [FILL] |
| `authored_by` | STRING | yes | [FILL: `agent/tuner` or `human/paul` — from the initiating identity] |
| `reason` | STRING | yes | [FILL: one of: `initial`, `scheduled_review`, `degradation_trigger`, `halt_trigger`, `human_override`, `regression_revert`] |
| `evidence_bundle` | JSON | yes | [FILL: serialized dict; must contain: backtest_run_id, promotion_gate_result, drift_signal, health_state_at_proposal, shadow_test_scorecard_summary] |
| `prior_version_id` | STRING | nullable | [FILL: FK to previous version; null if initial] |
| `params_json` | JSON | yes | [FILL: full serialized param set; must be deserializable into DCAdaptiveConfig.from_dict() or equivalent for other strategies] |
| `baseline_p50_overshoot_pct` | FLOAT64 | nullable | [FILL: p50 overshoot at trade_threshold at time of validation; used by §6.4.1 shift detector] |
| `baseline_p75_overshoot_pct` | FLOAT64 | nullable | [FILL] |
| `is_active` | BOOL | yes | [FILL: true if this is the current live param set for this worker; exactly one active row per worker] |
| `reverted_at` | TIMESTAMP | nullable | [FILL: set when this version is superseded by a revert; null if still active or retired normally] |

#### 6.5.2 Hot-reload protocol

[FILL: Define how a worker applies a new param version without restart. This coordinates
with spec 12's worker model. Define:]

```python
# Called by the tuner agent after writing a new param version to BQ
async def hot_reload_params(worker_id: str, version_id: str) -> None:
    # [FILL:
    # 1. Read new params_json from hlq_param_versions WHERE version_id = X
    # 2. Deserialize into strategy config object (DCAdaptiveConfig.from_dict or equivalent)
    # 3. Call worker's on_param_update(new_config) callback (spec 12's contract)
    # 4. Worker validates new config, gates any open positions safely
    #    (does NOT close open positions unless the param change requires it — define the rule)
    # 5. Log PARAM_UPDATE event to telemetry with version_id and worker_id
    # 6. Update is_active flags in BQ atomically (deactivate prior, activate new)
    # ]
    ...
```

[FILL: Define the rule for open positions: if a worker has an open position when params are
reloaded, the new params apply to the NEXT trade entry. The current trade's SL/TP is not
retroactively changed. Exception: if the new params reduce `initial_stop_loss_pct` to below
the current unrealized loss, treat as a SL hit and close the position. This protects against
a loosened SL being applied retroactively to a losing trade.]

#### 6.5.3 Revert procedure

[FILL: Define how to revert to a prior version:]

```python
async def revert_to_prior(worker_id: str) -> str:
    # [FILL:
    # 1. Look up current active version for worker_id
    # 2. Find prior_version_id (must not be null)
    # 3. Write a new param version record with reason="regression_revert",
    #    authored_by="agent/tuner" (if auto-revert) or "human/paul" (if manual),
    #    prior_version_id = current version id, params_json = prior version params_json
    # 4. Call hot_reload_params with new version id
    # Returns: new version_id of the reverted state
    # ]
    ...
```

[FILL: State the invariant: a revert always creates a NEW version record with the prior params
— it does not flip is_active back to the old record. This ensures the audit trail is
append-only and every state transition is visible in BQ.]

---

### 6.6 Auto-retune within limits (the autonomy band for params)

This section is the canonical reference for which param adjustments an agent may make
autonomously vs which require Paul's approval. It operationalizes D2 for the tuning domain.

#### 6.6.1 The param autonomy table (dc_adaptive)

[FILL: For every tunable parameter in `DCAdaptiveConfig`, classify it as IN-BAND (agent
may tune autonomously within the stated bounds) or OUT-OF-BAND (human-gated). Produce this
table for dc_adaptive; other strategies follow the same pattern with their own config fields.]

| Param | Category | Auto-adjustable? | Allowed range | Step size limit | Notes |
|-------|----------|-----------------|---------------|-----------------|-------|
| `threshold` (trade DC threshold) | Signal quality | OUT-OF-BAND | N/A | N/A | [FILL: #1 parameter (MEMORY); changes signal rate and fee impact fundamentally. Always human-gated.] |
| `sensor_threshold` | Signal quality | OUT-OF-BAND | N/A | N/A | [FILL: sets the regime sensor; tied to threshold; human-gated.] |
| `initial_stop_loss_pct` (`sl`) | Risk | OUT-OF-BAND | N/A | N/A | [FILL: SL is a risk parameter; touching it without risk-gate re-evaluation violates D2. Always human-gated.] |
| `initial_take_profit_pct` (`tp`) | Exit | OUT-OF-BAND | N/A | N/A | [FILL: fixed TP is the baseline; if adaptive TP is in use, tp_fraction governs instead. Fixed tp changes are human-gated.] |
| `tp_fraction` | Exit (adaptive) | IN-BAND | [FILL: 0.2 to 0.6] | [FILL: ±0.05 per retune cycle] | [FILL: governs adaptive TP as fraction of p50 overshoot. Primary adaptive lever. Safe to tune within bounds.] |
| `min_tp_pct` | Exit (floor) | IN-BAND | [FILL: 0.002 to 0.01] | [FILL: ±0.001 per retune cycle] | [FILL: prevents adaptive TP from collapsing below fee round-trip. Floor must remain > 0.0007 (2× one-way taker fee).] |
| `default_tp_pct` | Exit (cold-start) | IN-BAND | [FILL: 0.003 to 0.01] | [FILL: ±0.001] | [FILL: used when overshoot tracker has < os_min_samples; safe to tune.] |
| `trail_pct` | Exit (trailing) | IN-BAND | [FILL: 0.2 to 0.5] | [FILL: ±0.05] | [FILL: trailing stop tightness; within bounds does not affect risk envelope.] |
| `min_profit_to_trail_pct` | Exit (trailing) | IN-BAND | [FILL: 0.001 to 0.005] | [FILL: ±0.0005] | [FILL: profit threshold before trailing activates; safe to tune.] |
| `os_window_size` | Tracker tuning | IN-BAND | [FILL: 10 to 30] | [FILL: ±5] | [FILL: larger window = more stable adaptive TP; safe to tune.] |
| `os_min_samples` | Tracker tuning | IN-BAND | [FILL: 3 to 10] | [FILL: ±1] | [FILL] |
| `direction_filter` | Strategy type | OUT-OF-BAND | N/A | N/A | [FILL: switching between "both"/"long"/"short" changes the strategy's market exposure fundamentally. Human-gated.] |
| `allow_reversals` | Entry/exit logic | OUT-OF-BAND | N/A | N/A | [FILL: toggling reversals changes position lifecycle; human-gated.] |
| `r_min_entry` | R gate | OUT-OF-BAND | N/A | N/A | [FILL: enabling/disabling the R gate is a strategy-regime decision; human-gated.] |
| `max_consecutive_losses` | Risk (streak guard) | OUT-OF-BAND | N/A | N/A | [FILL: loss streak thresholds are safety parameters; human-gated.] |
| `position_size_usd` | Capital | OUT-OF-BAND | N/A | N/A | [FILL: any capital allocation change is always human-gated; referenced from spec 16 `MAX_POSITION_USD_PER_STRATEGY`.] |
| `max_position_size_usd` | Capital | OUT-OF-BAND | N/A | N/A | [FILL: same.] |
| `cooldown_seconds` | Timing | IN-BAND | [FILL: 5 to 60] | [FILL: ±5] | [FILL: post-trade cooldown; affects entry frequency but not risk envelope.] |

[FILL: Note the invariant: the union of all IN-BAND adjustments must never produce a param
set that would cause spec 16's gate pipeline to return DENY on the next trade. The agent
MUST run the projected config through the autonomy check (`function autonomy_check` in
spec 16 §6.8) before writing the new param version.]

#### 6.6.2 Auto-retune decision procedure

[FILL: Define the full procedure an agent follows when the health score is DEGRADED:]

```python
def auto_retune_procedure(worker_id: str, health: HealthRecord) -> RetuneOutcome:
    # [FILL:
    # STEP 1 — Check minimum observation gate
    #   if health.trade_count < MIN_RETUNE_TRADES (default 30): return RetuneOutcome.INSUFFICIENT_DATA
    #
    # STEP 2 — Classify retune trigger
    #   if health.health_state == HALT: do not retune; trigger halt procedure (§6.8)
    #   if health.health_state == DEGRADED: proceed
    #
    # STEP 3 — Run exit_tuner on last N trades (joint_grid sweep over SL × TP candidates)
    #   best_config = exit_tuner.joint_grid(trades, sl_candidates, tp_candidates, taker_fee)
    #   Note: fix SL (human-gated); only sweep IN-BAND TP params (tp_fraction, min_tp_pct)
    #
    # STEP 4 — Validate proposed delta against autonomy table (§6.6.1)
    #   proposed_delta = diff(current_params, best_config)
    #   out_of_band = [p for p in proposed_delta if param_category(p) == OUT-OF-BAND]
    #   if out_of_band:
    #       # Route to human approval (prompt 22 IF-AGENT-ACTION with requires_approval=True)
    #       return RetuneOutcome.HUMAN_REQUIRED(evidence_bundle, proposed_delta)
    #
    # STEP 5 — Check step size limits
    #   for each changed param, verify abs(delta) <= step_size_limit from §6.6.1
    #
    # STEP 6 — Run spec 16 autonomy check on projected config
    #   gate_verdict = autonomy_check(projected_action)
    #   if gate_verdict.verdict != allow: return RetuneOutcome.GATE_BLOCKED(gate_verdict)
    #
    # STEP 7 — Write candidate param version to BQ (is_active=False, pending shadow test)
    #
    # STEP 8 — Trigger shadow test (§6.7)
    #
    # STEP 9 — On shadow test pass + promotion gate pass: hot_reload_params
    #
    # Returns one of: INSUFFICIENT_DATA, HUMAN_REQUIRED, GATE_BLOCKED, SHADOW_PENDING, APPLIED
    # ]
    ...
```

---

### 6.7 Shadow testing and forward observation

Before any candidate param set is applied to a live worker, it must pass a shadow test.
This section defines how that test works, consuming the `forward_observer` module.

#### 6.7.1 Shadow test procedure

[FILL: Define the full procedure:]

1. **Deploy to testnet:** [FILL: spin up a `worker/<strategy>/<symbol>/testnet` instance
   with the candidate params using the `forward_observer` module's `dc_engine.py` and
   `forward_tracker.py`. This runs against the same HL WebSocket feed but on testnet.]

2. **Duration and completion criteria:** [FILL: run for min(24 hours, 10 completed trades).
   Rationale: OQ7 default; 10 trades is enough to check the adaptive TP is resolving to
   a sensible value; 24h ensures we see at least one regime shift.]

3. **Shadow scorecard:** [FILL: at completion, compute the same health score dimensions from
   §6.3.1 on the shadow trades. Produce a `ShadowScorecard` with fields:]
   - `shadow_win_rate_net`
   - `shadow_fee_ratio`
   - `shadow_tp_sl_ratio`
   - `shadow_trade_count`
   - `shadow_pnl_usd`
   - `shadow_duration_h`
   - `health_state` (apply same scoring rules as live)

4. **Pass condition for advancing to VALIDATE:** [FILL: shadow `health_state` must be
   HEALTHY or PROVISIONAL (if < 10 trades, still allow advance but flag). Shadow
   `fee_ratio` must be < 1.0. Shadow `tp_sl_ratio` must be > 0.25.]

5. **Fail condition:** [FILL: if shadow health_state is HALT, discard the candidate param
   set, log the failure with reason to BQ `hlq_param_versions` (with is_active=False,
   reason="shadow_test_failed"), and escalate to Paul via `IF-AGENT-ACTION`.]

#### 6.7.2 A/B consideration

[FILL: The system does not run true live A/B (two live workers with different params on the
same symbol×env) because at pilot capital scale the noise is too high and the added
complexity is not justified. Instead: shadow test on testnet (§6.7.1) is the A/B analog.
Flag as `@paul OQ21-AB` if Paul wants true live A/B at a later scale.]

---

### 6.8 Halt-a-strategy criteria and procedure

This section defines when a strategy is halted entirely (vs retuned). A halt feeds the
`IF-KILLSWITCH` WORKER_HALT scope (spec 16) and escalates to prompt 22.

#### 6.8.1 Halt trigger table

[FILL: For each halt condition, specify whether it is autonomous (agent triggers WORKER_HALT
directly) or human-gated (agent proposes halt, Paul confirms). Ground every condition in a
real observed failure from the codebase:]

| Condition | Observed failure case | Action | Autonomy |
|-----------|----------------------|--------|----------|
| `fee_ratio ≥ 1.0` | HYPE at threshold=0.002: fees 275% of gross, −$4.06 | [FILL: agent triggers WORKER_HALT immediately; no new entries] | [FILL: Autonomous] |
| `activity == 0 trades in 7d` | Ethereum0422: 0 trades/7d at 5% threshold | [FILL: WARNING for 24h, then agent triggers WORKER_HALT if no trades; escalate to Paul for param review] | [FILL: Delayed autonomous (24h warning)] |
| `tp_sl_ratio < 0.25 persists after retune attempt` | Patient in bull run 2026-05-29: adaptive TP ~0.85% vs SL 5% | [FILL: DEGRADED → retune attempt; if retune does not resolve within OQ7 shadow window, halt] | [FILL: Delayed autonomous (retune → shadow → halt)] |
| Sensor overshoot contamination confirmed (bug, not regime) | Documented in MEMORY (sensor events in OvershootTracker) | [FILL: HALT immediately; this is a code bug not a param issue; require code fix before restart] | [FILL: Autonomous halt; human required to fix and restart] |
| `drawdown_pct > 3%` | Patient −$17.65/14d | [FILL: triggers G5 in spec 16 independently; WORKER_HALT via IF-KILLSWITCH] | [FILL: spec 16 gates already enforce; this is belt-and-suspenders at the tuning layer] |
| `lb_divergence_pp > 25pp` AND `health_state == HALT` | Strategy producing results fundamentally unlike backtest | [FILL: agent proposes WORKER_HALT; Paul confirms; investigate regime change or strategy logic bug] | [FILL: Human-gated] |

#### 6.8.2 Halt procedure

[FILL: Define the exact steps when a halt is triggered:]

1. [FILL: Emit WORKER_HALT signal on `IF-KILLSWITCH` channel with scope=WORKER_HALT,
   `worker_id`, `reason` = one of the conditions above, `triggered_by` = `agent/tuner`
   (autonomous) or `human/paul` (manual).]
2. [FILL: Write a final health score record to BQ with `health_state = HALT` and
   `notes = reason`.]
3. [FILL: Write param version record with `reason = "halt_trigger"`; `is_active` remains
   true (preserves the state that caused the halt for forensics).]
4. [FILL: If the halt was triggered by a code bug (sensor contamination): create a
   `IF-AGENT-ACTION` approval request with `requires_approval=True`, describing the bug and
   the required code fix. The worker MUST NOT restart until a human clears it.]
5. [FILL: If the halt was triggered by a param issue (fee ratio, activity, tp/sl ratio): the
   worker may restart with a new param version once Paul approves the new params or the
   agent's retune proposal passes the full retune cycle (including promotion gate).]

---

### 6.9 Retune cadence and scheduling

[FILL: Define the two retune triggers and their scheduling:]

#### 6.9.1 Degradation-triggered retune

Fires immediately when the SCORE phase classifies a worker as DEGRADED or HALT. The retune
cycle (§6.2) begins within [FILL: 5 minutes of the health score being written]. No waiting
for the weekly schedule.

[FILL: Define the debounce: if a worker flips to DEGRADED and back to HEALTHY within a
single scoring cycle, do not trigger a retune. Only trigger if DEGRADED persists for
[FILL: 2 consecutive scoring cycles] (~[FILL: define the scoring interval — default 1 hour]).]

[FILL: Define the scoring interval: default every [FILL: 1 hour]. This is not continuous
(per L1); it is an hourly health check. Weekly scheduled review is a more thorough analysis.]

#### 6.9.2 Scheduled weekly review

Runs every Sunday at 02:00 UTC (OQ1) via Cloud Scheduler. Even for HEALTHY workers, the
weekly review:

1. [FILL: Fetches last 7 days of trades from BQ and recomputes health score.]
2. [FILL: Runs the scaling_laws module to refresh overshoot distributions; compares to
   param version baseline (§6.4.1).]
3. [FILL: Checks for param staleness (§6.4.3): if any active param version is > 30 days
   old AND a regime transition has occurred, schedule a retune in the next 24h.]
4. [FILL: Produces a weekly strategy report (emits to `hlq-{env}-alerts` Pub/Sub topic)
   summarizing health states, any in-flight retune proposals, and the scaling law summary.]
5. [FILL: If a retune is recommended, the procedure follows §6.6.2 (agent acts only on
   IN-BAND params autonomously; flags OUT-OF-BAND to Paul).]

#### 6.9.3 Scheduling infrastructure

[FILL: Define the scheduling mechanism. The weekly review runs as a Cloud Scheduler job
that triggers the `agent/tuner` role (prompt 22). The degradation-triggered retune is
triggered by the health scoring loop, which runs on the same worker process or a dedicated
monitor process. Define which approach is preferred and why, and coordinate with the compute
substrate decision in spec 10 (flag as a cross-prompt dependency if spec 10 is not yet written).]

---

### 6.10 Integration points

[FILL: Define precisely what this spec hands off to each downstream or parallel consumer:]

**→ Spec 12 (strategy runtime framework):**
[FILL: Spec 21 calls `on_param_update(new_config)` on the worker's live instance. Spec 12
must expose this callback on the strategy interface (`IF-STRATEGY-API`). If it does not
yet, flag as `@paul OQ21-12-CALLBACK`. The callback must be non-blocking (param swap on
next trade entry, not mid-trade).]

**→ Spec 16 (risk gates):**
[FILL: Every proposed param change passes through `autonomy_check()` (spec 16 §6.8). The
`IF-GATE-DECISION` verdict governs whether the agent may apply the change autonomously or
must route to Paul. Spec 21 does NOT re-implement gate logic — it calls spec 16's gate as
a dependency.]

**→ Spec 20 (verification / promotion gate):**
[FILL: Every candidate param set, before being applied to a live worker, invokes
`IF-PROMOTION-GATE`. Spec 21 provides the backtest result, shadow test scorecard, and
evidence bundle as inputs to the promotion gate. If the gate fails, the proposal is
discarded (not escalated further unless the health state is HALT).]

**→ Spec 22 (agent roles):**
[FILL: Spec 21 produces `IF-AGENT-ACTION` objects for out-of-band retune proposals and
halt decisions that require Paul's approval. Spec 22 defines how the agent handles the
approval workflow. Spec 21 only produces the action envelope — it does not operationalize
the approval workflow itself.]

**→ Spec 17 (observability):**
[FILL: Spec 21 reads these metrics from the `IF-METRIC-NAME` taxonomy:
`hlq/trading/net_pnl_usd`, `hlq/trading/win_rate`, `hlq/trading/fee_drag_usd`,
`hlq/trading/daily_loss_pct`, `hlq/worker/activity_age_s`. It also queries BQ tables
`trades`, `fills`, `dc_events`, `signals` directly for health scoring. New BQ tables
introduced: `hlq_health_scores`, `hlq_param_versions`. Spec 21 does NOT wire metrics
emission — that remains with spec 17.]

**→ Spec 24 (evaluations):**
[FILL: The `hlq_health_scores` and `hlq_param_versions` BQ tables are the primary data
sources for spec 24's evals of the tuner agent's performance. Spec 21 ensures these tables
are populated with enough provenance to allow downstream scoring: was the retune decision
correct? Did the proposed change improve health? Did the agent correctly identify halt
conditions? Spec 24 consumes `IF-EVAL-RESULT` back into spec 21 to improve future proposals
(reference the feedback loop, but do not implement it here — that is spec 24's domain).]

---

### 6.11 New EventTypes required

[FILL: List the new telemetry EventTypes this spec requires that must be added to the
existing pipeline. Coordinate with spec 13 (`IF-MARKETDATA-EVENT`) and spec 17
(`IF-TELEMETRY-EVENT`). Flag as `@paul OQ21-EVENTS` if there is a co-ownership conflict.]

| EventType | BQ table target | Required fields | Notes |
|-----------|----------------|-----------------|-------|
| `PARAM_UPDATE` | `hlq_telemetry.hlq_param_versions` (or `signals` as fallback) | `version_id`, `worker_id`, `authored_by`, `reason`, `params_json`, `prior_version_id` | [FILL: emitted by hot_reload_params; links to param version record] |
| `HEALTH_SCORE` | `hlq_telemetry.hlq_health_scores` | All columns from §6.3.3 | [FILL: emitted every scoring cycle; consumed by spec 24 for evals] |
| `RETUNE_PROPOSAL` | `hlq_telemetry.hlq_param_versions` (is_active=False) | `worker_id`, `proposed_params_json`, `evidence_bundle`, `in_band`, `gate_verdict` | [FILL: emitted when a proposal is generated; before shadow test] |
| `SHADOW_SCORECARD` | `hlq_telemetry.signals` (as fallback) or new table | `worker_id`, `candidate_version_id`, `scorecard_json`, `pass_fail` | [FILL: emitted when shadow test completes] |

---

### 6.12 Testing requirements

[FILL: Define minimum test coverage. Follow TDD per CLAUDE.md. Tests live in
`trading-agent/tests/strategies/` or a new `tests/param_tuner/` directory.]

- [FILL: Unit test: `compute_health_state()` — one test per dimension boundary (HEALTHY →
  DEGRADED, DEGRADED → HALT), plus the PROVISIONAL threshold. Total: ≥ 14 unit tests.]
- [FILL: Unit test: `detect_overshoot_shift()` — soft drift, hard drift, insufficient data,
  no drift. ≥ 4 tests.]
- [FILL: Unit test: param autonomy table enforcement — propose an IN-BAND change within
  bounds (should pass), outside bounds (should fail), an OUT-OF-BAND change (should route
  to human). ≥ 6 tests.]
- [FILL: Unit test: `hot_reload_params()` — open position case (new params apply to next
  trade, not current), no-position case (immediate swap), SL-breach case (close position).
  ≥ 3 tests.]
- [FILL: Unit test: revert procedure — creates new version record, does not mutate prior
  record. ≥ 2 tests.]
- [FILL: Integration test: full retune cycle (mock BQ, mock exit_tuner, mock promotion gate,
  mock forward_observer) — DEGRADED → propose → shadow pass → gate pass → APPLIED.
  ≥ 1 test.]
- [FILL: Integration test: halt procedure (fee_ratio ≥ 1.0) — verify WORKER_HALT emitted to
  IF-KILLSWITCH, health score written, param version preserved. ≥ 1 test.]
- [FILL: Regression test: sensor contamination detection — inject mixed-threshold overshoot
  events; verify detector flags HALT and does not propose a param retune (it is a code bug,
  not a param issue). ≥ 1 test.]
- [FILL: Staleness test: param version > 30 days old + regime transition → soft drift signal
  on next weekly review. ≥ 1 test.]

---

### 6.13 Open questions / cross-prompt conflicts

[FILL: List all unresolved questions after applying the §5 defaults. Format as `@paul` flags.
At minimum, include the following seeds — add more if discovered while writing the spec:]

- `@paul OQ21-12-CALLBACK`: Spec 12 must expose `on_param_update(new_config)` on the
  strategy interface (`IF-STRATEGY-API`). Confirm this is in scope for spec 12 or define
  the protocol here and coordinate.
- `@paul OQ21-AB`: The spec uses testnet shadow testing in lieu of live A/B. If true live
  A/B is desired at a future scale, spec 21 needs to be extended with a live A/B
  infrastructure. Confirm current testnet-only approach is acceptable for the pilot.
- `@paul OQ21-EVENTS`: `PARAM_UPDATE`, `HEALTH_SCORE`, `RETUNE_PROPOSAL`, `SHADOW_SCORECARD`
  are new EventTypes. They need to be added to the telemetry pipeline (spec 13's domain)
  and the BQ schema (spec 17's domain). Confirm that `hlq_param_versions` and
  `hlq_health_scores` are new tables (not extensions of existing ones) and that the
  EventType list in `TelemetryCollector` is extended accordingly.
- `@paul OQ21-SCHEDULER`: The weekly review scheduling mechanism depends on the compute
  substrate decision in spec 10. Cloud Run Jobs suit batch-style reviews; CE MIG requires a
  cron-within-the-worker pattern. Confirm once spec 10 is resolved.
- `@paul OQ21-HALT-REARM`: The halt procedure for code-bug halts (sensor contamination)
  requires a human-driven restart after a code fix. Define whether this re-arm follows the
  same procedure as spec 16's kill-switch re-arm (§6.7) or a lighter touch (just a new
  `uv run` invocation). Flag if not decided.
- `@paul OQ21-DIRECTION-FILTER`: The retune table marks `direction_filter` as OUT-OF-BAND.
  But the regime detection (§6.4.2) identifies trending regimes where switching to long-only
  may be beneficial. If Paul wants an autonomous switch to `direction_filter=long` during
  confirmed bull regimes, this needs a specific override carve-out. Current default: human-gated.

---

## 7. Interface contracts you own

The consuming agent MUST append the following row to the context pack §6 registry (append-
only; mark Status: TBD → Defined once spec is complete).

### `IF-PARAM-VERSION`

- **Owner prompt:** 21
- **Consumers:** 12 (hot-reload via `on_param_update`), 22 (agent approval workflow reads
  proposed param delta), 24 (evals read versioned history to score retune quality)
- **Summary:** Versioned param record schema stored in BQ `hlq_telemetry.hlq_param_versions`.
  Every live param set has exactly one `is_active=True` row per worker. Changes append new
  rows (append-only audit trail). Fields: `version_id` (UUID), `worker_id`, `strategy_name`,
  `symbol`, `env`, `created_at`, `authored_by`, `reason`, `evidence_bundle` (JSON),
  `prior_version_id` (FK), `params_json` (full config), `baseline_p50/p75_overshoot_pct`,
  `is_active`, `reverted_at`. See spec 21 §6.5.1 for full schema.

> **Registry update instruction:** After completing the spec, open
> `trading-agent/docs/production/01-shared-context-pack.md`, find the `IF-PARAM-VERSION`
> row in §6 — if it does not yet exist, add it. Change Status from TBD to Defined and fill
> the Summary column. Do not edit any other rows.

---

## 8. Acceptance criteria

Paul considers the spec complete when ALL of the following are satisfied:

- [ ] §6.2 retune cycle diagram is present; every phase has a row in the table with
      autonomy classification (A/H/G) and output defined; the autonomy boundary is
      explicitly marked on the diagram.
- [ ] §6.3 health scoring has a complete dimension table (≥ 7 dimensions), every threshold
      is a concrete number, the PROVISIONAL state is defined, and the two documented failure
      modes (adaptive TP collapse, sensor contamination) are explicitly addressed.
- [ ] §6.3.3 `hlq_health_scores` BQ schema is fully specified (all columns with types).
- [ ] §6.4 drift detection has: (a) pseudocode for overshoot shift detection with
      numeric thresholds, (b) regime transition table with actions, (c) staleness rule.
- [ ] §6.5 param versioning has the full `hlq_param_versions` schema, hot-reload pseudocode
      with the open-position edge case handled, and the revert procedure with the
      append-only invariant stated.
- [ ] §6.6.1 param autonomy table covers every field in `DCAdaptiveConfig` (plus
      `position_size_usd`), classifies each as IN-BAND or OUT-OF-BAND with bounds, and
      includes the step-size limit for IN-BAND params.
- [ ] §6.6.2 `auto_retune_procedure` pseudocode covers all 9 steps and all 5 return values.
- [ ] §6.7 shadow test procedure defines pass/fail conditions with numeric thresholds;
      the A/B section explicitly acknowledges the testnet-only approach as a design decision.
- [ ] §6.8 halt trigger table covers all 6 conditions, each grounded in a real observed
      failure, with autonomy classification; halt procedure defines all 5 steps.
- [ ] §6.9 retune cadence defines the scoring interval, debounce window, and both trigger
      paths (degradation and weekly); weekly review has ≥ 5 numbered steps.
- [ ] §6.10 integration points for specs 12, 16, 20, 22, 17, and 24 are each explicitly
      defined; no integration is described that steps outside those specs' ownership.
- [ ] §6.11 new EventTypes table is present with ≥ 4 new types, BQ targets, and required fields.
- [ ] §6.12 testing requirements enumerate ≥ 14 unit tests, ≥ 2 integration tests, ≥ 1
      regression test, ≥ 1 staleness test.
- [ ] §6.13 open questions list is present; every `@paul` flag has a clear question and
      a stated default that was used; none are silently decided outside ownership scope.
- [ ] `IF-PARAM-VERSION` contract is defined in §7 with a non-empty Summary.
- [ ] No `[FILL]` placeholders remain in the output spec.
- [ ] No decisions outside prompt 21's ownership scope have been made (non-goals honored).
- [ ] All param bounds in §6.6.1 are consistent with spec 16's limit table values (no bound
      that could produce a config that breaches `MAX_POSITION_USD_PER_STRATEGY`,
      `MAX_LEVERAGE`, or `MIN_EXPECTED_EDGE_PCT`).

---

## 9. Handoff

**Downstream prompts that consume this spec:**

| Prompt | What it needs from spec 21 |
|--------|---------------------------|
| 22 — Agent roles & responsibilities | Autonomy boundary map (§6.6.1), approval request format for out-of-band proposals, halt escalation procedure (§6.8), `IF-PARAM-VERSION` for agent action logging. |
| 23 — Agent skills & plugins | The retune cycle (§6.2) is the core skill loop for `agent/tuner`; shadow test invocation (§6.7) maps to the `forward_observer` wrapper skill; weekly review maps to a scheduled skill. |
| 24 — Evaluations | `hlq_health_scores` and `hlq_param_versions` BQ tables (§6.3.3, §6.5.1) are the primary inputs for evaluating tuner agent quality; the `RETUNE_PROPOSAL` and `SHADOW_SCORECARD` EventTypes (§6.11) provide the evidence trail. |

**One-paragraph summary to pass to downstream agents:**

> Spec 21 owns the closed-loop retune cycle (MONITOR→SCORE→DETECT DRIFT→PROPOSE→SHADOW
> TEST→VALIDATE→GATE→APPLY→OBSERVE), the per-worker health score (7 dimensions: P&L rate,
> win rate net of fees, fee ratio, live-vs-backtest divergence, adaptive TP/SL ratio, trade
> activity, drawdown — classified PROVISIONAL/HEALTHY/DEGRADED/HALT), and the
> `IF-PARAM-VERSION` BQ table for append-only param audit trail. The autonomy boundary is
> explicit: IN-BAND params (`tp_fraction`, `min_tp_pct`, `default_tp_pct`, `trail_pct`,
> `min_profit_to_trail_pct`, `os_window_size`, `os_min_samples`, `cooldown_seconds`) are
> auto-tunable within tight bounds after spec 16's gate passes; OUT-OF-BAND params
> (`threshold`, `sl`, `sensor`, `direction_filter`, `allow_reversals`, `r_min_entry`,
> capital sizing) are always human-gated. The health score catches the two documented real
> failures: adaptive TP collapse (tp_sl_ratio < 0.25) and sensor overshoot contamination
> (a code bug, halts the worker). Retune cadence is on-degradation-trigger (hourly scoring,
> 2-cycle debounce) plus weekly review (Sundays 02:00 UTC), never continuous. Minimum
> observation before any retune: 30 closed trades (reuses spec 20's significance threshold).
> Shadow tests run 24h on testnet before any live param switch; promotion gate
> (`IF-PROMOTION-GATE`, spec 20) is invoked before apply. Spec 22 consumes the approval-
> request format for out-of-band proposals; spec 24 consumes `hlq_health_scores` and
> `hlq_param_versions` to score the tuner agent's performance.
