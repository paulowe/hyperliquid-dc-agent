# Prompt 16 — Risk Gates & Kill Switch

> **Tier 2 prompt.** Hand this file, plus the context pack path and the upstream spec paths
> listed below, to a fresh Claude agent. The agent fills the embedded spec skeleton (§6) and
> writes the result to `trading-agent/docs/production/specs/16-risk-gates-killswitch.md`.
> It also appends the two owned contracts to the context pack §6 registry.

---

## 1. Role & mission

You are authoring the **Risk Gates & Kill Switch spec** for the Hyperliquid production trading
system. This is the enforcement layer that sits between every Signal and every order: no trade
or agent money-moving action reaches execution without passing through the gate pipeline you
define here.

Your single deliverable is a complete, unambiguous spec that any engineer (or a future build
agent) can implement from scratch with no further design decisions. Every gate must be
implementable as a pure function — deterministic, testable, auditable.

---

## 2. Required reading

Read these documents **in full** before touching the spec skeleton:

1. `trading-agent/docs/production/01-shared-context-pack.md` — locked decisions, risk
   envelope §4, naming conventions §5, contract registry §6, ownership map §8.
2. Upstream spec `specs/12-strategy-runtime-framework.md` — the Signal object schema
   (`IF-SIGNAL-SCHEMA`) and worker model. If this spec does not yet exist, use the contract
   registry entry as the ground truth and note the dependency explicitly.
3. Upstream spec `specs/14-order-execution-layer.md` — how `IF-ORDER-REQUEST` is consumed
   and how your verdicts are acted on. If not yet exist, use registry entry.

---

## 3. Locked decisions

Honor all context pack §2 locked decisions without relitigating them. Key ones for this spec:

| # | Decision | Implication for this spec |
|---|----------|--------------------------|
| D2 | Agents autonomous within hard risk limits; breach → human gate | The gate pipeline IS the enforcement of D2. |
| D7 | Small pilot: $100–$1,000 capital, ≤2%/day max loss | Limit table defaults must reflect this tightly. |
| D8 | Keys via GCP Secret Manager, delegated API wallets | Key-compromise kill-switch trigger requires no secret-material access; reference `IF-SECRET-REF` (prompt 15). |
| D11 | Execution on Hyperliquid mainnet; testnet for validation | Gate state reads from HL API as source of truth for position/account queries. |
| Context pack §7 | Round-trip taker fee ≈ 0.07% (0.035%/side) | Fee-viability gate must use exactly this constant. |

Additional local locked decisions for this spec:

| # | Decision |
|---|----------|
| L1 | **Fail-closed**: if any gate cannot evaluate (missing data, store unreachable, stale position data), it DENIES — never assumes safe. |
| L2 | **Limit values are runtime config**, not code constants. They live in a named config store (spec must define where). Code reads them by param name. |
| L3 | This spec owns gate semantics and limit values. Prompt 14 enforces verdicts but does NOT re-derive them. Prompt 22 reads the autonomy band from this spec. |
| L4 | The gate pipeline runs synchronously for every Signal before any order is submitted, and asynchronously (background) for any agent money-moving action. |

---

## 4. Scope & non-goals

**This spec OWNS:**
- The ordered gate pipeline (all gates, their logic, their param names, their fail-closed defaults).
- Concrete pilot limit values for all TBD params in context pack §4.
- The `IF-GATE-DECISION` contract (verdict object schema).
- The `IF-KILLSWITCH` contract (kill-switch channel, scopes, trigger sources, re-arm procedure).
- Daily-loss tracking mechanics (aggregation method, reset boundary, trip action).
- Autonomy-band enforcement logic (how the gate pipeline enforces D2/D7).
- Circuit breakers (consecutive-loss halt, anomalous-fill halt, volatility spike, cool-down).
- The re-arm / reset procedure after a kill-switch trip (always human-gated).

**Explicit non-goals (do NOT decide these — defer to the owning prompt):**
- How orders are actually placed or cancelled → prompt 14 (`IF-ORDER-REQUEST`).
- Strategy signal generation logic, capital allocation across workers → prompt 12.
- What agent roles exist or how agents are organized → prompt 22 (`IF-AGENT-ACTION`).
- Secrets management, wallet key material → prompt 15 (`IF-SECRET-REF`).
- Metrics emission and alerting → prompt 17 (`IF-METRIC-NAME`). You MAY specify *what* events
  to log/emit but not *how* the metric store is wired.
- Infrastructure provisioning (where the gate state store runs) → prompt 11.

---

## 5. Open questions & defaults

Decide each of the following in the spec. The default is the safe answer unless you have a
strong reason from the upstream specs to choose differently. Flag anything that genuinely
requires Paul's input as `@paul`.

| # | Question | Default | Rationale |
|---|----------|---------|-----------|
| Q1 | Daily-loss boundary: when does the rolling 24-hour window reset? | **UTC midnight** | Simplest, aligns with standard trading day boundary; consistent across all workers. |
| Q2 | Does unrealized P&L count toward daily loss? | **Yes** | Conservative: prevents silent margin erosion before positions close; consistent with how HL account equity works. |
| Q3 | Where does gate state live (daily loss accumulator, kill-switch flag, rate counters)? | **Shared low-latency in-memory store (e.g. Redis/Firestore), reconciled from HL on startup** | Must be readable by all workers within <100 ms; HL API is the source of truth on restart. Infra choice deferred to prompt 11 — spec names the logical store only. |
| Q4 | Is the daily-loss limit applied to deployed capital or total account equity? | **Deployed capital** (`PILOT_CAPITAL_USD` as configured at session start) | Prevents the limit from drifting with P&L in either direction; deterministic. @paul: confirm this is preferred over trailing equity. |
| Q5 | What is `MAX_POSITION_USD_PER_STRATEGY` for the pilot? | **$200** | With $1,000 total and up to 5 concurrent workers, a 20% per-worker cap leaves headroom. At $100 pilot: reduce to $40. See §6 limit table. |
| Q6 | What is `MAX_OPEN_STRATEGIES` for the pilot? | **5** | Balances diversification vs operational complexity at $1,000 total capital. |
| Q7 | What is `MAX_LEVERAGE`? | **2x** | DC overshoot strategy has 1–2% thresholds; 2x leverage with 2% daily stop means max theoretical per-day loss ~4% of position, contained by the $200/worker cap. |
| Q8 | Rate/frequency limit: max signals processed per worker per minute? | **60** (i.e. one per second) | Prevents runaway loops from hammering execution; well above any realistic DC signal rate. |
| Q9 | How many consecutive losses trigger the loss-streak circuit breaker? | **5** | Aligns with LossStreakGuard in existing `dc_adaptive` module. Escalating cool-down: 5 min, 15 min, 60 min, then human required. |
| Q10 | What fill-price deviation triggers the anomalous-fill halt? | **3× expected slippage** (i.e. > 0.3% from mid at signal time for HL taker) | Catches fat-finger fills, exchange API bugs, or rogue order routing. |
| Q11 | What volatility-spike threshold pauses new entries? | **3× 20-period ATR at signal time** (computed from the same candle feed) | Suppresses entries into disorderly markets; does not close existing positions. |
| Q12 | Kill-switch re-arm: is it always human-gated, no auto-reset? | **Yes, always human-gated** (Paul explicitly re-arms) | A tripped kill switch is a safety event; auto-reset defeats the purpose. Circuit breakers with cool-downs auto-reset; kill switches do not. |
| Q13 | Fee-viability gate: what is the minimum expected edge to pass? | **> 0.07% net** (strictly greater than round-trip taker fee) | A signal with edge ≤ fee is expected-negative; never allow it. Use Signal's `meta.expected_edge_pct` field from `IF-SIGNAL-SCHEMA`. If field missing: fail-closed (deny). |

---

## 6. Spec skeleton to fill

> **Instructions for the consuming agent:** Fill every `[FILL]` placeholder. Do not leave any
> `[FILL]` in the output spec. Preserve all table structures and add rows as needed. Where a
> section says "define the schema", produce a concrete field table. Where it says "define the
> logic", produce explicit pseudocode or a decision table — prose alone is not sufficient.

---

### 6.1 Overview & philosophy

[FILL: 2–3 paragraphs covering:]
- [FILL: The gate pipeline's role in the trading lifecycle (spine: data → signal → gate → execute)]
- [FILL: Fail-closed philosophy: why denying on uncertainty is always safer than allowing]
- [FILL: Separation of concerns: this layer only decides; prompt 14 enforces; prompt 22 escalates]

---

### 6.2 Limit values table (pilot defaults — all TBD params from context pack §4 resolved here)

> This is the single authoritative source for pilot limit values. All other specs reference
> these parameter names; they get values from this table. Values are runtime config, not
> code constants — the spec must state where they are stored and how workers read them.

| Param name | Pilot default | Absolute floor | Absolute ceiling | Rationale |
|------------|--------------|----------------|------------------|-----------|
| `MAX_TOTAL_CAPITAL_USD` | 1000 | 100 | 1000 | Context pack §4. |
| `PILOT_CAPITAL_USD` | 100–1000 (operator sets at session start) | 100 | 1000 | — |
| `MAX_DAILY_LOSS_PCT` | 0.02 | 0.01 | 0.05 | Context pack §4; 2% of deployed capital. |
| `MAX_DAILY_LOSS_USD` | derived: `MAX_DAILY_LOSS_PCT × PILOT_CAPITAL_USD` | $1 | $50 | — |
| `MAX_POSITION_USD_PER_STRATEGY` | [FILL: default from Q5 with rationale] | [FILL] | [FILL] | [FILL] |
| `MAX_OPEN_STRATEGIES` | [FILL: default from Q6 with rationale] | 1 | 10 | [FILL] |
| `MAX_LEVERAGE` | [FILL: default from Q7 with rationale] | 1 | 3 | [FILL] |
| `MIN_EXPECTED_EDGE_PCT` | [FILL: from Q13] | 0.07 | — | Must exceed round-trip taker fee. |
| `MAX_SIGNALS_PER_WORKER_PER_MIN` | [FILL: from Q8] | 1 | 120 | [FILL] |
| `LOSS_STREAK_HALT_THRESHOLD` | [FILL: from Q9] | 3 | 10 | [FILL] |
| `ANOMALOUS_FILL_MULTIPLIER` | [FILL: from Q10] | 2 | 5 | [FILL] |
| `VOLATILITY_SPIKE_ATR_MULTIPLIER` | [FILL: from Q11] | 2 | 5 | [FILL] |

[FILL: State where this config lives (e.g. a named config key in the gate state store, or a
GCP Secret Manager secret, or an env var with `HLQ_` prefix). Specify the read path for workers.]

---

### 6.3 Gate pipeline — ordered chain

Every Signal emitted by a strategy worker passes through this pipeline in the listed order.
Gates are numbered G1–G9. A Signal that fails any gate produces an `IF-GATE-DECISION` verdict
of `deny` and does NOT proceed to execution. A Signal that passes all gates produces `allow`.

For each gate below, fill the required columns:

| Gate | Name | Input(s) | Threshold param | Pass condition | Fail-closed default | Notes |
|------|------|----------|-----------------|----------------|---------------------|-------|
| G1 | Data Freshness | [FILL] | [FILL: e.g. `MAX_DATA_STALENESS_S`] | [FILL] | DENY | [FILL: what "stale" means for a DC strategy on 1m candles] |
| G2 | Per-Worker Position Cap | [FILL] | `MAX_POSITION_USD_PER_STRATEGY` | [FILL] | DENY | [FILL: how notional value is computed from Signal size + current mark price] |
| G3 | Total Capital Cap | [FILL] | `MAX_TOTAL_CAPITAL_USD` | [FILL] | DENY | [FILL: sum across all workers including the proposed new position] |
| G4 | Leverage Cap | [FILL] | `MAX_LEVERAGE` | [FILL] | DENY | [FILL: leverage = notional / margin; how margin is read from HL account state] |
| G5 | Daily Loss Check | [FILL] | `MAX_DAILY_LOSS_USD` (derived) | [FILL] | DENY | [FILL: how realized+unrealized is aggregated; see §6.4 for tracking details] |
| G6 | Concurrency Cap | [FILL] | `MAX_OPEN_STRATEGIES` | [FILL] | DENY | [FILL: count of currently active (open-position) workers] |
| G7 | Fee Viability | [FILL] | `MIN_EXPECTED_EDGE_PCT` | [FILL] | DENY | [FILL: uses Signal.meta.expected_edge_pct; missing field → deny] |
| G8 | Kill-Switch State | [FILL] | kill-switch flags in gate state store | [FILL] | DENY | [FILL: both per-worker and global flags checked; see §6.6] |
| G9 | Rate / Frequency Limit | [FILL] | `MAX_SIGNALS_PER_WORKER_PER_MIN` | [FILL] | DENY | [FILL: rolling 60-second window per worker identity] |

[FILL: For each gate G1–G9, expand into a dedicated sub-section with:]
- **Pseudocode or decision table** (not prose): inputs, computation, pass/deny condition.
- **State required**: what must be readable from the gate state store.
- **Latency budget**: target evaluation time (e.g. <5 ms for in-memory, <50 ms if network call).
- **What is emitted on deny**: the `IF-GATE-DECISION` object fields for this specific gate.

---

### 6.4 Daily-loss tracking

[FILL: Define precisely:]

**Aggregation formula:**
```
daily_loss_usd = realized_pnl_usd_today + unrealized_pnl_usd_now
```
[FILL: Sign convention (loss is negative); how realized P&L is sourced (from fills recorded
on the main/account wallet address, per context pack §7 wallet model); how unrealized P&L is
sourced (mark price from HL account state query, or inferred from position + mid price).]

**Reset boundary:**
[FILL: UTC midnight. Define exactly: what resets (accumulator to 0), what does NOT reset
(open positions carry their unrealized P&L into the new day), and the snapshot taken at reset
for audit purposes.]

**Trip action:**
[FILL: When `daily_loss_usd ≤ −MAX_DAILY_LOSS_USD`:
1. All new Signals denied (G5 gate DENY).
2. Which existing positions are closed (all? only losing? — define the rule).
3. Global kill-switch tripped (per §6.6 GLOBAL scope).
4. Alert emitted (reference metric name by convention from context pack §5; do not define the
   metric wire — that is prompt 17's domain).
5. Human must re-arm (§6.7).]

**Update frequency:**
[FILL: How often is the accumulator refreshed? Options: on every fill event, on every gate
evaluation, on a background polling interval. Define the chosen interval and the staleness
tolerance. Fail-closed if accumulator is stale beyond tolerance.]

---

### 6.5 Circuit breakers

Circuit breakers are automatic, scoped halts that impose a cool-down window. Unlike the kill
switch (§6.6), they auto-expire after their cool-down period — but only for the triggering
worker unless stated otherwise.

[FILL: For each circuit breaker, define:]

#### CB1 — Consecutive-loss halt
- **Trigger**: [FILL: N consecutive losing trades from the same worker, where N = `LOSS_STREAK_HALT_THRESHOLD`]
- **Scope**: [FILL: per-worker halt only, or global?]
- **Cool-down schedule**: [FILL: escalating windows — define each step, e.g. 5 min after 5 losses, 15 min after 6, 60 min after 7, human-required after 8]
- **Reset condition**: [FILL: any winning trade resets the streak counter]
- **Interaction with gate pipeline**: [FILL: sets a per-worker flag that G8 reads]
- **Pseudocode**: [FILL]

#### CB2 — Anomalous fill halt
- **Trigger**: [FILL: fill price deviates > `ANOMALOUS_FILL_MULTIPLIER` × expected slippage from mid at signal time]
- **Scope**: [FILL]
- **Cool-down**: [FILL: fixed window, e.g. 15 min; human notification required]
- **Measurement**: [FILL: how expected slippage is computed for a HL taker order at the given size]
- **Pseudocode**: [FILL]

#### CB3 — Volatility spike pause (new entries only)
- **Trigger**: [FILL: current ATR > `VOLATILITY_SPIKE_ATR_MULTIPLIER` × 20-period ATR at signal evaluation time]
- **Scope**: [FILL: blocks new entries for this worker; does NOT close existing positions]
- **Cool-down**: [FILL: re-evaluates each time a new signal arrives; auto-clears when ATR normalizes]
- **ATR source**: [FILL: uses the same candle feed as the strategy; 20-period on the signal timeframe]
- **Pseudocode**: [FILL]

#### CB4 — Data outage pause
- **Trigger**: [FILL: candle/tick feed silent for > threshold duration (e.g. 30s)]
- **Scope**: [FILL: per-worker; if all workers dark, consider global]
- **Cool-down**: [FILL: auto-clears when feed resumes AND at least 1 candle received post-resume]
- **Interaction with G1**: [FILL: G1 (data freshness) handles per-signal staleness; CB4 handles sustained outage]
- **Pseudocode**: [FILL]

---

### 6.6 Kill switch — `IF-KILLSWITCH`

> This section defines the `IF-KILLSWITCH` contract. The consumer agent must produce a
> complete, field-level schema. Prompt 14 (execution) and prompt 22 (agents) consume this.

#### Signal channel

[FILL: How the kill-switch signal propagates to all workers within a defined latency budget
(target: < 2 seconds for global scope). Define:]
- The logical channel name (e.g. `hlq-kill-switch` Pub/Sub topic, or a flag in the gate state store).
- The message schema (fields: `scope`, `worker_id` (null if global), `reason`, `triggered_by`, `ts`, `re_arm_token`).
- Delivery guarantee required (at-least-once vs exactly-once).
- What a worker does on receipt before any other action (stop processing Signals, then close positions if FLATTEN scope).

#### Scopes

Two scopes must be defined:

**WORKER_HALT** (per-worker):
- [FILL: Stops one specific `worker/<strategy>/<symbol>/<env>` from processing new Signals.]
- [FILL: Does NOT close existing positions — leaves them open for manual review.]
- [FILL: Triggered by: manual (Paul), circuit breakers CB1/CB2/CB4 escalation, key-compromise event from prompt 15 (`IF-SECRET-REF`).]
- [FILL: Identified by `worker_id` field in kill-switch message.]

**GLOBAL_FLATTEN** (system-wide):
- [FILL: Stops ALL workers AND closes all open positions (market orders) AND freezes the system (no new Signals processed until human re-arms).]
- [FILL: Triggered by: manual (Paul), daily-loss breach (§6.4 trip action), key-compromise event for any master or delegation key (from prompt 15), reconciliation drift > threshold (define the threshold), critical infrastructure failure.]
- [FILL: Must reach all workers within the latency budget.]
- [FILL: Flatten order submission: define whether it uses the same execution path (prompt 14) or a dedicated emergency close path, and which takes priority if the normal execution path is unavailable.]

#### Trigger sources (full list)

[FILL: Table of all sources that can trip either scope:]

| Source | Scope | Who/What initiates | Auto or manual |
|--------|-------|--------------------|----------------|
| Manual (Paul via ops skill) | WORKER_HALT or GLOBAL_FLATTEN | Paul | Manual |
| Daily-loss breach (§6.4) | GLOBAL_FLATTEN | Gate pipeline (G5 trip) | Auto |
| Consecutive-loss threshold escalation (CB1, human tier) | WORKER_HALT | Circuit breaker | Auto |
| Anomalous fill (CB2, escalated) | WORKER_HALT | Circuit breaker | Auto |
| Data outage (CB4, sustained) | WORKER_HALT | Circuit breaker | Auto |
| Key-compromise signal from prompt 15 | [FILL: scope depends on key type] | Prompt 15 rotation runbook | [FILL] |
| Reconciliation drift > threshold | [FILL] | [FILL] | [FILL] |
| [FILL: add any additional sources] | | | |

#### Re-arm / reset procedure (always human-gated)

[FILL: Step-by-step procedure for Paul to re-arm after a kill-switch trip:]
1. [FILL: Acknowledge and log the trip event (required fields).]
2. [FILL: Investigate root cause — checklist per trigger type.]
3. [FILL: Verify system state: open positions, pending orders, account equity, gate state store consistency.]
4. [FILL: Issue re-arm command (define the command interface: ops skill? manual state-store write? requires a `re_arm_token` matching the kill-switch message?).]
5. [FILL: Post-re-arm verification: confirm all workers receive the clear signal, confirm gate state is clean, confirm daily accumulator is correct.]
6. [FILL: Audit log entry required before any trading resumes.]

---

### 6.7 `IF-GATE-DECISION` — contract definition

> Owning prompt: 16. Consumers: 14 (execution), 22 (agents).
> The consuming agent must produce a complete, field-level schema below.

Every gate evaluation — whether the result is allow, deny, or modify — emits one
`IF-GATE-DECISION` object. Execution (prompt 14) acts on `verdict`. Agents (prompt 22) read
`suggested_action` to decide whether to escalate.

[FILL: Complete this schema table:]

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `verdict` | enum: `allow` \| `deny` \| `modify` | yes | [FILL: define when `modify` is used vs `deny`] |
| `which_gate` | string: `G1`–`G9` or `CB1`–`CB4` or `KS` | yes | [FILL] |
| `limit_name` | string (param name from §6.2 table) | yes | [FILL] |
| `observed` | number or string | yes | [FILL: the measured value that triggered this verdict] |
| `threshold` | number or string | yes | [FILL: the limit value at evaluation time] |
| `reason` | string | yes | [FILL: human-readable one-line explanation] |
| `suggested_action` | enum | yes | [FILL: define the enum values, e.g. `retry_later`, `reduce_size`, `await_human`, `none`] |
| `ts` | ISO-8601 UTC timestamp | yes | [FILL] |
| `worker_id` | string (`worker/<strategy>/<symbol>/<env>`) | yes | [FILL] |
| `signal_id` | string (idempotency key from `IF-SIGNAL-SCHEMA`) | yes | [FILL: links verdict back to the originating Signal] |
| [FILL: additional fields?] | | | |

[FILL: Define the `modify` verdict: under what conditions is the gate allowed to shrink the
Signal's requested size rather than deny outright? Rule: `modify` is only permitted for G2
(per-worker position cap) and G3 (total capital cap), and only if the modified size is >
`MIN_POSITION_USD` (define this floor). All other gates that fail must produce `deny`.]

[FILL: Define how `IF-GATE-DECISION` objects are stored and for how long (audit log
requirements). Suggested: append to the same BQ fills/signals pipeline; reference `IF-TELEMETRY-EVENT` for the wire format rather than defining a new sink.]

---

### 6.8 Autonomy-band enforcement

> Canonical rule (from context pack §4): an agent may change params, restart a worker, or
> place orders **iff** every gate in prompt 16 passes AND the action keeps the system inside
> the risk envelope. Otherwise it must open a PR / raise an approval request and stop.

[FILL: Encode this rule as an explicit decision procedure:]

```
function autonomy_check(agent_action: IF-AGENT-ACTION) -> IF-GATE-DECISION:
    [FILL: pseudocode — run the full gate pipeline against the projected system state
    after the action, then:]
    if all_gates_pass AND projected_state_within_envelope:
        return GateDecision(verdict=allow, ...)
    else:
        return GateDecision(verdict=deny, suggested_action=await_human, ...)
```

[FILL: Define "projected system state": the hypothetical account/position state if the
agent action were executed. For a restart, this is "same state as now". For a param change
that widens a threshold, the consumer must re-run the viability gate at the new param value.]

[FILL: Define the escalation path on `deny` — agent posts to `IF-AGENT-ACTION` (prompt 22's
contract) with `requires_approval=true` and stops. It must NOT retry autonomously.]

[FILL: Define which agent actions are unconditionally in the autonomy band (never need gate
evaluation) — e.g. read-only queries, status checks, log reads. Explicitly list them so
agents don't over-ask.]

---

### 6.9 Gate state store — logical spec

> Infra choice (Redis, Firestore, Cloud Memorystore) deferred to prompt 11. This section
> defines the logical contract only.

[FILL: Define the logical key-value schema for every piece of state the gate pipeline reads:]

| Key pattern | Type | TTL | Written by | Read by | Description |
|-------------|------|-----|------------|---------|-------------|
| `gate:daily_loss:<YYYYMMDD>` | float (USD) | 25h | Gate pipeline on fill events | G5 | Accumulated realized+unrealized loss for the UTC day. |
| `gate:position:<worker_id>` | float (USD notional) | Until position closes | Execution layer (prompt 14) | G2, G3 | Current open notional for this worker. |
| `gate:killswitch:global` | bool | No TTL (manual clear) | Kill-switch trigger sources | G8 | Global freeze flag. |
| `gate:killswitch:worker:<worker_id>` | bool | No TTL (manual clear) | Kill-switch trigger sources | G8 | Per-worker halt flag. |
| `gate:signal_rate:<worker_id>:<minute_bucket>` | int | 90s | Gate pipeline on each Signal | G9 | Count of Signals processed in this minute window. |
| `gate:loss_streak:<worker_id>` | int | 24h | Gate pipeline on trade close | CB1 | Current consecutive-loss count. |
| `gate:cb_cooldown:<worker_id>:<cb_id>` | timestamp | TTL = cool-down duration | Circuit breaker trigger | G8 | When this circuit breaker expires. |
| [FILL: add any additional state keys required by your gate definitions] | | | | | |

[FILL: Define startup/reconciliation procedure: on worker start (or restart), which keys
must be reconciled from HL before the worker is allowed to process Signals? How long may
this reconciliation take, and what happens if HL is unreachable (fail-closed: worker does
not start)?]

[FILL: Define consistency requirements: if two workers read the daily-loss accumulator
simultaneously and both pass G5, but their combined positions would breach the limit, how
is this prevented? (Hint: optimistic check + atomic increment at execution time; or
serialized gate evaluation for G5/G3. Define which approach.)]

---

### 6.10 Integration points (what this spec hands off)

[FILL: Define precisely what each downstream consumer receives from this spec:]

**→ Prompt 14 (execution):**
[FILL: Execution receives an `IF-GATE-DECISION` with `verdict=allow` before submitting any
order. Define: is the verdict embedded in the order request, or passed on a separate channel?
Execution must not proceed without it. Define how execution writes position state back to the
gate state store after fill confirmation.]

**→ Prompt 22 (agents):**
[FILL: Agents check `IF-GATE-DECISION` before any money-moving action (§6.8). They also
receive WORKER_HALT and GLOBAL_FLATTEN kill-switch signals via the `IF-KILLSWITCH` channel.
Define: how an agent subscribes to kill-switch events, and how quickly it must cease
operations on receipt.]

**→ Prompt 17 (observability):**
[FILL: List the events/metrics this spec requires to be observable, using `custom.googleapis.com/hlq/`
metric names per context pack §5 convention. Do not wire them — just name them so prompt 17
can build the sinks.]
- `hlq/risk/gate_deny_count` — labelled by gate ID, worker_id, limit_name.
- `hlq/risk/daily_loss_usd` — labelled by session date.
- `hlq/risk/killswitch_trips` — labelled by scope, trigger_source.
- `hlq/risk/circuit_breaker_trips` — labelled by cb_id, worker_id.
- [FILL: add any additional metrics needed for the gate dashboard.]

---

### 6.11 Testing requirements

[FILL: Define the minimum test coverage required before this spec is considered implemented.
Follow TDD per CLAUDE.md. Each gate and circuit breaker must have:]

- [FILL: A unit test for the pass condition (all inputs within limits).]
- [FILL: A unit test for the deny condition (at-limit and over-limit).]
- [FILL: A fail-closed test: gate state store unreachable → DENY.]
- [FILL: An integration test for the full pipeline: a Signal that passes all 9 gates → allow.]
- [FILL: An integration test for a Signal that fails at each gate position → deny at that gate, no evaluation of downstream gates (or define whether gates continue evaluating for audit purposes).]
- [FILL: Kill-switch propagation test: trip GLOBAL_FLATTEN, confirm all worker replicas deny within latency budget.]
- [FILL: Daily-loss accumulator test: inject fills that push accumulated loss to 99% of limit, confirm G5 DENY on the next Signal.]
- [FILL: Circuit-breaker escalation test: simulate N consecutive losses, confirm cool-down schedule activates correctly.]

---

## 7. Interface contracts you own

The consuming agent MUST append these two rows to the context pack §6 registry. They are
registered as **Status: Defined** once the spec is complete.

### `IF-GATE-DECISION`
- **Owner prompt:** 16
- **Consumers:** 14 (execution checks verdict before order submission), 22 (agents check
  before money-moving actions)
- **Summary:** Verdict object emitted by every gate evaluation. Fields: `verdict`
  (allow/deny/modify), `which_gate`, `limit_name`, `observed`, `threshold`, `reason`,
  `suggested_action`, `ts`, `worker_id`, `signal_id`. See §6.7 for full schema. Stored in
  the telemetry pipeline for audit; consumed synchronously by the execution layer.

### `IF-KILLSWITCH`
- **Owner prompt:** 16
- **Consumers:** 14 (execution halts and flattens on GLOBAL_FLATTEN), 22 (agents subscribe
  to halt events), 17 (observability surfaces trips and re-arms)
- **Summary:** Signal channel (logical name: `hlq-<env>-kill-switch`) plus message schema
  (`scope`, `worker_id`, `reason`, `triggered_by`, `ts`, `re_arm_token`). Two scopes:
  WORKER_HALT (stops one worker's Signal processing) and GLOBAL_FLATTEN (stops all workers
  AND closes all positions AND freezes until human re-arm). See §6.6 for full spec.

> **Registry update instruction:** After completing the spec, open
> `trading-agent/docs/production/01-shared-context-pack.md`, find the `IF-GATE-DECISION` and
> `IF-KILLSWITCH` rows in §6, and change their `Status` from `TBD` to `Defined`. Fill the
> `Summary` column with the one-line descriptions above. Do not edit any other rows.

---

## 8. Acceptance criteria

Paul considers the spec complete when ALL of the following are satisfied:

- [ ] Every gate G1–G9 has: input schema, threshold param name, pass/deny pseudocode, latency
      budget, and a concrete `IF-GATE-DECISION` example in the `deny` case.
- [ ] Every circuit breaker CB1–CB4 has: trigger, scope, cool-down schedule, auto-reset or
      human-required, and interaction with the G8 gate.
- [ ] `IF-GATE-DECISION` schema is fully field-specified with types, nullability, and the
      `modify` rule.
- [ ] `IF-KILLSWITCH` schema is fully field-specified; both WORKER_HALT and GLOBAL_FLATTEN
      scopes are defined with their trigger sources and propagation latency target.
- [ ] All TBD params in context pack §4 are resolved with concrete defaults and rationale.
- [ ] Daily-loss tracking section specifies aggregation formula, UTC-midnight reset, trip
      action, update frequency, and fail-closed behavior on stale data.
- [ ] Autonomy-band enforcement section contains executable pseudocode (not just prose).
- [ ] Gate state store key schema is complete; startup reconciliation procedure is defined.
- [ ] Integration points for prompts 14, 22, and 17 are explicitly stated.
- [ ] Testing requirements enumerate at least the listed test cases (§6.11).
- [ ] No `[FILL]` placeholders remain in the output spec.
- [ ] The two owned contracts are appended/updated in context pack §6 with `Status: Defined`.
- [ ] No decisions outside this spec's ownership scope have been made (non-goals honored).
- [ ] Open cross-prompt conflicts (if any) are flagged `@paul` in §9.

---

## 9. Handoff

**Downstream prompts that consume this spec:**

| Prompt | What it needs from spec 16 |
|--------|---------------------------|
| 14 — Order execution | `IF-GATE-DECISION` verdict schema; gate state store write-back contract for position updates; execution path for GLOBAL_FLATTEN flatten orders. |
| 22 — Agent roles & responsibilities | Autonomy-band enforcement rule (§6.8); `IF-KILLSWITCH` subscription model; `IF-GATE-DECISION` for agent action validation. |
| 17 — Observability & monitoring | Metric names from §6.10; kill-switch trip events; gate-deny counts by gate ID. |
| 20 — Verification & validation | Which gates must be exercised in testnet promotion testing (at minimum: G5, G8, CB1). |
| 21 — Param tuning | `MAX_DAILY_LOSS_PCT`, `MAX_LEVERAGE`, `MAX_POSITION_USD_PER_STRATEGY` are tunable; tuning must stay within floor/ceiling from §6.2 limit table. |

**One-paragraph summary to pass to those agents:**

> Spec 16 owns the complete risk gate pipeline (G1–G9: data freshness, per-worker position
> cap, total capital cap, leverage cap, daily loss, concurrency cap, fee viability, kill-switch
> state, rate limit), the `IF-GATE-DECISION` verdict object, and the `IF-KILLSWITCH` channel
> with WORKER_HALT and GLOBAL_FLATTEN scopes. Pilot limit values are resolved: $200 per worker
> (max $1,000 total), 5 max concurrent strategies, 2x max leverage, 2%/day loss kill-switch,
> >0.07% fee-viability floor, 5-loss streak breaker. All gates fail-closed. Daily loss includes
> unrealized P&L, resets UTC midnight, trips GLOBAL_FLATTEN automatically. Kill switches are
> human-gated to re-arm; circuit breakers have auto-expiring cool-downs. The autonomy band
> (context pack §4/D2) is enforced by running the full gate pipeline against projected state —
> any agent action that would breach a gate is denied and escalated to `IF-AGENT-ACTION`
> (prompt 22's contract). Prompt 14 must check `verdict` before every order; prompt 22 must
> subscribe to `IF-KILLSWITCH` events; prompt 17 must build sinks for the six metric names
> listed in §6.10.
