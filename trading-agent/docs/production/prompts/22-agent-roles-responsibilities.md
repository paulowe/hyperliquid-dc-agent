# Prompt 22 — Agent Roles & Responsibilities

> **Tier 4 prompt.** Hand this file, plus the context pack path and the upstream spec paths
> listed below, to a fresh Claude agent. The agent fills the embedded spec skeleton (§6) and
> writes the result to `trading-agent/docs/production/specs/22-agent-roles-responsibilities.md`.
> It also appends the owned contract `IF-AGENT-ACTION` to the context pack §6 registry.

---

## 1. Role & mission

You are authoring the **Agent Roles & Responsibilities spec** for the Hyperliquid production
trading system. This spec defines who the agents are, what each is allowed to do without human
approval, and the precise mechanical boundary between autonomous action and human-gated action.

Your single deliverable is a complete, unambiguous spec that any engineer (or future build agent)
can implement from scratch with no further design decisions. Every role must have an explicit
mission, an enumerated allowed-action set, an enumerated forbidden-action set, a named tool and
skill list (for prompt 23 to consume), and a concrete autonomy level. Every agent action emits
a structured `IF-AGENT-ACTION` envelope that is the enforcement point and the audit trail for
the autonomy rule from context pack §4.

This is a **Tier 4** prompt. It sits at the top of the dependency DAG and must synthesize the
complete risk envelope (spec 16), observability contracts (spec 17), promotion gates (spec 20),
and param-tuning loop (spec 21) into a coherent agent organization. Nothing in this spec should
duplicate or override those upstream decisions — it wraps them.

---

## 2. Required reading

Read these documents **in full** before touching the spec skeleton:

1. `trading-agent/docs/production/01-shared-context-pack.md` — locked decisions, autonomy
   rule (§4), naming conventions (`agent/<role>`, §5), contract registry (§6, especially
   `IF-GATE-DECISION` and `IF-KILLSWITCH` owned by 16, `IF-PROMOTION-GATE` owned by 20,
   `IF-METRIC-NAME` owned by 17, `IF-DEPLOY-ARTIFACT` owned by 19), ownership map (§8).

2. Upstream spec `specs/16-risk-gates-killswitch.md` — the gate pipeline (G1–G9), the
   `IF-GATE-DECISION` verdict object (field-level schema), the `IF-KILLSWITCH` channel and
   both scopes (WORKER_HALT, GLOBAL_FLATTEN), the autonomy-band enforcement pseudocode
   (§6.8 of that spec), and the limit table (§6.2). If the spec does not yet exist, fall
   back to the §6 registry entry and the context pack §4 risk envelope defaults.

3. Upstream spec `specs/17-observability-monitoring.md` — alert policies (§6.5), the Pub/Sub
   alert topic (`hlq-{env}-alerts`), the health state machine, and the `IF-METRIC-NAME`
   taxonomy. Agents subscribe to alerts and act on them; the routing table in spec 17 names
   which alerts trigger which agent loops. If the spec does not yet exist, fall back to the
   prompt 17 defaults (email + Pub/Sub routing, `agent/ops` for remediation loops).

4. Upstream spec `specs/20-verification-validation.md` — the `IF-PROMOTION-GATE` contract
   (backtest → testnet → live promotion criteria). Agents participate in the promotion
   workflow; they must not promote unilaterally. If spec does not yet exist, use: all
   promotion decisions above the testnet→live boundary require Paul's explicit approval.

5. Upstream spec `specs/21-param-tuning-strategy-monitoring.md` — the retune loop spec,
   what parameters are inside the auto-tuning band vs what requires human approval. If spec
   does not yet exist, use the context pack §4 defaults: agents may tighten (not widen) a
   threshold by up to 20% of its current value without approval; widening any limit always
   requires human gate.

---

## 3. Locked decisions

Honor all context pack §2 locked decisions. Key ones for this spec:

| # | Decision | Implication for this spec |
|---|----------|--------------------------|
| D1 | Deliverable = prompts with spec skeletons | This file is a prompt; the output is a spec. Do not conflate them. |
| D2 | Agents autonomous within hard risk limits; breach → human gate | The `IF-AGENT-ACTION` envelope IS the enforcement of D2 at the agent layer. Every action checks the gate before executing. |
| D4 | Multi-strategy, multi-pair concurrent workers | Agents must be scoped to workers by identity (`worker/<strategy>/<symbol>/<env>`); cross-worker actions are elevated risk. |
| D7 | Small pilot: $100–$1,000 capital, ≤2%/day max loss | The autonomy band is calibrated to this envelope. Very little agent-autonomous capital movement is safe at this scale. |
| D8 | GCP Secret Manager, delegated API wallets | Key rotation is a human-gated operation. No agent may initiate key rotation autonomously. |

Additional local locked decisions for this spec:

| # | Decision |
|---|----------|
| L1 | **Execution is code, not an agent.** There is no `agent/executor` role. Order submission, fill reconciliation, and position management are handled by the execution runtime (spec 14). An agent may request an action (via `IF-AGENT-ACTION`) but never places an order directly. This must be called out explicitly in the spec. |
| L2 | **Single-writer per worker.** At most one agent may hold a write-intent lock on a given worker identity at any moment. This prevents two agents from issuing conflicting instructions to the same worker simultaneously. |
| L3 | **Fail-closed on approval timeout.** If an agent raises an approval request and does not receive Paul's explicit approval within the timeout window (default: 24h for non-emergency, 1h for time-sensitive), the action is NOT taken. The agent does not retry autonomously. |
| L4 | **Dry-run mode exists.** Every non-read-only agent action must support a dry-run path that logs the projected outcome without modifying state. Agents running in `HLQ_DRY_RUN=true` mode MUST use this path. |
| L5 | **Stale context invalidates actions.** An agent must re-check the gate pipeline at the moment of execution, not at the moment of decision. A `IF-GATE-DECISION` result older than `HLQ_GATE_TTL_S` (default: 60s) is treated as expired and must be re-evaluated. |

---

## 4. Scope & non-goals

**This spec OWNS:**
- The canonical roster of agent roles and their `agent/<role>` names (context pack §5 reserved
  the namespace; this spec fills it).
- The mission, allowed actions, forbidden actions, tool/skill references, and autonomy level
  for each role.
- The `IF-AGENT-ACTION` contract definition (the action envelope: type, target, justification,
  gate-check result, autonomy verdict, evidence, timestamp, agent role).
- The autonomy boundary matrix (RACI-style) across every lifecycle action — specifying whether
  each action is autonomous, needs approval, or is human-only.
- The escalation and approval workflow (how an agent requests approval, timeout behavior,
  how Paul approves).
- Guardrails against agent failure modes (hallucination, runaway loops, conflicting agents,
  stale context).
- Coordination: resolving the kill-switch coordinator ownership gap (flagged by prompt 14).
- The minimal set of decisions that are ALWAYS human-only (Paul's exclusive gate).
- How agents are invoked (on-trigger vs long-running loop) and the default for a solo operator.

**Explicit non-goals (do NOT decide these — defer to the owning prompt):**
- Risk limit values and gate pipeline logic → spec 16 owns `IF-GATE-DECISION`, `IF-KILLSWITCH`.
  This spec consumes those contracts; it does NOT redefine gate logic.
- The skills catalog, loop definitions, and plugin implementations → prompt 23 owns those.
  This spec names the skills an agent uses; prompt 23 defines each skill's implementation.
- Evaluation methodology for agents or strategies → prompt 24 owns `IF-EVAL-RESULT`.
- Metric wiring, alert conditions, and SLO definitions → spec 17 owns `IF-METRIC-NAME`.
- Promotion gate criteria (pass/fail thresholds for backtest→testnet→live) → spec 20 owns
  `IF-PROMOTION-GATE`. This spec defines the agent's role in that workflow, not the gate itself.
- Infrastructure provisioning or compute substrate → prompt 11.
- Key rotation procedures → spec 15.
- CI/CD pipeline structure → spec 19.

---

## 5. Open questions & defaults

Decide each of the following in the spec. The default is the safe answer for a solo operator
at pilot scale. Flag anything that genuinely requires Paul's input as `@paul`.

| # | Question | Default | Rationale |
|---|----------|---------|-----------|
| OQ1 | Are agents long-running loops or invoked on-trigger? | **On-trigger** (Pub/Sub alert → agent run; cron schedule for review loops). Not always-on. | A solo operator at pilot scale does not need 24/7 agent presence; alert-driven invocation keeps GCP cost low and avoids runaway-loop risk. |
| OQ2 | Single ops-agent vs role-separated agents? | **Few well-scoped roles** (4 roles: `agent/ops`, `agent/tuner`, `agent/reviewer`, `agent/researcher`). No monolithic super-agent. | Role separation limits blast radius: a tuner bug cannot accidentally restart workers; a reviewer bug cannot submit orders. Each role maps to a scoped set of skills (prompt 23). |
| OQ3 | Primary approval channel? | **GitHub PR + email notification** to paulowe.ai@gmail.com. For time-sensitive emergencies, a Pub/Sub message to `hlq-{env}-alerts` with `severity=CRITICAL` produces an immediate email alert. | GitHub PR is auditable and reversible; it forces a review step before any significant action takes effect. |
| OQ4 | Can an agent restart a crashed worker autonomously? | **Yes, iff**: (a) the worker identity's kill-switch is NOT set, (b) the global kill-switch is NOT set, (c) the daily loss gate (G5) is not within 80% of limit, and (d) the restart count in the last hour is < 3. Otherwise, notify Paul and stop. | Single-worker crash recovery is low-risk at pilot scale. Rapid-restart loops (>3/hour) indicate a systemic problem requiring human diagnosis. |
| OQ5 | Can an agent tune a param autonomously? | **Yes, within the auto-band** defined in spec 21. Outside the auto-band: open a PR, notify Paul, wait for approval. Widening any risk limit always requires Paul. | Tuning within the auto-band is the entire purpose of `agent/tuner`; it would be useless if every param change required human approval. The band is the safety net. |
| OQ6 | Can an agent promote a strategy from backtest to testnet? | **Yes** (low-risk promotion — no real money). Testnet → live promotion always requires Paul's explicit approval (a GitHub PR merged by Paul). | Testnet promotion is reversible and costs nothing. Live promotion deploys real capital — it is human-only. |
| OQ7 | Who coordinates the GLOBAL kill-switch flatten? | **`agent/ops`** owns the coordination process: on receiving `IF-KILLSWITCH` scope=GLOBAL_FLATTEN, it issues flatten orders to all workers via their execution interfaces (spec 14), confirms fills, and emits a SESSION_END event. Spec 16 owns the trigger signal; `agent/ops` owns the coordination sequencing. | This resolves the gap flagged in prompt 14. The trigger signal is 16's domain; the fan-out coordination to multiple workers is an operational concern — it belongs with the ops agent. |
| OQ8 | What is the approval timeout for non-emergency actions? | **24 hours**. For time-sensitive actions tagged `urgency=high` (e.g. a param change during an ongoing drawdown): **1 hour**. After timeout: action is NOT taken; agent logs an expiry event and notifies Paul again. | Fail-closed: no action beats a wrong action. |
| OQ9 | Can two agents act on the same worker simultaneously? | **No.** A distributed lock (`gate:agent_lock:<worker_id>` in the gate state store) is acquired before any write-intent action on a worker. If the lock is held, the second agent backs off and retries after a jitter interval, up to 3 attempts, then raises a conflict event to Paul. | Prevents conflicting instructions (e.g. `agent/tuner` changing a param while `agent/ops` is restarting the same worker). |
| OQ10 | How does Paul approve an agent-raised PR? | **Merging the PR on GitHub** constitutes approval. The agent polls the PR state (or receives a webhook) and proceeds on merge. | Leverages the existing GitHub + Cloud Build CI/CD chain (spec 19). No separate approval UI needed. |

---

## 6. Spec skeleton to fill

> **Instructions for the consuming agent:** Fill every `[FILL]` placeholder. Do not leave any
> `[FILL]` in the output spec. Preserve all table structures and add rows as needed. Where a
> section says "define the schema", produce a concrete field table with types, required flags,
> and descriptions. Where it says "define the logic", produce explicit pseudocode or a decision
> table — prose alone is insufficient. Acceptance criteria (§8) list every required element.

---

### 6.1 Overview & philosophy

[FILL: 3–4 paragraphs covering:]

- [FILL: The agent layer's role in the system — how it sits atop the trading lifecycle spine
  (data → signal → gate → execute → reconcile → monitor → eval → retune) and acts as the
  autonomous operator that keeps it running within the risk envelope. The system trades without
  agents; agents keep the system healthy and propose improvements.]

- [FILL: The two-tier action model — most things the agent layer does are read-only (monitoring,
  analysis, reporting) and carry zero risk. Only a small subset of actions cross into
  write-territory (restarting workers, changing params, promoting strategies). The autonomy
  rule (context pack §4/D2) applies only to write actions; read actions are always allowed.]

- [FILL: Why execution is not an agent (L1): order placement, fill handling, and position
  management are deterministic code paths, not LLM-driven. An agent may request a position
  close (via the execution runtime's interface) but the execution layer makes no LLM calls.
  This separation makes execution auditable and latency-predictable.]

- [FILL: Solo-operator design principle: for a single primary engineer, the agent org must be
  minimal and boring. Four roles, each scoped tightly, each invoked on-trigger (not always-on).
  The agents assist Paul — they are not autonomous businesses.]

---

### 6.2 Agent org chart — role roster

> The full canonical list of agent roles. Context pack §5 reserves the `agent/<role>` namespace;
> this section fills it. Prompt 23 (skills catalog) consumes this list to map each role to its
> skill implementations.

#### 6.2.1 `agent/ops`

[FILL: Complete the following fields for this role:]

**Mission:** [FILL: One sentence. Monitor the live system health (workers, data feeds,
reconciliation), respond to alerts within the autonomy band (restart healthy workers,
clear circuit-breaker cool-downs that have lapsed), and coordinate global kill-switch
flatten sequences when triggered by spec 16.]

**Invocation model:** [FILL: On-trigger via Pub/Sub alert topic `hlq-{env}-alerts` (spec 17
routing table). Also a scheduled review loop (default: every 15 minutes via Cloud Scheduler)
that checks worker health metrics without waiting for an alert.]

**Allowed actions (exhaustive — any action not on this list is forbidden for this role):**
[FILL: produce a numbered list. Minimum required entries:]
1. [FILL: Read worker health metrics from Cloud Monitoring (`IF-METRIC-NAME`).]
2. [FILL: Read gate state store (read-only: daily loss, kill-switch flags, circuit-breaker
   cool-downs, position notional).]
3. [FILL: Restart a crashed/stuck worker iff all four conditions in OQ4 are met. Emits
   `IF-AGENT-ACTION` with `action_type=RESTART_WORKER` before executing.]
4. [FILL: Coordinate GLOBAL_FLATTEN sequence on receipt of `IF-KILLSWITCH` scope=GLOBAL_FLATTEN:
   fan out flatten instructions to all workers (via spec 14 execution interface), confirm
   fills, emit SESSION_END events.]
5. [FILL: Page Paul (email + Pub/Sub) when a condition requires human action.]
6. [FILL: Invoke the `monitor-ops` skill to collect and summarize system state.]
7. [FILL: Invoke the `account-status` skill to read live position and account equity.]
8. [FILL: Acquire and release the per-worker agent lock (`gate:agent_lock:<worker_id>`) before
   and after any write-intent action (OQ9).]

**Forbidden actions:**
[FILL: explicit list. Minimum required:]
- [FILL: Change any strategy parameter or risk limit — that is `agent/tuner`'s domain.]
- [FILL: Promote any strategy to live — that requires Paul's approval.]
- [FILL: Initiate key rotation — spec 15 is human-gated.]
- [FILL: Submit orders directly — execution is code (L1). Ops can request a close via the
  execution interface but cannot call the HL exchange API directly.]
- [FILL: Take any action on a worker whose kill-switch flag is set — halt and notify Paul.]
- [FILL: Restart a worker more than 3 times in 60 minutes without Paul's approval (OQ4).]

**Skills / tools used (reference prompt 23 for implementations):**
[FILL: list skill names from the existing skills catalog, e.g. `monitor-ops`, `account-status`,
`sub-transfer` (read-only). Reference prompt 23 for any new skills this role requires.]

**Autonomy level:**
[FILL: "Autonomous for: read-only queries, single-worker restart (within OQ4 conditions),
GLOBAL_FLATTEN coordination (triggered by spec 16 signal, not agent decision). Requires
Paul approval for: anything exceeding restart limits, any action on a kill-switched worker,
any action that would modify the risk envelope."]

---

#### 6.2.2 `agent/tuner`

[FILL: Complete the following fields for this role:]

**Mission:** [FILL: One sentence. Monitor strategy performance health signals (from spec 21
retune loop), propose or apply parameter adjustments within the auto-band, and open approval-
required PRs for changes outside the auto-band.]

**Invocation model:** [FILL: Scheduled — daily review loop (default: once per 24h UTC midnight
+ 1h, after daily-loss accumulator resets). Also triggered by alert: `hlq/strategy/win_rate`
below warning threshold, or `hlq/trading/fee_drag_usd` exceeding a configurable ceiling.]

**Allowed actions:**
[FILL: numbered list. Minimum required:]
1. [FILL: Read BQ telemetry tables (`hlq_telemetry.*`) to query trade performance, P&L, and
   DC event distributions.]
2. [FILL: Invoke the `backtest` skill to run a parameter sweep on historical candles (read-only,
   no live system impact).]
3. [FILL: Invoke the `scaling-laws` skill to validate DC scaling-law fits (read-only).]
4. [FILL: Invoke the `review-trades` skill to pull recent fill data and compute metrics.]
5. [FILL: Apply a parameter change to a live worker configuration iff: (a) the new value is
   within the auto-band defined in spec 21, (b) the full gate pipeline passes against projected
   state (spec 16 §6.8 autonomy-band check), (c) the per-worker agent lock is held, and (d)
   the new value does not widen any risk limit. Emits `IF-AGENT-ACTION` with
   `action_type=PARAM_CHANGE` before applying.]
6. [FILL: Open a GitHub PR proposing a parameter change outside the auto-band, including
   backtest evidence and gate-check results. Notify Paul via email. Then STOP — do not apply
   the change until Paul merges the PR.]
7. [FILL: Invoke the `analyze-mfe` skill to compute MFE/MAE distributions and recommend
   trailing-stop or TP adjustments.]

**Forbidden actions:**
[FILL: explicit list. Minimum required:]
- [FILL: Widen any risk limit (`MAX_DAILY_LOSS_PCT`, `MAX_LEVERAGE`, `MAX_POSITION_USD_PER_STRATEGY`,
  etc.) autonomously — always human-gated.]
- [FILL: Change params on a kill-switched or circuit-broken worker without Paul's approval.]
- [FILL: Promote a strategy configuration to live — that is `agent/reviewer`'s domain + Paul's
  approval.]
- [FILL: Submit or cancel orders — execution is code (L1).]
- [FILL: Modify gate state store directly — read-only access only.]

**Skills / tools used:**
[FILL: `backtest`, `review-trades`, `scaling-laws`, `analyze-mfe`. Reference prompt 23 for
new skills this role requires (e.g. a `tune-params` skill that wraps the retune loop from
spec 21).]

**Autonomy level:**
[FILL: "Autonomous for: all read-only analysis, param changes within the auto-band AND all
gates pass. Requires Paul approval for: any param change outside the auto-band, any risk-
limit widening, any action on a stopped/kill-switched worker."]

---

#### 6.2.3 `agent/reviewer`

[FILL: Complete the following fields for this role:]

**Mission:** [FILL: One sentence. Review code changes and pull requests for correctness, safety,
and compliance with spec contracts; validate strategy configs against the promotion gate
(`IF-PROMOTION-GATE`); verify that deployed changes behave as intended before Paul merges
to main or promotes to live.]

**Invocation model:** [FILL: On-trigger — invoked when a PR is opened on the repository (GitHub
Actions webhook) or when explicitly requested by Paul. Also invoked as part of the promotion
workflow (spec 20): after a backtest passes `IF-PROMOTION-GATE`, `agent/reviewer` validates
the config before testnet deployment.]

**Allowed actions:**
[FILL: numbered list. Minimum required:]
1. [FILL: Read the repository code and diff of any PR (`code-review` skill).]
2. [FILL: Run the test suite in a dry-run/testnet environment (`verify` skill).]
3. [FILL: Invoke the `validate-dc` skill to check a bot configuration YAML for safety and
   profitability before any deployment.]
4. [FILL: Post inline PR comments with findings (via GitHub API).]
5. [FILL: Approve a PR for testnet deployment (comment or label on GitHub) iff: all tests pass,
   no security findings, config passes `validate-dc`. Emits `IF-AGENT-ACTION` with
   `action_type=APPROVE_PR` before posting approval.]
6. [FILL: Block a PR (post a blocking review) if any safety or spec-compliance issue is found.]
7. [FILL: Run a `security-review` on the diff before any promotion event.]

**Forbidden actions:**
[FILL: explicit list. Minimum required:]
- [FILL: Merge a PR — only Paul may merge. The reviewer approves or blocks; Paul decides.]
- [FILL: Approve testnet → live promotion autonomously. That approval always requires Paul
  (OQ6, L3).]
- [FILL: Modify live worker configuration — that is `agent/tuner`'s domain.]
- [FILL: Submit orders or touch the gate state store — read-only at the execution layer.]

**Skills / tools used:**
[FILL: `code-review`, `verify`, `validate-dc`, `security-review`. Reference prompt 23.]

**Autonomy level:**
[FILL: "Autonomous for: posting code review comments, blocking PRs, approving backtest→testnet
promotions. Requires Paul approval for: testnet→live promotion (always human-only, OQ6),
any security finding that would halt a release."]

---

#### 6.2.4 `agent/researcher`

[FILL: Complete the following fields for this role:]

**Mission:** [FILL: One sentence. Run backtests, scaling-law analyses, and strategy discovery
experiments entirely in simulation; surface findings as evidence packages (PR or structured
report) for Paul and `agent/tuner` to act on — never touches the live system.]

**Invocation model:** [FILL: On-demand (Paul invokes explicitly) or on a weekly scheduled loop
(default: Sunday UTC 03:00, off-peak GCP cost window). Never triggered by live alerts — it is
a research role, not an operational one.]

**Allowed actions:**
[FILL: numbered list. Minimum required:]
1. [FILL: Invoke the `backtest` skill with any symbol, threshold, and parameter range.]
2. [FILL: Invoke the `scaling-laws` skill to validate power-law fits on historical data.]
3. [FILL: Invoke the `analyze-mfe` skill to compute MFE/MAE distributions from BQ telemetry.]
4. [FILL: Read BQ telemetry tables for historical analysis (read-only).]
5. [FILL: Fetch and analyze external research (`deep-research` skill) on market microstructure
   or DC-related topics.]
6. [FILL: Open a GitHub PR with findings, parameter recommendations, and supporting evidence.
   Tag Paul for review. Then STOP — does not apply any changes.]
7. [FILL: Write structured experiment records under `experiments/NNN-<name>/` (config.yaml,
   results.json, notes.md per CLAUDE.md convention).]

**Forbidden actions:**
[FILL: explicit list. Minimum required:]
- [FILL: Touch any live worker, configuration, or execution system — strictly simulation-only.]
- [FILL: Apply parameter changes autonomously — that is `agent/tuner`'s domain.]
- [FILL: Submit orders or access the gate state store in write mode.]
- [FILL: Trigger kill switches or circuit breakers — no live system access at all.]

**Skills / tools used:**
[FILL: `backtest`, `scaling-laws`, `analyze-mfe`, `deep-research`, `review-trades` (read-only
fill data). Reference prompt 23 for any new research skills required.]

**Autonomy level:**
[FILL: "Fully autonomous for all read-only analysis and simulation. May open PRs with findings.
Never autonomous for any live-system action — zero live-system write access. Findings are
inputs to `agent/tuner` (auto-band changes) or Paul (out-of-band changes)."]

---

#### 6.2.5 Execution is NOT an agent — explicit call-out

[FILL: Write a dedicated paragraph (minimum 150 words) making this explicit: there is no
`agent/executor` role. Order submission, order cancellation, position management, fill
reconciliation, and execution-layer state updates are implemented as deterministic code paths
in spec 14, not as LLM agent loops. The reasons are: (1) latency — LLM inference is
incompatible with the <500 ms signal-to-fill latency budget; (2) determinism — order
idempotency and reconciliation require exact, reproducible logic, not language-model
generation; (3) safety — a bug in an agent that placed real orders could cause unbounded
losses before it is stopped; spec 16's gate pipeline already enforces every safety
constraint. An agent may CALL the execution runtime's interface (e.g. request a
market-close for a specific worker) but the execution runtime itself contains no LLM calls.
If a future role were to be added that interacts more directly with execution, it would
require an explicit §3 locked decision and a cross-prompt conflict flag to prompt 14.]

---

### 6.3 `IF-AGENT-ACTION` — contract definition

> **Owning prompt: 22 (this spec).** Consumers: 16 (gate pipeline reads `gate_check` result),
> 21 (param-tuning loop reads action records), 23 (skill implementations emit this envelope),
> 24 (evals consume action records for agent evaluation).

Every action an agent takes — whether read-only or write-intent, whether autonomous or
approval-required — emits exactly one `IF-AGENT-ACTION` object before execution begins.
This is the audit trail and the enforcement point of the autonomy rule (context pack §4/D2).

[FILL: Complete the full field-level schema:]

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `action_id` | string (UUID v4) | yes | [FILL: Unique identifier for this action event. Never reused.] |
| `action_type` | enum | yes | [FILL: Define the full enum. Minimum values: `RESTART_WORKER`, `PARAM_CHANGE`, `FLATTEN_POSITION`, `APPROVE_PR`, `BLOCK_PR`, `PROMOTE_STRATEGY`, `REQUEST_APPROVAL`, `READ_ONLY_QUERY`, `GLOBAL_FLATTEN_COORDINATE`, `NOTIFY_HUMAN`. Define what each value means.] |
| `agent_role` | string (`agent/<role>`) | yes | [FILL: Must be one of the four roles defined in §6.2. Emitted by the invoking agent.] |
| `target` | string | yes | [FILL: The resource being acted on. For worker actions: `worker/<strategy>/<symbol>/<env>`. For param changes: `worker/<id>/param/<param_name>`. For PR actions: the GitHub PR URL. For global flatten: `system/all_workers`.] |
| `justification` | string | yes | [FILL: Human-readable explanation of why this action is being taken. Should reference the alert, metric value, or analysis that motivated the action. Minimum 20 characters.] |
| `evidence` | object | yes | [FILL: Structured evidence supporting the action. Schema varies by action_type. For PARAM_CHANGE: `{old_value, new_value, backtest_pf, win_rate, sample_size}`. For RESTART_WORKER: `{last_heartbeat_s, error_log_excerpt, restart_count_1h}`. For FLATTEN_POSITION: `{trigger_source, current_pnl_usd, open_position_usd}`. Minimum: a non-empty dict.] |
| `gate_check` | `IF-GATE-DECISION` object | yes for write actions | [FILL: The result of running the spec 16 autonomy-band check (§6.8 of spec 16) against projected state. For READ_ONLY_QUERY actions: null (no gate check required). For all write actions: must be present and non-null. If gate_check is absent and action_type is not READ_ONLY_QUERY, the action is rejected.] |
| `autonomy_verdict` | enum: `auto` \| `needs_approval` | yes | [FILL: `auto` iff: `gate_check.verdict == allow` AND `action_type` is within the role's allowed autonomous action list AND all conditions for that action type (OQ4, OQ5, OQ6 etc.) are satisfied. `needs_approval` in all other cases.] |
| `approval_pr_url` | string (URL) | conditional | [FILL: Required when `autonomy_verdict == needs_approval`. The GitHub PR URL that Paul must merge to approve. Null when `autonomy_verdict == auto`.] |
| `urgency` | enum: `low` \| `normal` \| `high` | yes | [FILL: `high` triggers 1-hour approval timeout (L3/OQ8); `normal` triggers 24-hour timeout; `low` for informational actions (no timeout). Define which action_types default to which urgency.] |
| `dry_run` | boolean | yes | [FILL: `true` if the system is in `HLQ_DRY_RUN=true` mode; in that case, the action is logged but not executed (L4). The `IF-AGENT-ACTION` record is still emitted with `dry_run=true`.] |
| `ts` | string (ISO-8601 UTC) | yes | [FILL: Timestamp when the action was decided (before gate check). Not when it was executed.] |
| `execution_ts` | string (ISO-8601 UTC) or null | no | [FILL: Timestamp when the action was executed. Null if not yet executed (e.g. awaiting approval, or dry_run=true).] |
| `outcome` | string or null | no | [FILL: Short description of result after execution (e.g. "Worker restarted, heartbeat resumed within 30s", "PR #42 opened"). Null until executed.] |
| `session_id` | string | yes | [FILL: Links to the bot session that triggered or is affected by this action. From the existing SESSION_START event. May be null for researcher actions not tied to a live session.] |

[FILL: Define the storage and retention for `IF-AGENT-ACTION` records. Suggested: append to a
new BQ table `hlq_telemetry.hlq_agent_actions` (prefix `hlq_` per naming convention). Specify
schema. State that this table is append-only (no deletes) and retained for 90 days minimum.
Reference `IF-TELEMETRY-EVENT` for the wire format.]

[FILL: Define which `IF-AGENT-ACTION` records must be logged to Cloud Logging at severity INFO
(all write actions) and which are logged at severity DEBUG (read-only queries). Reference the
log schema from spec 17 §6.2 — the `IF-AGENT-ACTION` record becomes the `payload` field of
the log event, with `event_type = AGENT_ACTION`.]

---

### 6.4 Autonomy boundary matrix

> This is the single authoritative reference for what each role can do autonomously vs what
> requires Paul's approval. Ground every row in the canonical autonomy rule (context pack §4):
> auto iff all spec-16 gates pass AND action stays inside the risk envelope AND the role's
> allowed-action list includes this action type.

[FILL: Produce the full matrix. Every row must have a concrete, actionable definition.
Add additional rows for any actions not listed below — this table must be exhaustive.]

| Action | `agent/ops` | `agent/tuner` | `agent/reviewer` | `agent/researcher` | Human (Paul) only |
|--------|-------------|---------------|------------------|--------------------|-------------------|
| Read metrics / logs / BQ | Auto | Auto | Auto | Auto | — |
| Read gate state store | Auto | Auto (read) | — | — | — |
| Restart crashed worker (within OQ4 conditions) | [FILL: Auto] | — | — | — | [FILL: Required if OQ4 conditions not met] |
| Clear lapsed circuit-breaker cool-down | [FILL] | — | — | — | [FILL] |
| Change strategy param within auto-band | — | [FILL: Auto, with gate check] | — | — | [FILL] |
| Change strategy param outside auto-band | — | [FILL: Needs approval — opens PR] | — | — | [FILL: Approves by merging PR] |
| Widen any risk limit | — | — | — | — | [FILL: Always human-only] |
| Allocate additional capital (above current PILOT_CAPITAL_USD) | — | — | — | — | [FILL: Always human-only] |
| Promote strategy: backtest → testnet | — | [FILL: Auto, if IF-PROMOTION-GATE passes] | [FILL: Auto-approve after review] | — | [FILL: Not required but may review] |
| Promote strategy: testnet → live | — | — | [FILL: Needs approval — opens PR] | — | [FILL: Always required — merges PR] |
| Deploy new strategy to production | — | — | [FILL: Needs approval — opens PR] | — | [FILL: Always required — merges PR] |
| WORKER_HALT (manual) | [FILL: Auto, at Paul's request] | — | — | — | [FILL: May issue directly] |
| GLOBAL_FLATTEN coordinate (triggered by spec 16) | [FILL: Auto — ops executes the fan-out] | — | — | — | [FILL: Re-arm after flatten is human-only] |
| Re-arm kill switch after trip | — | — | — | — | [FILL: Always human-only] |
| Rotate API keys | — | — | — | — | [FILL: Always human-only (spec 15)] |
| Open approval PR for out-of-band action | [FILL] | [FILL] | [FILL] | [FILL] | [FILL: Reviews and merges] |
| Run backtest / scaling-laws analysis | — | [FILL: Auto] | — | [FILL: Auto] | — |
| Post PR code review comment | — | — | [FILL: Auto] | — | — |
| Merge a PR | — | — | — | — | [FILL: Always human-only] |
| Add new symbol to live trading | — | — | — | — | [FILL: Always human-only] |
| Modify `HLQ_DRY_RUN` mode flag | — | — | — | — | [FILL: Always human-only] |
| Modify agent autonomy band parameters | — | — | — | — | [FILL: Always human-only] |

[FILL: After the table, add a prose section (minimum 100 words) that identifies the three
highest-risk rows and explains WHY they are human-only, referencing specific risk envelope
params from spec 16. This makes the rationale auditable.]

---

### 6.5 Escalation & approval workflow

[FILL: Define the complete workflow — what happens when an agent decides it needs approval.
The workflow must be unambiguous enough to implement.]

#### 6.5.1 Triggering an approval request

[FILL: Step-by-step procedure an agent follows when `autonomy_verdict == needs_approval`:]
1. [FILL: Emit `IF-AGENT-ACTION` with `autonomy_verdict=needs_approval`, `approval_pr_url` set
   to null (PR not yet created), `outcome` null.]
2. [FILL: Create a GitHub PR in the repository. PR title format: `[agent/<role>] <action_type>:
   <target> — <brief justification>`. PR body must include: the full `IF-AGENT-ACTION` JSON
   as a collapsible block, the gate-check result, the evidence dict, and a plain-English
   explanation a non-expert can understand. Label the PR with `agent-approval-required` and
   the appropriate `urgency` label.]
3. [FILL: Update the `IF-AGENT-ACTION` record in BQ with `approval_pr_url` set to the new PR URL.]
4. [FILL: Send email notification to paulowe.ai@gmail.com with subject `[HLQ] Agent approval
   needed: <action_type> on <target>` and a link to the PR. For urgency=high: also publish to
   Pub/Sub topic `hlq-{env}-alerts` with `severity=WARNING` so the alert system pings
   immediately.]
5. [FILL: Enter wait state. Do NOT take the action. Do NOT retry autonomously. Record a
   `WAITING_FOR_APPROVAL` log event every hour (for urgency=normal) or every 15 minutes
   (for urgency=high) until resolved.]

#### 6.5.2 Approval timeout behavior (fail-closed, L3)

[FILL: Define what happens when the timeout expires without approval:]
- [FILL: At timeout: set `outcome = "EXPIRED — no approval received within timeout window"` in
  the `IF-AGENT-ACTION` BQ record. Emit a `REQUEST_APPROVAL` action with `action_type=NOTIFY_HUMAN`
  to alert Paul that an action has expired. Do NOT take the original action.]
- [FILL: The agent may open a new PR re-proposing the action (e.g. if conditions have changed)
  but must not re-use the expired action_id — each attempt is a new `IF-AGENT-ACTION` record.]
- [FILL: State whether expired approvals are automatically purged from the open-PR backlog
  (suggested: close the PR with label `agent-approval-expired` after 48h for normal, 4h for high).]

#### 6.5.3 How Paul approves

[FILL: Define the exact approval mechanics:]
- [FILL: Primary path: Paul merges the GitHub PR. The CI/CD pipeline (spec 19) applies the
  approved change, then emits a deployment event. The agent detects the merge (GitHub webhook
  or polling) and updates the `IF-AGENT-ACTION` record with `execution_ts` and `outcome`.]
- [FILL: Emergency override path (for time-critical scenarios): Paul may invoke the `validate-dc`
  or `account-status` skill directly and manually apply a change, bypassing the PR flow. In
  this case, Paul must manually update the `IF-AGENT-ACTION` BQ record or accept that the
  agent will open a retrospective PR for audit purposes within 1 hour.]
- [FILL: Paul may also reject by closing the PR without merging. The agent detects closure,
  sets `outcome = "REJECTED by operator"`, and logs the decision.]

---

### 6.6 Guardrails against agent failure modes

[FILL: For each failure mode below, define a concrete mitigation and cite which system component
enforces it. Vague mitigations (e.g. "monitor carefully") are not acceptable.]

#### 6.6.1 Hallucinated actions (agent invents a justification or evidence)

[FILL: Mitigation must address both detection and prevention. At minimum:]
- [FILL: Gate re-check at execution time (L5): the gate pipeline is run against real system
  state at the moment of execution, not at the moment the agent decided to act. A stale
  `IF-GATE-DECISION` (older than `HLQ_GATE_TTL_S`, default 60s) is always rejected. This
  limits the damage window of a hallucinated justification.]
- [FILL: Evidence fields in `IF-AGENT-ACTION` are typed and validated: numeric fields must be
  numbers, worker_id must match the `worker/<strategy>/<symbol>/<env>` pattern (regex-validated
  at write time). Schema validation rejects malformed records before they can trigger actions.]
- [FILL: Approval-required path for out-of-band actions: Paul reviews the evidence in the PR
  before merging. A hallucinated justification will not survive human review.]
- [FILL: All `IF-AGENT-ACTION` records are written to BQ append-only. Post-hoc audit can detect
  patterns of unjustified actions.]

#### 6.6.2 Runaway loops (agent keeps re-triggering itself)

[FILL: Mitigation must cite a concrete rate limit or circuit breaker. At minimum:]
- [FILL: The restart rate cap in OQ4 (max 3 restarts per worker per hour) is enforced by reading
  `gate:agent_lock:<worker_id>` restart history from the gate state store before each restart.
  This is a hard cap, not just a guideline.]
- [FILL: The spec 16 rate gate (G9: max signals per worker per minute) prevents a tuner loop
  from flooding the gate pipeline with parameter tests.]
- [FILL: Agents are on-trigger (OQ1), not always-on. A Pub/Sub alert that fires repeatedly
  (indicating a flapping condition) does not result in infinite agent invocations because Cloud
  Pub/Sub + Cloud Run invocation counts are subject to a per-minute cap
  (`HLQ_MAX_AGENT_INVOCATIONS_PER_MIN`, default 10). If the cap is hit, publish a
  CRITICAL alert to Paul and suppress further invocations for 15 minutes.]
- [FILL: Exponential backoff with jitter for the per-worker agent lock acquisition retry (OQ9).
  Maximum 3 attempts before raising a conflict event to Paul.]

#### 6.6.3 Conflicting agents (two agents acting on the same worker)

[FILL: Mitigation references OQ9. Must define the full lock lifecycle:]
- [FILL: Lock key pattern: `gate:agent_lock:<worker_id>` in the gate state store (spec 16 §6.9
  key schema — add this row to that table in a cross-prompt conflict flag). TTL: 5 minutes
  (ensures the lock auto-expires if an agent crashes while holding it).]
- [FILL: Acquire protocol: check-and-set with the agent_role as value (so the lock owner is
  visible). If locked by another agent: back off (jitter: 10–30s), retry up to 3 times.
  After 3 failures: emit `IF-AGENT-ACTION` with `action_type=NOTIFY_HUMAN` and the conflict
  details, then STOP.]
- [FILL: Release protocol: release immediately after the action completes (success or failure).
  Never hold the lock across an approval-wait state (release before entering wait, re-acquire
  before executing after approval).]
- [FILL: Lock visibility: the gate state store must expose lock state to the `agent/ops`
  monitoring loop so Paul can see which agent holds which worker lock via the `account-status`
  or `monitor-ops` skills.]

#### 6.6.4 Stale-context actions (agent's memory reflects old state)

[FILL: Mitigation references L5. Must define the TTL enforcement:]
- [FILL: `HLQ_GATE_TTL_S` (default 60s): any `IF-GATE-DECISION` older than this must be
  re-evaluated against the current gate state store before the action is executed. Enforced
  in the action execution path, not just in the agent's reasoning loop.]
- [FILL: Position state re-read: before any FLATTEN_POSITION or PARAM_CHANGE action, the
  agent must read the current position from the HL API (source of truth, per context pack §7
  wallet model) and compare with the gate state store value. If they disagree by > 5% of
  notional, the action is blocked and Paul is notified.]
- [FILL: Worker health re-read: before any RESTART_WORKER action, the agent must read the
  current `hlq/worker/up` and `hlq/worker/heartbeat_age_s` metrics live (not from a cached
  Pub/Sub alert payload). The alert that triggered the agent may be up to `HLQ_ALERT_DELAY_S`
  (default 120s) stale.]

---

### 6.7 Kill-switch coordination (resolving the prompt-14 gap)

[FILL: This section definitively resolves the kill-switch coordinator ownership question
raised as a gap in prompt 14. Write 3–4 paragraphs covering:]

- [FILL: Clear statement of the ownership split: spec 16 owns the `IF-KILLSWITCH` trigger
  signal, its two scopes (WORKER_HALT and GLOBAL_FLATTEN), and the re-arm procedure. The
  trigger signal may be produced by: spec 16's gate pipeline (auto, on daily-loss breach),
  circuit breakers (auto, on escalation thresholds), or manual operator command (Paul).
  `agent/ops` does NOT decide to flatten — it responds to the `IF-KILLSWITCH` signal.]

- [FILL: `agent/ops` owns the GLOBAL_FLATTEN coordination fan-out: on receiving the
  `IF-KILLSWITCH` signal with scope=GLOBAL_FLATTEN, it enumerates all active workers (from
  the gate state store's `gate:position:<worker_id>` keys), calls the execution runtime
  interface (spec 14) for each worker to submit a market-close order, waits for fill
  confirmation (with timeout `HLQ_FLATTEN_TIMEOUT_S`, default 30s per worker), and emits
  a SESSION_END event for each worker. Define the error handling: if a worker's flatten order
  times out, `agent/ops` must alert Paul immediately with the specific worker identity and
  current position size — it may NOT leave the position unattended.]

- [FILL: Sequencing: GLOBAL_FLATTEN is fire-and-fan-out — all workers receive the flatten
  instruction in parallel (not sequentially), to minimize the time the system holds open
  positions during a risk event. The coordinator tracks completion per-worker and reports a
  summary event when all workers have confirmed flat (or timed out).]

- [FILL: Re-arm is always human-only. After `agent/ops` completes the coordination, it emits
  a FLATTEN_COMPLETE event and STOPS. It does not attempt to re-arm the kill switch. Paul
  must explicitly re-arm via the re-arm procedure defined in spec 16 §6.7. This prevents an
  agent from inadvertently re-enabling trading after a safety event.]

---

### 6.8 Human-in-the-loop touchpoints (always human-only)

[FILL: The minimal set of decisions that ALWAYS require Paul, regardless of gate results or
auto-band conditions. These are non-negotiable — no agent role, no matter how well the gates
pass, may take these actions autonomously. Produce a definitive list with rationale for each.]

[FILL: At minimum, this list must include the following — add rationale for each:]

1. **Capital increase:** [FILL: Any increase above the current `PILOT_CAPITAL_USD`. Rationale:
   this crosses the risk envelope boundary; the envelope itself must be changed, and envelope
   changes require human authority (D2/D7).]

2. **New symbol added to live trading:** [FILL: Deploying a strategy on a symbol that has never
   traded live in this system. Rationale: a new symbol implies unknown liquidity profile,
   unknown fee structure edge cases, and a new sub-account or wallet delegation may be needed.
   Researcher may backtest it; tuner may prepare a config; but live deployment always requires
   Paul.]

3. **New strategy type deployed to live:** [FILL: Moving a fundamentally different strategy
   class (not just a parameter change) into live trading. Rationale: a new strategy type may
   expose new risk dimensions not covered by the existing gate pipeline; Paul must review the
   IF-PROMOTION-GATE results and confirm gate coverage before going live.]

4. **Risk envelope changes:** [FILL: Any change to `MAX_DAILY_LOSS_PCT`, `MAX_LEVERAGE`,
   `MAX_TOTAL_CAPITAL_USD`, `MAX_POSITION_USD_PER_STRATEGY`, or `MAX_OPEN_STRATEGIES`. Rationale:
   these are the safety net; letting an agent widen them autonomously would allow an agent to
   bypass the very limits that constrain agent autonomy — a dangerous circularity.]

5. **Kill-switch re-arm:** [FILL: After any global kill-switch trip, Paul must explicitly re-arm
   the system. Rationale: a kill-switch trip is a safety event that must be acknowledged,
   root-caused, and cleared by a human before trading resumes. An agent re-arming would defeat
   the purpose of the kill switch.]

6. **API key rotation:** [FILL: Creation, rotation, or revocation of any Hyperliquid API wallet
   key or GCP Secret Manager secret. Rationale: spec 15 owns key management; key operations
   carry irreversible account-security implications and are always human-gated.]

7. **PR merge (any PR):** [FILL: No agent may merge a GitHub PR. Agents open PRs; Paul merges.
   Rationale: merging is the final approval gate for all code and config changes; it must
   remain in human hands to ensure the audit trail reflects human intent.]

8. **Sub-account creation or fund transfer:** [FILL: Creating a new sub-account or transferring
   funds between accounts. Rationale: irreversible capital movements with on-chain consequences;
   even a small transfer in the wrong direction cannot be automatically undone.]

---

### 6.9 Open questions / cross-prompt conflicts

The spec must list every decision that remains unresolved after applying the defaults from §5
above, and any apparent conflicts with other prompts' ownership domains. Flag with `@paul`.

[FILL: At minimum, address the following:]

- **`@paul OQ-22-A` — Agent lock key in gate state store:** This spec requires a new key
  pattern `gate:agent_lock:<worker_id>` in the gate state store. This key must be added to
  the gate state store schema table in spec 16 §6.9. Since spec 16 owns that schema, this
  is a cross-prompt addition request. Confirm with Paul whether spec 16 is amended or whether
  this key is managed separately. [FILL: Add a default resolution and a flag if it needs Paul.]

- **`@paul OQ-22-B` — `agent/ops` as GLOBAL_FLATTEN coordinator vs embedded in spec 14:**
  Prompt 14 (order execution) may have defined its own flatten invocation path. If spec 14
  already includes a coordinator for multi-worker flatten, `agent/ops` must not duplicate it.
  Review spec 14 for any flatten-coordination logic and confirm the boundary. [FILL: State
  the default resolution per OQ7, and flag if spec 14 contradicts it.]

- **`@paul OQ-22-C` — Invocation runtime for agent loops:** Agents are on-trigger (OQ1) via
  Pub/Sub and Cloud Scheduler. The compute substrate for running agent invocations (Cloud Run
  vs Vertex AI vs direct VM process) depends on spec 10's substrate decision. This spec does
  not presuppose a substrate; flag for resolution once spec 10 is written.]

- **`@paul OQ-22-D` — `IF-AGENT-ACTION` BQ table schema vs `IF-TELEMETRY-EVENT`:** The
  `hlq_agent_actions` BQ table is a new table (prefix `hlq_` per naming convention). Its
  EventType `AGENT_ACTION` must be added to the `IF-TELEMETRY-EVENT` contract (co-owned by
  specs 13 and 17). This requires a co-ordination step with spec 17's consuming agent. Flag
  for Paul's review at the Tier 4 conflict sweep.]

- **`@paul OQ-22-E` — Approval timeout for ongoing drawdown scenarios:** The 1-hour urgency=high
  timeout (OQ8) may be too long during a live drawdown event where a param change is needed.
  An alternative is a shorter emergency window (e.g. 15 minutes). [FILL: State the default
  resolution and flag if Paul wants to tighten it.]

- [FILL: Add any additional conflicts or unresolved questions found while filling the skeleton.]

---

## 7. Interface contracts you own

The consuming agent MUST append this row to the context pack §6 registry. It is registered
as **Status: Defined** once the spec is complete.

### `IF-AGENT-ACTION`

- **Owner prompt:** 22 (this spec)
- **Consumers:**
  - 16 (risk gates): reads `gate_check` field — the embedded `IF-GATE-DECISION` result —
    as the proof that the autonomy-band check was run before the action. Spec 16's
    autonomy-band enforcement function (§6.8 of that spec) is called by agents and the
    result embedded here.
  - 21 (param tuning): reads `action_type=PARAM_CHANGE` records from BQ `hlq_agent_actions`
    to track the retune loop history and avoid duplicate tuning.
  - 23 (agent skills): every skill implementation emits one `IF-AGENT-ACTION` envelope per
    skill invocation. Prompt 23 consumes this spec to understand the required fields.
  - 24 (evals): consumes `hlq_agent_actions` BQ table to evaluate agent decision quality
    (did the agent correctly identify when to escalate? did autonomy verdicts match outcomes?).
- **Summary:** Action envelope emitted before every agent action. Fields: `action_id` (UUID),
  `action_type` (enum), `agent_role` (`agent/<role>`), `target` (worker identity or resource),
  `justification` (string), `evidence` (typed dict), `gate_check` (`IF-GATE-DECISION`, required
  for write actions), `autonomy_verdict` (auto/needs_approval), `approval_pr_url` (URL or null),
  `urgency` (low/normal/high), `dry_run` (bool), `ts` (ISO-8601), `execution_ts` (ISO-8601 or
  null), `outcome` (string or null), `session_id` (string or null). Stored append-only in BQ
  `hlq_telemetry.hlq_agent_actions`. See §6.3 of spec 22 for the full schema.

> **Registry update instruction:** After completing the spec, open
> `trading-agent/docs/production/01-shared-context-pack.md`, find the `IF-AGENT-ACTION` row
> in §6, and change its `Status` from `TBD` to `Defined`. Fill the `Summary` column with
> the one-line description above. Do not edit any other rows.

---

## 8. Acceptance criteria

Paul considers the spec complete when ALL of the following are satisfied:

- [ ] §6.1 (overview) contains 3–4 paragraphs; the "execution is not an agent" point is made
      explicitly and the L1 locked decision is explained in plain language.
- [ ] §6.2 defines exactly four roles: `agent/ops`, `agent/tuner`, `agent/reviewer`,
      `agent/researcher`. Each role has: mission (one sentence), invocation model, allowed
      actions (numbered, exhaustive), forbidden actions (explicit list), skills/tools, and
      autonomy level. §6.2.5 explicitly states that execution is not an agent with ≥ 150 words.
- [ ] §6.3 defines `IF-AGENT-ACTION` with a complete field table: all 14 fields have type,
      required flag, and description with no `[FILL]` remaining. The `action_type` enum is
      fully defined (minimum 10 values). BQ storage and Cloud Logging binding are specified.
- [ ] §6.4 autonomy boundary matrix has ≥ 20 rows covering all lifecycle actions. Every cell
      is filled with either `Auto`, `Needs approval — opens PR`, `—` (not applicable), or
      `Always human-only`. The prose section identifies the three highest-risk rows with
      rationale referencing specific spec-16 params.
- [ ] §6.5 escalation workflow covers all three sub-sections: triggering, timeout, and approval
      mechanics. Each sub-section has numbered steps with no ambiguity about who does what.
- [ ] §6.6 covers all four failure modes (hallucinated actions, runaway loops, conflicting
      agents, stale context). Each mitigation names the enforcing component and a concrete
      mechanic (TTL, rate cap, lock, schema validation) — no vague prose.
- [ ] §6.7 (kill-switch coordination) covers all four required points: ownership split, ops
      agent fan-out procedure, parallel sequencing, and re-arm human-only constraint. The
      prompt-14 gap is explicitly resolved.
- [ ] §6.8 (human-only touchpoints) lists ≥ 8 items, each with a rationale that references
      a specific locked decision or spec-16 param.
- [ ] §6.9 lists ≥ 5 cross-prompt conflicts or open questions tagged `@paul`; none are
      silently resolved by overstepping ownership boundaries.
- [ ] §7 `IF-AGENT-ACTION` contract entry is present with all required fields filled and a
      non-empty Summary.
- [ ] No `[FILL]` placeholders remain anywhere in the output spec.
- [ ] No decisions outside this spec's ownership scope have been made (non-goals honored).
- [ ] The four agent roles named in §6.2 are the only entries in the `agent/<role>` namespace.
      Any future role addition requires a PR changing this spec first.
- [ ] The spec is self-consistent with the context pack (naming conventions, BQ table prefix,
      `HLQ_` env var prefix, `worker/<strategy>/<symbol>/<env>` identity format all match §5).

---

## 9. Handoff

**Downstream prompts that consume this spec:**

| Downstream prompt | What they need from spec 22 |
|-------------------|-----------------------------|
| 23 — Agent skills & plugins | The full role roster (§6.2) — each role's allowed-action list and skills references tell prompt 23 which skills to implement and for which role. The `IF-AGENT-ACTION` schema (§6.3) defines the envelope every skill invocation must emit. |
| 24 — Evaluations | The `IF-AGENT-ACTION` contract (§6.3) and the `hlq_agent_actions` BQ table — prompt 24 evaluates agent decision quality by querying this table. The autonomy boundary matrix (§6.4) provides the ground truth for what constitutes a correct vs incorrect autonomy verdict. |
| 16 — Risk gates (retrospective) | The `gate:agent_lock:<worker_id>` key pattern (§6.6.3) must be added to spec 16's gate state store schema table (§6.9 of that spec). This is a backward-compatible addition. |
| 17 — Observability (retrospective) | The new `AGENT_ACTION` EventType and `hlq_agent_actions` BQ table (§6.3) must be added to the `IF-TELEMETRY-EVENT` mapping in spec 17 §6.7. |

**One-paragraph summary to pass to downstream agents (23 and 24):**

> Spec 22 owns the agent org and the `IF-AGENT-ACTION` contract. Four agent roles exist:
> `agent/ops` (monitors health, restarts workers within conditions, coordinates GLOBAL_FLATTEN
> fan-out on spec-16 trigger), `agent/tuner` (runs retune loops, applies param changes within
> the auto-band autonomously, opens PRs for out-of-band changes), `agent/reviewer` (reviews
> PRs and configs, approves backtest→testnet promotions, blocks unsafe deploys — never merges),
> `agent/researcher` (simulation-only: backtests, scaling laws, strategy discovery — zero live
> system access). There is no `agent/executor` — execution is deterministic code (spec 14).
> All agents are on-trigger (Pub/Sub alert + cron schedule), not always-on. Every write action
> emits a `IF-AGENT-ACTION` envelope (action_id UUID, action_type enum, agent_role, target
> worker identity, justification, typed evidence, embedded `IF-GATE-DECISION` result,
> autonomy_verdict auto/needs_approval, approval_pr_url, urgency, dry_run flag, timestamps)
> stored append-only in BQ `hlq_telemetry.hlq_agent_actions`. Autonomy rule: auto iff all
> spec-16 gates pass AND action stays inside the risk envelope AND the role's allowed-action
> list includes the action. All capital movements, risk-envelope changes, kill-switch re-arms,
> PR merges, new-symbol and new-strategy-type live deployments are always human-only. Approval
> requests open a GitHub PR; Paul approves by merging; timeout is fail-closed (no action on
> expiry). Kill-switch coordinator gap (from prompt 14) is resolved: spec 16 owns the trigger
> signal; `agent/ops` owns the fan-out coordination to workers.
