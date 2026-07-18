# 00 — Orchestration Guide (Master Index)

> This is the control panel for the production prompt library. It tells **you (Paul)** which
> prompt to run when, what to feed each consuming agent, how outputs flow, and how conflicts
> are prevented. The prompts themselves live in `prompts/`. The shared source of truth is
> [`01-shared-context-pack.md`](01-shared-context-pack.md) — every agent reads it first.

---

## 1. What this library is

A set of **fine-grained prompts, each embedding a spec skeleton**. You hand a prompt to a
Claude agent (or a small group); it produces one production spec by filling the skeleton.
Specs land in `trading-agent/docs/production/specs/<nn>-<name>.md` (create `specs/` when the
first spec is written). The prompts derisk **every stage of the trading lifecycle**
independently, so the whole system is maintainable by one person.

**Deliverable of the *implementation* phase** (after specs exist): actual GCP infra, runtime,
gates, dashboards, CI/CD, and agent operations. The specs are the contract for that build.

---

## 2. The dependency DAG (run tiers in order)

Draft a tier fully before starting the next — later prompts consume earlier specs.

```
TIER 1 — FOUNDATION (define the skeleton everything hangs on)
  10 system-architecture ──────────┐   (owns component boundaries, compute substrate)
  15 key-management-security ───────┤
                                    ▼
TIER 2 — RUNTIME (the trading core)
  11 gcp-provisioning-iac
  12 strategy-runtime-framework
  13 market-data-ingestion
  14 order-execution-layer
  16 risk-gates-killswitch
                                    ▼
TIER 3 — OPERATE & OBSERVE
  17 observability-monitoring
  18 dashboards-performance
  19 cicd-release
  20 verification-validation
                                    ▼
TIER 4 — OPTIMIZE & AUTOMATE
  21 param-tuning-strategy-monitoring
  22 agent-roles-responsibilities
  23 agent-skills-plugins
  24 evaluations
```

**Within a tier, prompts can run in parallel** — they touch disjoint ownership domains
(see context pack §8). Cross-tier edges are the only hard ordering.

### Precise consumption edges (what feeds what)

| Prompt | Consumes specs from | Produces (key contracts, see registry §6) |
|--------|--------------------|-------------------------------------------|
| 10 | — (context pack only) | component map, substrate decision, `IF-DEPLOY-ARTIFACT` seed |
| 15 | 10 | `IF-SECRET-REF` |
| 11 | 10, 15 | resource inventory, Terraform module map |
| 12 | 10 | `IF-STRATEGY-API`, `IF-SIGNAL-SCHEMA` |
| 13 | 10, 12 | `IF-MARKETDATA-EVENT`, `IF-TELEMETRY-EVENT` |
| 14 | 10, 12, 15 | `IF-ORDER-REQUEST` |
| 16 | 12, 14 | `IF-GATE-DECISION`, `IF-KILLSWITCH` |
| 17 | 10–16 | `IF-METRIC-NAME`, `IF-TELEMETRY-EVENT` (shared w/13) |
| 18 | 17 | dashboard specs |
| 19 | 10, 11 | `IF-DEPLOY-ARTIFACT` (final) |
| 20 | 12, 16, 19 | `IF-PROMOTION-GATE` |
| 21 | 16, 17, 20 | retune loop spec |
| 22 | 16, 17, 20, 21 | `IF-AGENT-ACTION`, agent org |
| 23 | 22 | skills/loops catalog |
| 24 | 20, 21, 22 | `IF-EVAL-RESULT` |

---

## 3. How to run a single prompt (operating procedure)

For each prompt file, spawn a fresh agent (or subagent) with this framing:

```
You are authoring a production spec for the Hyperliquid trading system.
1. Read trading-agent/docs/production/01-shared-context-pack.md IN FULL.
2. Read the upstream specs listed in this prompt's "Required reading".
3. Follow the prompt below. Fill the embedded spec skeleton completely.
4. Register any interface contracts you own in the context pack §6 (append only).
5. Write the result to trading-agent/docs/production/specs/<nn>-<name>.md.
6. In your final message, list: contracts you registered, open cross-prompt
   conflicts for @paul, and which downstream prompts should run next.

<PASTE THE PROMPT FILE CONTENTS HERE>
```

**Feeding info:** you only ever need to give an agent (a) the context pack path and (b) the
upstream spec paths named in its "Required reading". Everything else is self-contained in the
prompt. This keeps context small and disclosure minimal.

**Parallelism:** to run a whole tier at once, launch one agent per prompt in a single batch.
They won't collide because ownership domains are disjoint (context pack §8) and the contract
registry is append-only.

---

## 4. Conflict-avoidance mechanism (read before parallelizing)

1. **Ownership map (context pack §8):** each domain has exactly one owning prompt. Non-owners
   must not decide it — they reference the owner's contract by name.
2. **Append-only Interface Contract Registry (§6):** an agent may add a contract it owns; it
   may not rewrite another's. Disagreements go to the spec's "Open Questions / Cross-Prompt
   Conflicts" section flagged `@paul`, not into silent edits.
3. **Naming conventions (§5):** all resource/table/env/metric names follow one scheme, so two
   specs can't accidentally name the same thing differently or different things the same.
4. **Locked decisions (§2):** shared assumptions (substrate-is-a-comparison, risk envelope,
   Secret Manager, no GKE) are fixed once, referenced everywhere.
5. **Review pass:** after each tier, do a conflict sweep — diff the registry, confirm no
   two specs claim the same contract, resolve `@paul` flags before starting the next tier.

---

## 5. Uniform prompt structure (every file in `prompts/`)

Each prompt has these 9 sections so agents know exactly what to do:

1. **Role & mission** — who the agent is, the one spec it produces.
2. **Required reading** — context pack + named upstream specs (its DAG inputs).
3. **Locked decisions** — constraints it must honor (subset of context pack §2 + local).
4. **Scope & non-goals** — its ownership boundary; what it must NOT decide (defers to owner).
5. **Open questions & defaults** — decisions to make, each with a sensible default so the
   agent never blocks; anything truly needing Paul is flagged, not guessed silently.
6. **Spec skeleton to fill** — the exact headings/tables the output spec must contain.
7. **Interface contracts you own** — which registry rows to define, with required fields.
8. **Acceptance criteria** — definition of done; how Paul verifies the spec is complete.
9. **Handoff** — which downstream prompts consume this, and the one-paragraph summary to
   pass them.

---

## 6. Suggested execution cadence for Paul

- **Session 1:** run Tier 1 (10, 15). Review substrate decision + secret model. Resolve flags.
- **Session 2:** run Tier 2 (11–16) in parallel. Conflict sweep on the registry.
- **Session 3:** run Tier 3 (17–20). Confirm observability covers every lifecycle stage.
- **Session 4:** run Tier 4 (21–24). Confirm the autonomy loop closes: monitor → eval →
  retune-within-limits → verify → deploy, all gated.
- **Ongoing:** specs become the backlog. Implementation prompts (a future library) reference
  them. Agents operate the running system via the skills catalog (prompt 23).

---

## 7. Prompt index

| # | File | Tier | Owns |
|---|------|------|------|
| 10 | `prompts/10-system-architecture.md` | 1 | Architecture, compute substrate |
| 11 | `prompts/11-gcp-provisioning-iac.md` | 2 | GCP resources, Terraform, cost |
| 12 | `prompts/12-strategy-runtime-framework.md` | 2 | Strategy interface, workers, allocation |
| 13 | `prompts/13-market-data-ingestion.md` | 2 | Market data + telemetry ingest |
| 14 | `prompts/14-order-execution-layer.md` | 2 | Execution, idempotency, reconciliation |
| 15 | `prompts/15-key-management-security.md` | 1 | Secrets, wallets, IAM |
| 16 | `prompts/16-risk-gates-killswitch.md` | 2 | Gates, limits, kill switch |
| 17 | `prompts/17-observability-monitoring.md` | 3 | Metrics, logs, traces, alerts |
| 18 | `prompts/18-dashboards-performance.md` | 3 | Dashboards, P&L reporting |
| 19 | `prompts/19-cicd-release.md` | 3 | CI/CD, release, rollback |
| 20 | `prompts/20-verification-validation.md` | 3 | Promotion gates, validation |
| 21 | `prompts/21-param-tuning-strategy-monitoring.md` | 4 | Retune loop, strategy health |
| 22 | `prompts/22-agent-roles-responsibilities.md` | 4 | Agent org, autonomy |
| 23 | `prompts/23-agent-skills-plugins.md` | 4 | Skills, loops, plugins |
| 24 | `prompts/24-evaluations.md` | 4 | Agent + strategy evals |

---

## 8. Cross-Prompt Conflict Register (resolve at the tier-boundary sweeps)

The prompt-authoring agents surfaced these cross-boundary items. They are NOT blockers to
running the prompts — they are things to reconcile when a downstream consumer agent writes
the actual spec. Grouped by theme. Owner prompt shown in **bold**.

### 8.1 The substrate keystone (resolve prompt 10 FIRST)
Prompt **10**'s compute-substrate decision (Cloud Run always-on vs CE MIG vs Cloud Run Jobs)
is the top dependency. These specs have substrate-dependent details that can only be
finalized after 10 lands: 11 (what to provision), 12 (process-per-worker vs shared async
loop), 13 (per-worker WS requires `min-instances≥1`), 21 (scheduler = Cloud Run Jobs vs
cron-in-worker), 22 (where agents run). **Action:** write & approve spec 10 before Tier 2.

### 8.2 `IF-TELEMETRY-EVENT` expansion (single reconciliation pass, co-owners 13 + 17)
Multiple downstream prompts need NEW event types / tables / labels that don't exist yet:
- `param_version` label + `PARAM_UPDATE`, `HEALTH_SCORE`, `RETUNE_PROPOSAL`, `SHADOW_SCORECARD` (prompt 21)
- `AGENT_ACTION` EventType + `hlq_agent_actions` BQ table (prompts 22, 24)
- `hlq_backtest_results` table (prompts 18, 21) and `hlq_eval_results` table (prompt 24)
- `trades` table migration must add `trade_id`, MFE/MAE, **and** `tp_pct`/`sl_pct` (prompts 13, 17, 18)
**Action:** at the Session-3 sweep, 13 + 17 jointly reconcile the full telemetry schema before
Tier 4 consumers depend on it.

### 8.3 Gate state store schema additions (owner prompt 16)
- `gate:agent_lock:<worker_id>` — single-writer lock per worker (needed by prompt 22)
- `eval:agent_lock:<agent_role>` — autonomy lock set by failing agent evals (needed by prompt 24)
**Action:** 16's consumer adds both keys (backward-compatible) to §6.9 of its spec.

### 8.4 Contract field alignment (verify at Tier-2 and Tier-4 sweeps)
- `IF-SIGNAL-SCHEMA` (**12**) must include `expected_edge_pct` — prompt 16's fee-viability gate
  (G7) needs it; else G7 fails closed.
- `IF-STRATEGY-API` (**12**) must expose `on_param_update(new_config)` — prompt 21's hot-reload
  needs it.
- `idempotency_key` shape: **12** seeds it on the Signal, **14** owns execution dedup — confirm one format.
- `IF-AGENT-ACTION` (**22**) fields vs the assumptions in prompt 23 — align 23 to 22's final schema.
- `IF-GATE-DECISION` gate IDs (**16**) vs the placeholder IDs in prompt 23 — replace with final IDs.
- Kill-switch coordinator ownership (flagged by 14): **RESOLVED** — 16 owns the trigger signal
  `IF-KILLSWITCH`; `agent/ops` (prompt 22) owns the GLOBAL_FLATTEN fan-out coordinator. 14's
  worker exposes `flatten_all()`; it does NOT own cross-worker coordination.
- Daily-loss equity base: **16** uses session-start `PILOT_CAPITAL_USD`; confirm **12**'s capital
  allocation uses the same reference.
- `consumed_by_cicd` on the append-only `IF-PROMOTION-GATE` (**20**): use a separate consumption-log
  record, don't mutate the append-only gate object.

### 8.5 Infra hooks other prompts assume from 11
- Enable **GCP Billing export to BQ** (prompt 18 cost panels).
- Provision a **canary mainnet sub-account** + keys (prompts 19, 15).
- Confirm whether **Hyperliquid needs a static egress IP allowlisted** (prompts 11, 14).
- `IF-SECRET-REF` naming from **15** is binding input to **11** — 11 can't populate Secret
  Manager rows until 15 enumerates per-worker secrets.

### 8.6 Skill/CI wiring
- CI step to generate `skill-manifest.yaml` from `SKILL.md` front-matter (prompt 23) must be
  picked up by prompt **19**.
- `analyze-mfe` skill must be registered in prompt 23's catalog (prompt 18 daily report uses it).
- Joint review of **19 + 20** (backtest-regression tolerances live in 20's `IF-PROMOTION-GATE`,
  consumed by 19's CI gate).

---

## 9. Decisions only Paul can make (`@paul` — settle before implementation)

These are genuine choices the agents deliberately did NOT guess. Defaults are in the specs;
override here if you disagree.

| ID | Decision | Spec default | Owning prompt |
|----|----------|--------------|---------------|
| P-1 | Compute substrate (the keystone) | decided via matrix, awaits your pick | 10 |
| P-2 | Single GCP project (namespaced envs) vs project-per-env | single project, pilot | 10/11 |
| P-3 | Deprecate legacy `MAINNET_WALLET_ADDRESS`/`MAINNET_ACCOUNT_ADDRESS` env vars now, or keep for local-dev parity | keep for local `.env` | 15/14 |
| P-4 | On rollback, auto-flatten open positions or leave them | leave open, reconcile | 19 |
| P-5 | Stage-2→3 (testnet→mainnet forward-observe) human gate — as conservative as specced, or more agent-autonomous per D2 | human gate | 20 |
| P-6 | Canary capital: absolute $50 floor vs % of `PILOT_CAPITAL_USD` | $50 floor | 20/19 |
| P-7 | Approval timeout during live drawdown (spec says 1h; agents suggest tightening to 15m) | 1h | 22 |
| P-8 | `direction_filter` autonomous carve-out in bull regimes vs always human-gated | human-gated | 21 |
| P-9 | Hard monthly GCP budget cap | ~$75/mo proposed | 11 |
| P-10 | Dataset rename `trading_telemetry` → `hlq_telemetry` timing (breaking, needs bots stopped) | deferred, runbook provided | 13 |
```
