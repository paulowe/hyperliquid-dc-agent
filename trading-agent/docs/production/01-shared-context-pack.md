# 01 — Shared Context Pack (Single Source of Truth)

> **READ THIS FIRST.** Every agent that consumes a prompt in `prompts/` MUST read this
> file before doing anything else. It holds the locked decisions, naming conventions,
> the Interface Contract Registry, and the risk envelope. When two prompts appear to
> disagree, **this file wins**. If this file is silent on something, the owning prompt
> (see the ownership map) decides — and records the decision back here.

---

## 0. How to use this pack

- **Locked decisions (§2)** are non-negotiable unless the human (Paul) changes them here.
- **Interface Contract Registry (§6)** is *append-only*. You may ADD a contract you own.
  You may NOT edit a contract owned by another prompt — instead, raise it in your spec's
  "Open Questions / Cross-Prompt Conflicts" section and flag `@paul`.
- **Naming conventions (§5)** are mandatory for all resource names, env vars, table names,
  and code identifiers so specs compose without collisions.
- Convert every relative date to an absolute date. Today's baseline is **2026-07-18**.

---

## 1. Mission & north star

Productionize a **strategy-agnostic, multi-strategy Hyperliquid trading system** that a
single primary engineer (Paul) operates end-to-end, with Claude agents executing loops,
skills, and plugins to help run it. The system must:

1. Run **multiple strategies across multiple trading pairs concurrently** (e.g. several
   `dc_adaptive` instances on different symbols) behind a common strategy interface.
2. Be **cheap and efficient on GCP managed services** (explicitly **NO GKE**).
3. Let agents act **autonomously within hard risk limits**, human-gated only when they
   would exceed those limits.
4. **Derisk every step of the trading lifecycle**: data → signal → gate → execute →
   reconcile → monitor → evaluate → retune, each independently observable and reversible.
5. Be **maintainable by one person** — boring, well-documented, low-ops.

The deliverable of THIS project is a **prompt library with embedded spec skeletons**, not
the production system itself. Downstream agents consume these prompts to write the actual
specs; a later phase implements from the specs.

---

## 2. Locked decisions (from Paul, do not relitigate)

| # | Decision | Rationale / notes |
|---|----------|-------------------|
| D1 | **Deliverable = prompts with embedded spec skeletons** | Each prompt reusable + controllable by Paul; downstream agents fill skeletons. |
| D2 | **Agents autonomous within hard risk limits**; money-moving actions outside limits are human-gated | Gates (prompt 16) enforce the envelope. |
| D3 | **Greenfield production redesign**, strategy code treated as foundation to map in | Design the ideal system, then map existing modules onto it. |
| D4 | **Strategy-agnostic framework, multi-strategy + multi-pair concurrent** | Common interface; N strategy×symbol workers run at once. |
| D5 | **GCP managed services, NO GKE**; cost + reliability + management-effort optimized | Compute substrate to be chosen via comparison (prompt 10). |
| D6 | **Compute substrate is an open comparison** — Cloud Run (always-on) vs Compute Engine MIG vs Cloud Run Jobs — decided in prompt 10 with a cost/latency/reliability/ops decision matrix | Bots need long-lived WebSockets; serverless-cold-start is disqualifying unless mitigated. |
| D7 | **Risk envelope = small pilot: $100–$1,000 total capital, ≤~2%/day max loss** | Tight absolute-drawdown kill switch. Values live in §4, configurable. |
| D8 | **Keys: GCP Secret Manager + Hyperliquid API wallets per strategy/sub-account** | Master key never touches runtime; delegated signing. Rotation runbook required. |
| D9 | **Repo layout: `trading-agent/docs/production/` tree**, on branch `docs/production` | Prompts in `prompts/`, generated specs land in `specs/` (created later). |
| D10 | **Platform: GCP project `derivatives-417104`, region `us-central1`** | Do NOT hardcode in code; discover at runtime. Stated here for spec context only. |
| D11 | **Execution venue: Hyperliquid (mainnet), testnet for validation** | Mainnet + testnet endpoints in §7. |
| D12 | **Repo host: GitHub; CI/CD on GCP (Cloud Build) and/or GitHub Actions** | Chosen in prompt 19. |

---

## 3. Trading lifecycle (the spine every prompt maps to)

```
        ┌────────────┐   ┌────────────┐   ┌───────────┐   ┌───────────┐
DATA →  │ 13 Ingest  │ → │ 12 Strategy│ → │ 16 Risk   │ → │ 14 Execute│ → RECONCILE
        │  (WS/candle│   │  signal    │   │  gates +  │   │  on HL    │
        │   /tick)   │   │  (agnostic)│   │  killswitch│  │           │
        └────────────┘   └────────────┘   └───────────┘   └───────────┘
              │                │                │                │
              └────────────────┴──── 17 Observability / 18 Dashboards ────┘
                                       │
                        20 Verification  ·  21 Param tuning  ·  24 Evals
              Cross-cutting: 10 Arch · 11 IaC · 15 Keys · 19 CI/CD · 22/23 Agents
```

Each lifecycle stage must be **independently observable, testable, and reversible**.

---

## 4. Risk envelope (defaults — configurable, referenced by prompts 12/14/16/21/22)

These are the canonical parameter names. Prompt 16 owns the gate semantics; everyone else
consumes them by name.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `MAX_TOTAL_CAPITAL_USD` | 1000 | Ceiling on deployed capital across all strategies. |
| `PILOT_CAPITAL_USD` | 100–1000 | Current pilot working capital. |
| `MAX_DAILY_LOSS_PCT` | 0.02 | Hard daily loss kill-switch threshold (of deployed capital). |
| `MAX_DAILY_LOSS_USD` | derived | `MAX_DAILY_LOSS_PCT × deployed capital`. |
| `MAX_POSITION_USD_PER_STRATEGY` | TBD (prompt 16) | Cap per strategy×symbol worker. |
| `MAX_OPEN_STRATEGIES` | TBD | Concurrency cap (cost + risk). |
| `MAX_LEVERAGE` | TBD (low, e.g. 1–2x) | Per-worker leverage ceiling. |
| `AUTONOMY_BAND` | see D2 | Agents act freely inside all above; breach ⇒ human gate. |
| `KILL_SWITCH_SCOPE` | per-worker + global | Both a single-worker halt and a global flatten-all exist. |

**Autonomy rule (canonical):** an agent may change params, restart a worker, or place
orders **iff** every gate in prompt 16 passes AND the action keeps the system inside this
envelope. Otherwise it must open a PR / raise an approval request and stop.

---

## 5. Naming conventions (MANDATORY — prevents cross-spec collisions)

- **GCP resources:** `hlq-<env>-<component>[-<qualifier>]`, env ∈ `{dev,stage,prod}`.
  e.g. `hlq-prod-strategy-worker`, `hlq-prod-telemetry-bq`.
- **Strategy worker identity:** `worker/<strategy>/<symbol>/<env>` e.g. `worker/dc_adaptive/HYPE/prod`.
- **Secrets (Secret Manager):** `hlq-<env>-<purpose>` e.g. `hlq-prod-apiwallet-dc_adaptive-HYPE`.
- **BQ:** dataset `hlq_telemetry` (existing: keep), tables lower_snake: `ticks, dc_events,
  signals, trades, fills, sessions, account_snapshots`. New tables prefix `hlq_`.
- **Env vars:** `HLQ_` prefix for new production vars; keep existing
  `HYPERLIQUID_*`, `MAINNET_ACCOUNT_ADDRESS`, `GCP_PROJECT_ID`, `TELEMETRY_*` as-is.
- **Terraform:** module per component, `terraform/modules/<component>`, state per env.
- **Metrics (Cloud Monitoring):** `custom.googleapis.com/hlq/<domain>/<metric>`
  e.g. `hlq/trading/net_pnl_usd`, `hlq/worker/ws_reconnects`.
- **Agent roles:** `agent/<role>` e.g. `agent/ops`, `agent/tuner`, `agent/reviewer` (prompt 22 owns the list).
- **Skills:** kebab-case, existing ones kept (`backtest`, `review-trades`, `monitor-ops`, …).

---

## 6. Interface Contract Registry (APPEND-ONLY)

> A "contract" is a boundary two components share: a data schema, an API signature, an
> env-var name, a topic/queue name, a file format, or an event type. Registering it here
> is how parallel prompts avoid conflicts. **Owner prompt defines it; consumers reference
> it by name.** Add rows; never edit another owner's row without flagging `@paul`.

| Contract ID | Owner prompt | Consumers | Status | Summary (fill in your spec) |
|-------------|--------------|-----------|--------|------------------------------|
| `IF-STRATEGY-API` | 12 | 13,14,16,20,21 | TBD | Strategy interface: inputs (market snapshot), output (Signal). |
| `IF-SIGNAL-SCHEMA` | 12 | 14,16,17 | TBD | Signal object fields (symbol, side, size, intent, meta). |
| `IF-MARKETDATA-EVENT` | 13 | 12,17 | TBD | Normalized tick/candle/DC event schema. |
| `IF-ORDER-REQUEST` | 14 | 12,16 | TBD | Order request/response + idempotency key. |
| `IF-GATE-DECISION` | 16 | 12,14,22 | TBD | Gate verdict object (pass/deny + reason + which limit). |
| `IF-KILLSWITCH` | 16 | 14,22,17 | TBD | Kill-switch signal channel + scopes. |
| `IF-SECRET-REF` | 15 | 11,12,14 | TBD | Secret naming + access pattern (workload identity). |
| `IF-TELEMETRY-EVENT` | 13/17 | all | TBD | Existing NDJSON telemetry event types → BQ tables. |
| `IF-METRIC-NAME` | 17 | 18,21,22 | TBD | Cloud Monitoring metric namespace + labels. |
| `IF-DEPLOY-ARTIFACT` | 19 | 10,11,22 | TBD | Container image tag scheme + release metadata. |
| `IF-PROMOTION-GATE` | 20 | 19,21,24 | TBD | Backtest→testnet→live promotion criteria object. |
| `IF-AGENT-ACTION` | 22 | 16,21,23,24 | TBD | Action envelope an agent emits (type, target, justification, autonomy check). |
| `IF-EVAL-RESULT` | 24 | 21,22 | TBD | Eval scorecard schema. |
| `IF-RESOURCE-INVENTORY` | 11 | 10,19 | TBD | GCP resource inventory (added by prompt 11). |
| `IF-TF-MODULE-MAP` | 11 | 19 | TBD | Terraform module/env layout (added by prompt 11). |
| `IF-SKILL-MANIFEST` | 23 | 22,24 | TBD | Generated skill manifest (front-matter → YAML) (added by prompt 23). |

> **New-contract note:** the three rows above were introduced by authoring agents beyond the
> original seed set. `IF-DEPLOY-ARTIFACT` is jointly owned: **10 seeds** the tag scheme,
> **19 finalizes** it. `IF-TELEMETRY-EVENT` is co-owned **13 (production side) + 17 (metric/log
> binding side)** and must be expanded jointly (see orchestration guide §8.2).

---

## 7. Environment & platform facts (for spec grounding — do NOT hardcode in code)

- **GCP project:** `derivatives-417104`, region `us-central1`. Discover at runtime via
  `gcloud config get-value project` / `.../compute/region`.
- **Existing telemetry:** GCS bucket via `TELEMETRY_GCS_BUCKET`, BQ dataset `TELEMETRY_BQ_DATASET`,
  local fallback `~/.cache/hyperliquid-telemetry/`. 7 BQ tables (see §5).
- **Hyperliquid endpoints:** mainnet `https://api.hyperliquid.xyz`; testnet
  `https://api.hyperliquid-testnet.xyz`; WS `wss://api.hyperliquid-testnet.xyz/ws` (testnet).
- **Wallet model:** API wallet (delegated signer) ≠ main/account wallet (holds funds).
  Fills are recorded on the **main/account wallet**. Query resolution MUST be
  `vault_address or account_address or wallet.address`. `MAINNET_ACCOUNT_ADDRESS` takes
  priority for fill queries. Sub-accounts used for isolation (e.g. Archon, Ethereum0422).
- **Fees:** round-trip taker ≈ 0.07% (0.035%/side). Fee impact is the #1 profitability killer.
- **Runtime today:** bots + Claude Code run on Vertex AI VMs; native GCS/BQ via ADC.
- **Python 3.11**, UV workspace monorepo. Package: `hyperliquid-trading-bot`.
- **Existing modules to map in (D3):** `strategies/{dc_adaptive,dc_trend_adaptive,dc_vol_adaptive,archon}`,
  `backtesting/`, `trade_review/`, `scaling_laws/`, `telemetry/`, `forward_observer/`, `exit_tuner/`.

---

## 8. Ownership map (who decides what — enforce non-goals)

| Domain | Owning prompt | Others must NOT decide it |
|--------|---------------|---------------------------|
| Component boundaries, compute substrate | 10 | — |
| GCP resources / Terraform / cost model | 11 | — |
| Strategy interface, capital allocation, worker model | 12 | — |
| Market-data schemas & ingestion | 13 | — |
| Order execution, idempotency, reconciliation | 14 | — |
| Secrets, wallets, IAM, rotation | 15 | — |
| Risk gates, limits, kill switch | 16 | limits referenced by name only |
| Metrics/logs/traces/SLOs/alerts | 17 | — |
| Dashboards & perf reporting | 18 | — |
| CI/CD, release, rollback | 19 | — |
| Verification/promotion gates | 20 | — |
| Param tuning & strategy health | 21 | — |
| Agent roles & autonomy boundaries | 22 | autonomy envelope from §4/16 |
| Agent skills/loops/plugins | 23 | — |
| Evaluations (agent + strategy) | 24 | — |

---

## 9. Glossary (shared vocabulary)

- **DC / Directional Change**: threshold-based event detection; **overshoot (OS)** is the
  move past the DC point. Core to the strategies. See `scaling_laws/`, `dc_adaptive/`.
- **Worker**: one running `strategy×symbol×env` process/instance.
- **Gate**: a pre-action check (pre-trade, pre-deploy, pre-retune) that returns pass/deny.
- **Kill switch**: forced halt; per-worker (stop one) or global (flatten all + freeze).
- **Promotion**: moving a strategy config from backtest → testnet → live pilot.
- **Autonomy band**: the risk envelope inside which agents act without human approval.
- **Reconciliation**: comparing intended vs actual on-exchange state; source of truth = HL.
```
