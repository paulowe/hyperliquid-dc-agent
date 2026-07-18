# RUNBOOK — How to run the production prompt library

This is the one-page operator guide for turning the prompts in `prompts/` into real specs
under `specs/`. Full detail lives in [`00-orchestration-guide.md`](00-orchestration-guide.md);
this is the fast path.

---

## The only thing you type: the wrapper

Open a **fresh Claude Code session** (fresh context per prompt keeps each spec focused and
cheap), then paste the wrapper below. Replace `{{NN}}` and `{{name}}` with the target prompt
(e.g. `10` / `system-architecture`). Nothing else needs pre-writing — everything the agent
needs is inside the two files it reads.

```
You are authoring a production spec for the Hyperliquid trading system.
1. Read trading-agent/docs/production/01-shared-context-pack.md IN FULL.
2. Read trading-agent/docs/production/prompts/{{NN}}-{{name}}.md IN FULL.
3. Also read every upstream spec named in that prompt's "Required reading" section
   (they live in trading-agent/docs/production/specs/). If one does not exist yet,
   STOP and tell me which prerequisite is missing.
4. Follow the prompt exactly. Fill its embedded spec skeleton completely — every section,
   every table. Do not leave skeleton placeholders unfilled.
5. Write the result to trading-agent/docs/production/specs/{{NN}}-{{name}}.md
6. Append any interface contracts you own to the context pack §6 registry (APPEND-ONLY —
   add rows, never edit another owner's row).
7. In your final message list: (a) contracts you registered, (b) open @paul conflicts,
   (c) which downstream prompts are now unblocked.
```

**Tip:** you can also just say to Claude — *"Author the spec for prompt {{NN}} following
trading-agent/docs/production/RUNBOOK.md"* — and it will apply the wrapper itself.

---

## Run order (the only hard rule: tiers go in sequence)

| Session | Run these prompts | Notes |
|---------|-------------------|-------|
| **1 — Foundation** | `10-system-architecture`, `15-key-management-security` | **Run 10 FIRST** — it's the keystone (picks the compute substrate). Approve its decision matrix before Tier 2. |
| **2 — Runtime** | `11`, `12`, `13`, `14`, `16` | Can run in parallel (separate sessions). Then do the conflict sweep. |
| **3 — Operate** | `17`, `18`, `19`, `20` | Parallel OK. Reconcile `IF-TELEMETRY-EVENT` (13+17) here. |
| **4 — Optimize** | `21`, `22`, `23`, `24` | Parallel OK. |

Within a tier, prompts touch disjoint domains (context pack §8), so parallel sessions won't
collide. Across tiers, later prompts consume earlier specs — don't skip ahead.

---

## After each tier: the conflict sweep (5 min)

1. Open context pack §6 (Interface Contract Registry) — confirm no two specs claim the same
   contract, and statuses moved from `TBD` → defined for that tier's owners.
2. Open orchestration guide §8 (Cross-Prompt Conflict Register) — resolve any items whose
   owning prompts you just ran.
3. Resolve any `@paul` flags the agents raised (they're listed in each agent's final message
   and in guide §9). Accept the spec default or override.
4. Only then start the next tier.

---

## First-time setup

The `specs/` folder doesn't exist yet — the first agent (prompt 10) creates it when it writes
`specs/10-system-architecture.md`. No action needed from you.

---

## Decisions you may want to settle first (optional)

Orchestration guide §9 lists 10 decisions (P-1…P-10) the agents deliberately left to you.
Every one has a working default already in the specs — you can accept all and proceed. The
only high-impact one is **P-1, the compute substrate**, and prompt 10 hands you a
recommendation for it. Everything else can be revisited later without rework.

---

## Quick reference: what each prompt produces

| # | Spec it produces | Owns (key contracts) |
|---|------------------|----------------------|
| 10 | System architecture + compute-substrate decision | `IF-DEPLOY-ARTIFACT` (seed) |
| 11 | GCP resources + Terraform + cost model | `IF-RESOURCE-INVENTORY`, `IF-TF-MODULE-MAP` |
| 12 | Strategy-agnostic runtime framework | `IF-STRATEGY-API`, `IF-SIGNAL-SCHEMA` |
| 13 | Market-data ingestion + telemetry | `IF-MARKETDATA-EVENT`, `IF-TELEMETRY-EVENT` (co) |
| 14 | Order execution + reconciliation | `IF-ORDER-REQUEST` |
| 15 | Keys, wallets, IAM, rotation | `IF-SECRET-REF` |
| 16 | Risk gates + kill switch | `IF-GATE-DECISION`, `IF-KILLSWITCH` |
| 17 | Observability + alerting | `IF-METRIC-NAME`, `IF-TELEMETRY-EVENT` (co) |
| 18 | Dashboards + performance reporting | — |
| 19 | CI/CD + release | `IF-DEPLOY-ARTIFACT` (final) |
| 20 | Verification + promotion gates | `IF-PROMOTION-GATE` |
| 21 | Param tuning + strategy health | — |
| 22 | Agent roles + autonomy | `IF-AGENT-ACTION` |
| 23 | Skills + loops + plugins | `IF-SKILL-MANIFEST` |
| 24 | Evaluations (agent + strategy) | `IF-EVAL-RESULT` |
