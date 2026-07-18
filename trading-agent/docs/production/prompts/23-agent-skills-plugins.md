# Prompt 23 — Agent Skills, Loops & Plugins

> **Tier 4 — Optimize & Automate.** You are authoring one production spec for the
> Hyperliquid trading system. Follow every instruction in this file precisely. The spec you
> produce lands in `trading-agent/docs/production/specs/23-agent-skills-plugins.md`.
> Before doing anything else, read `trading-agent/docs/production/01-shared-context-pack.md`
> IN FULL. That file wins every disagreement.

---

## 1. Role & mission

You are the **Agent Skills & Automation architect** for the Hyperliquid production trading
system. Your single deliverable is a complete spec that answers: "exactly which skills exist,
how are they authored, which loops run on what cadence, how do plugins expose external tools
to agents, and how are all of these wired so that autonomous agent action is safe, auditable,
and bounded by the gates in prompt 16?"

This spec is the **operator manual for the agent layer**. It does not define what agents *are*
(prompt 22 owns roles, autonomy bands, and `IF-AGENT-ACTION`) — it defines the **toolkit
those agents reach for**: every skill, every recurring loop, every plugin/MCP, and every
composability pattern.

The spec must be complete enough that a new agent joining the system can look up any operation
it needs to perform, find the right skill, understand the gate it must pass before acting, and
know exactly what the skill emits and what side effects to expect.

---

## 2. Required reading

Read these **in full** before writing a single line of spec:

1. `trading-agent/docs/production/01-shared-context-pack.md` — ALL of it. Especially:
   - §2 locked decisions — D2 (autonomy band), D7 (risk envelope), D8 (secrets), D11
     (Hyperliquid mainnet/testnet).
   - §4 risk envelope parameters — autonomy rule (canonical).
   - §5 naming conventions — skills are kebab-case; existing names are kept exactly.
   - §6 Interface Contract Registry — you consume `IF-AGENT-ACTION` (prompt 22),
     `IF-GATE-DECISION` (prompt 16), `IF-PROMOTION-GATE` (prompt 20), `IF-METRIC-NAME`
     (prompt 17). You register `IF-SKILL-MANIFEST` (owned by this prompt, §7).
   - §8 ownership map — your boundary is skills/loops/plugins; roles are prompt 22's.

2. Upstream spec `specs/22-agent-roles-responsibilities.md` when it exists. Read it for:
   - The agent role roster (`agent/ops`, `agent/tuner`, `agent/reviewer` and any others
     prompt 22 defines).
   - The `IF-AGENT-ACTION` envelope: `{type, target, justification, autonomy_check}`.
   - Which roles are allowed to emit which action types.
   - The "double-key" or quorum rule (if any) for high-impact actions.
   If the spec does not yet exist, use the defaults in §5 below.

3. Upstream spec `specs/16-risk-gates-killswitch.md` when it exists. Read it for:
   - `IF-GATE-DECISION` schema.
   - Which gate IDs exist and what each blocks.
   - The kill-switch signal channel and scopes (`IF-KILLSWITCH`).
   If spec does not yet exist, use context pack §4 autonomy rule as fallback.

4. Upstream specs `specs/17`, `specs/18`, `specs/20`, `specs/21` when they exist — for the
   specific metric names, BQ query patterns, promotion criteria, and retune parameter bounds
   that skills will call into.

5. Existing skill files for grounding — read each `SKILL.md`:
   - `.claude/skills/account-status/SKILL.md`
   - `.claude/skills/analyze-mfe/SKILL.md`
   - `.claude/skills/backtest/SKILL.md`
   - `.claude/skills/long-run/SKILL.md`
   - `.claude/skills/monitor-ops/SKILL.md`
   - `.claude/skills/review-trades/SKILL.md`
   - `.claude/skills/scaling-laws/SKILL.md`
   - `.claude/skills/sub-transfer/SKILL.md`
   - `.claude/skills/validate-dc/SKILL.md`

   Note the existing YAML front-matter pattern (`description`, `user_invocable`, `argument`),
   the phased workflow structure (Phase 1 assess → Phase N report), and the bash snippet
   style so the new spec's authoring standard matches exactly.

6. Harness-level skills available in Claude Code (these live in the harness, not in
   `.claude/skills/`): `loop`, `schedule`, `deep-research`, `code-review`, `verify`,
   `run`, `update-config`, `security-review`, `simplify`. Document where agents may invoke
   these and any restrictions.

---

## 3. Locked decisions (must not be relitigated)

| # | Decision |
|---|----------|
| D2 | Agents autonomous within hard risk limits; any action that would breach the risk envelope or any gate MUST emit `IF-AGENT-ACTION` and wait for `IF-GATE-DECISION` before proceeding. |
| D7 | Pilot risk envelope ($100–$1,000 capital, ≤2%/day max loss). Skills with money-moving side effects must check every limit in context pack §4 before acting. |
| D8 | All secrets via GCP Secret Manager (`IF-SECRET-REF`). Skills must never read, log, or embed private keys or wallet addresses. |
| D11 | Execution venue is Hyperliquid mainnet; testnet for dry-run/validation passes. Every skill with an `--execute` or live-trade side effect must have a `--dry-run` mode that targets testnet. |
| — | Naming: skills are kebab-case. Existing skill names are kept exactly: `account-status`, `analyze-mfe`, `backtest`, `review-trades`, `monitor-ops`, `scaling-laws`, `sub-transfer`, `validate-dc`, `long-run`. |
| — | Python 3.11, UV workspace monorepo, `uv run --package hyperliquid-trading-bot` invocation pattern. |
| — | HL candle API cap: ~5,000 candles per response (~3.5 days at 1 m). Any skill or loop that fetches candles must respect this window. |
| — | BQ telemetry `ticks` table is the authoritative long-horizon price source (15 M+ rows). Skills requiring >3.5 days of price data must query BQ, not the HL candle API. |
| — | All times reported to Paul in EST (UTC-5). Skill report templates must convert UTC → EST. |

---

## 4. Scope & non-goals

**This spec owns:**
- The complete catalog of every skill (existing + new production skills).
- The YAML front-matter standard and SKILL.md authoring template.
- The recurring loop design: which loops, cadence, owner role, output (autonomous act vs
  proposal for Paul).
- Plugin/MCP inventory: which external tools agents may call, least-privilege for each.
- Composability patterns: how skills chain, how loops avoid stepping on each other.
- Skill ↔ gate integration rule (hard rule: side effects require `IF-AGENT-ACTION` +
  `IF-GATE-DECISION`).
- Versioning, dry-run mode, idempotency, and testing requirements per skill.
- The `IF-SKILL-MANIFEST` contract (§7).

**This spec does NOT own (defer to owner):**
- Agent role definitions, autonomy bands, or the `IF-AGENT-ACTION` envelope schema
  (prompt 22 owns these — consume, do not redefine).
- Risk gate logic or limit values (prompt 16 owns `IF-GATE-DECISION` and `IF-KILLSWITCH`).
- Evaluation scorecards or agent performance metrics (prompt 24 owns `IF-EVAL-RESULT`).
- CI/CD pipeline, image build, or release mechanics (prompt 19).
- Dashboard layout or P&L reporting design (prompt 18; skills may *call* dashboards but do
  not define them).
- Param-tuning algorithm or strategy-health scoring (prompt 21; `retune-params` skill wraps
  that spec's outputs — it does not duplicate them).
- IaC, GCP resource provisioning, or cost modeling (prompt 11).

---

## 5. Open questions & defaults

Answer each in your spec. If truly undecidable without Paul, flag `@paul` but provide the
default so the spec is never blocking.

| # | Question | Default |
|---|----------|---------|
| Q1 | Monitor-ops loop cadence | Every 15 minutes (within the HL candle cache-window guidance: avoid hammering the API more than once per cache TTL). Use the harness `loop` skill at `15m` interval. Flag `@paul` if a tighter SLA is needed. |
| Q2 | Daily performance report schedule | 09:00 EST daily via `schedule` (remote agent). Summarizes prior 24 h P&L, strategy health, and any open proposals from the prior day's loops. |
| Q3 | Weekly strategy health review schedule | Every Monday 08:00 EST via `schedule`. Runs `review-trades` + `analyze-mfe` + `scaling-laws` across all active workers, produces a proposal PR if any metric is outside healthy band. |
| Q4 | Always-on loops vs trigger-driven | Prefer trigger-driven (alert fires → loop wakes). One always-on loop: `monitor-ops` at 15 m polling when a worker is live. No always-on loops when all workers are dark. |
| Q5 | Where do skills run | Claude Code on the ops VM (Vertex AI VM) for interactive invocations; scheduled remote agents (`schedule` skill) for autonomous recurring loops. |
| Q6 | Max concurrent scheduled loops | Three concurrently active remote agents (monitor loop + daily report + weekly review). More would require Paul's explicit approval. Flag `@paul`. |
| Q7 | How many workers before monitor-ops splits into per-worker loops | At 3 or more active workers, spin one `monitor-ops` invocation per worker rather than a combined loop. |
| Q8 | Skill version scheme | Semantic: `MAJOR.MINOR.PATCH` in the SKILL.md front-matter. Breaking change in inputs/outputs = MAJOR bump; new optional input = MINOR; bug fix = PATCH. |
| Q9 | Gate call timeout | 30 seconds. If `IF-GATE-DECISION` does not return within 30 s, the skill aborts and logs a `GATE_TIMEOUT` event. It does NOT proceed assuming approval. |
| Q10 | Dry-run scope | Any skill that touches exchange, sub-accounts, secrets rotation, or worker lifecycle MUST implement `--dry-run`. Dry runs target testnet and emit all the same logs/telemetry with a `dry_run=true` tag. |
| Q11 | Idempotency key format for skills | `{skill_name}/{worker_id}/{iso8601_minute}` — minute-level idempotency prevents duplicate actions within the same loop tick. |
| Q12 | Reconcile-positions cadence | On every monitor-ops loop tick (15 m) AND on any worker restart. Not a standalone scheduled loop — it runs as a phase inside monitor-ops. |
| Q13 | Plugin least-privilege enforcement | Each plugin is declared with a permission scope in the skill manifest (`IF-SKILL-MANIFEST`). The harness refuses invocations that exceed declared scope. Flag `@paul` for scope expansions. |

---

## 6. Spec skeleton to fill

**This section is the heart of the prompt. Fill every sub-section completely.**

---

### 6.1 Skill catalog

Produce a complete skill catalog table, then a detailed entry for each skill.

#### 6.1.1 Master catalog table

The table has these columns:
- **Skill name** (kebab-case)
- **Category** (`read-only` / `propose` / `act`)
  - `read-only`: no side effects, fully autonomous, no gate required
  - `propose`: produces a PR / approval request for Paul, no direct side effects
  - `act`: has real side effects (exchange, deploy, secrets, sub-accounts) — MUST pass gate
- **Owning agent role** (from prompt 22 roster; if spec 22 not yet finalized, use defaults:
  `agent/ops`, `agent/tuner`, `agent/reviewer`, `agent/deployer`)
- **Lifecycle stage(s)** it operates in (map to context pack §3 spine: DATA / SIGNAL / GATE /
  EXECUTE / RECONCILE / OBSERVE / TUNE / DEPLOY)
- **Requires gate** (which `IF-GATE-DECISION` gate IDs; "none" if read-only)
- **Side effects** (one-line summary; "none" for read-only)
- **Status** (`existing` / `new`)

Include all of the following skills in the table. For `new` skills, the spec must define them
fully in §6.1.2:

**Existing skills (map them into the production system):**
- `account-status` — existing
- `analyze-mfe` — existing
- `backtest` — existing
- `review-trades` — existing
- `monitor-ops` — existing (will be updated — see §6.3 and §6.4)
- `scaling-laws` — existing
- `sub-transfer` — existing
- `validate-dc` — existing
- `long-run` — existing

**New skills the production system requires:**
- `health-check` — lightweight liveness + lag check for one worker; run inside monitor-ops
  and as a standalone; replaces ad-hoc log tailing
- `reconcile-positions` — wraps prompt 14's reconciliation logic; compares intended vs actual
  on-exchange state; source of truth = Hyperliquid; produces a discrepancy report
- `kill-switch` — wraps `IF-KILLSWITCH` (prompt 16); scoped to per-worker or global; requires
  `KILL_SWITCH` gate; always proposes before acting unless account drawdown exceeds
  `MAX_DAILY_LOSS_PCT` (automated trigger)
- `daily-report` — wraps prompt 18 dashboard data + trade review; runs on schedule; produces
  structured 24 h P&L report with strategy health signals; fully `propose` (no side effects)
- `deploy-worker` — wraps prompt 19 CI/CD release; provisions or updates one
  `worker/<strategy>/<symbol>/<env>`; requires `DEPLOY` gate + `IF-PROMOTION-GATE` pass
- `promote-strategy` — wraps prompt 20 promotion gate; moves a config from
  backtest → testnet → live pilot; requires `PROMOTE` gate; produces a PR for Paul to merge
- `retune-params` — wraps prompt 21 param-tuning within pre-approved bounds; produces a
  diff / PR; requires `RETUNE` gate; never auto-applies without gate pass
- `provision-worker` — wraps prompt 11 IaC + prompt 19 CI/CD to create the GCP resources and
  launch a new worker from scratch; highest-impact skill; requires `PROVISION` gate + Paul
  approval (above autonomy band by default)
- `rotate-keys` — wraps prompt 15 key-rotation runbook; requires `KEY_ROTATE` gate;
  dry-run mandatory first pass; Paul approval for mainnet rotation

#### 6.1.2 Detailed skill entries

For each skill in the catalog (existing and new), produce a structured entry with exactly
these sub-fields:

```
### <skill-name>

**Status:** existing | new
**Category:** read-only | propose | act
**Owning role:** agent/<role>
**Lifecycle stages:** [list]
**Gate(s) required:** [list of IF-GATE-DECISION IDs, or "none"]
**Inputs:** [named parameters + types]
**Outputs:** [what the skill returns / emits]
**Side effects:** [exact list; "none" if read-only]
**Dry-run mode:** yes | no | N/A (read-only)
**Idempotency:** [idempotency key pattern or "fully idempotent" or "non-idempotent — explain"]
**Autonomy level:** [fully autonomous / propose-only / gated-act / paul-approval-required]
**Gate integration:** [exactly how the skill emits IF-AGENT-ACTION and checks IF-GATE-DECISION
  before any side effect; "N/A" for read-only]
**Error handling:** [what happens on timeout, gate deny, API error, test failure]
**Existing SKILL.md:** [path, or "to be created at .claude/skills/<name>/SKILL.md"]
**Production updates needed:** [delta from current SKILL.md to make it production-ready;
  "none" for new skills; "see detail" with a bulleted list for existing skills that need
  changes]
```

For **existing skills**, focus the "production updates needed" field on:
- Wiring in `IF-AGENT-ACTION` + `IF-GATE-DECISION` where currently missing
- Adding `--dry-run` mode if currently absent
- Updating hardcoded params/log paths to the new naming conventions (§5)
- Adding structured telemetry emission where currently missing
- Any security or secret-handling gaps (cross-ref prompt 15)

For **new skills**, define the complete SKILL.md structure in this field (front-matter,
purpose, inputs, workflow phases, output format) so it can be written verbatim.

#### 6.1.3 Harness skill usage rules

Document which harness skills agents may invoke and under what constraints:

- `loop`: which agent roles may start loops, max concurrent loops (Q6), stop conditions,
  and what happens if a loop's inner skill fails (back-off policy, alert to Paul).
- `schedule`: which agent roles may create/modify/delete scheduled agents; how scheduled
  agent output is surfaced to Paul; retention of scheduled agent logs.
- `deep-research`: read-only, fully autonomous; used by `agent/reviewer` for competitor
  analysis or market research — no side effects, no gate required.
- `code-review`: propose-only; `agent/reviewer` runs on every PR; output goes to PR comments
  (harness `--comment` flag). No direct merge capability.
- `verify`: used by `agent/deployer` after `deploy-worker`; runs against testnet. Gate
  `DEPLOY_VERIFY` must pass before the worker is promoted to prod.
- `security-review`: propose-only; `agent/reviewer` runs on any PR touching secrets,
  execution, or key management; flags to Paul.

---

### 6.2 Loop / schedule design

Define every recurring loop the production system runs.

#### 6.2.1 Loop registry table

| Loop name | Cadence | Trigger | Owner role | Harness primitive | Output type | Autonomous act or propose? |
|-----------|---------|---------|------------|-------------------|-------------|---------------------------|
| `monitor-ops-loop` | 15 min | always-on when ≥1 worker live | `agent/ops` | `loop 15m /monitor-ops` | triage report + optional proposals | autonomous within band; proposals for out-of-band |
| `daily-report-loop` | 09:00 EST daily | cron schedule | `agent/reviewer` | `schedule` | 24 h P&L report → Paul notification | propose-only |
| `weekly-health-loop` | Monday 08:00 EST | cron schedule | `agent/tuner` | `schedule` | strategy health review + retune proposal PR | propose-only |
| `reconcile-loop` | inside monitor-ops, every tick | triggered by monitor-ops | `agent/ops` | invoked from monitor-ops | discrepancy report; auto-correct within band | autonomous small corrections; escalate large discrepancies |
| `kill-watch-loop` | 1 min | always-on when ≥1 worker live | `agent/ops` | `loop 1m /health-check` | liveness signal; fires kill-switch on breach | autonomous (kill-switch is auto within band) |

For each loop entry, specify:
- **Cache-window pacing**: what HL API calls the loop makes, how cadence avoids rate-limit or
  stale-cache issues. (HL candle cap is ~3.5 days at 1 m; health checks use REST state
  endpoints, not candle endpoint — no window constraint.)
- **Stop condition**: what causes the loop to terminate cleanly (all workers dark, Paul
  manual stop, consecutive error threshold).
- **Back-off policy**: on skill failure inside the loop, how many retries before alerting Paul.
- **Single-writer guarantee**: at most one loop instance per worker. If `loop` is restarted
  while still running, the harness must detect the duplicate and refuse to start a second
  instance. Document the detection mechanism.

#### 6.2.2 Loop ↔ role assignment

Map every loop to one owning agent role (from prompt 22). An agent role may own multiple
loops, but each loop has exactly one owner. No two loops may concurrently write the same
worker's state — define the mutual-exclusion mechanism (file lock, BQ claim, or harness
single-writer guarantee from §5).

#### 6.2.3 Trigger-driven vs always-on policy

Document the philosophy: prefer trigger-driven (Cloud Monitoring alert → `schedule`
one-shot run) over always-on polling. Enumerate the three conditions under which an
always-on loop is justified:
1. Liveness cannot be inferred from metrics alone (kill-watch).
2. The action must react within one minute of an event (critical circuit-breaker).
3. The loop is cheap (< $0.01/hour of compute + API quota) and Paul has approved it.

All other automation must be trigger-driven one-shots scheduled via `schedule`.

---

### 6.3 Skill ↔ gate integration (hard rule)

This section is a binding constraint on every skill in §6.1.

#### 6.3.1 The rule

> **Any skill with `category: act` MUST, before executing any side effect:**
> 1. Construct and log an `IF-AGENT-ACTION` envelope
>    `{type, target, justification, autonomy_check, estimated_impact}`.
> 2. Call the gate pipeline (`IF-GATE-DECISION`) with that envelope.
> 3. If the gate returns `deny`, the skill MUST abort, log the denial reason, and (if the
>    action was initiated by an autonomous loop) emit a proposal for Paul.
> 4. If the gate returns `pass`, the skill proceeds and logs the gate receipt ID alongside
>    every subsequent action for auditability.
> 5. Gate call timeout is 30 s (Q9). On timeout: abort + `GATE_TIMEOUT` event.
> 6. This rule cannot be bypassed by a skill, an agent, or a loop. It is enforced at the
>    skill execution layer, not at the caller.

#### 6.3.2 Gate ID → skill mapping table

Produce a table mapping every gate ID (from `specs/16` or, if not yet written, placeholder
IDs below) to the skills that must pass it:

| Gate ID (placeholder) | Meaning | Skills that must pass it |
|-----------------------|---------|--------------------------|
| `GATE_TRADE_ENTRY` | Pre-trade risk check | (execution layer, not a skill directly — but `monitor-ops` must not force an entry) |
| `GATE_KILL_SWITCH` | Authorized to halt/flatten a worker | `kill-switch` |
| `GATE_DEPLOY` | Authorized to start/update a worker | `deploy-worker`, `provision-worker` |
| `GATE_PROMOTE` | Config cleared for next environment tier | `promote-strategy` |
| `GATE_RETUNE` | Param change within approved bounds | `retune-params` |
| `GATE_TRANSFER` | Sub-account capital movement | `sub-transfer` |
| `GATE_KEY_ROTATE` | Secrets rotation approved | `rotate-keys` |
| `GATE_PROVISION` | New GCP resource / worker from scratch | `provision-worker` |

Note to consumer agent: when spec 16 is finalized, replace these placeholder IDs with the
exact IDs from `IF-GATE-DECISION`. Cross-reference and flag `@paul` if 16 does not cover a
gate needed here.

#### 6.3.3 Escalation path on gate deny

Specify: when a gate denies an autonomous loop action, the loop must (a) log the denial in
BQ `sessions` table with `event_type=GATE_DENY`, (b) open a GitHub PR or Slack-equivalent
notification summarizing the proposed action and the denial reason, (c) cease retrying until
Paul clears the block.

---

### 6.4 Plugin / MCP inventory

Enumerate every external tool or plugin agents may invoke.

#### 6.4.1 Plugin registry table

| Plugin / tool | Interface type | Least-privilege scope | Owning agent role(s) | Gate required | Notes |
|---------------|---------------|----------------------|----------------------|---------------|-------|
| Hyperliquid REST (read) | Python SDK `Info` class | Read: state, fills, positions, candles | all roles | none | Uses `MAINNET_ACCOUNT_ADDRESS`; no signing key needed |
| Hyperliquid REST (write) | Python SDK `Exchange` class | Write: place/cancel orders, set leverage | `agent/ops` (via execution layer only) | `GATE_TRADE_ENTRY` | API wallet via `IF-SECRET-REF`; skills must NOT call Exchange directly — route through execution layer (prompt 14) |
| Google BigQuery | `bq` CLI + Python client | Read: all `hlq_telemetry` tables. Write: none from skills. | `agent/ops`, `agent/tuner`, `agent/reviewer` | none | ADC credentials; no service account key file |
| Google Cloud Storage | `gcloud storage` / `gsutil` | Read: telemetry NDJSON in `TELEMETRY_GCS_BUCKET`. Write: none from skills. | `agent/ops` | none | ADC; path pattern `gs://{bucket}/telemetry/**` |
| GitHub CLI (`gh`) | Bash `gh` command | Create PRs, post PR comments, list issues in this repo only | `agent/reviewer`, `agent/tuner` | `GATE_PROMOTE` for merge-triggering PRs | PRs are proposals; merge requires Paul |
| GCP Secret Manager | `gcloud secrets` read | Read named secrets by `IF-SECRET-REF` pattern; no list/write from skills | `agent/ops` (via `rotate-keys` only for write) | `GATE_KEY_ROTATE` for writes | Workload identity; never log secret values |
| Cloud Monitoring | `gcloud monitoring` read | Read metrics under `custom.googleapis.com/hlq/**` | all roles | none | For health checks, not for alert modification |
| Cloud Build / CI | `gcloud builds` | Submit a build trigger for a named trigger ID only | `agent/deployer` | `GATE_DEPLOY` | Not allowed to create/modify build triggers |
| `screen` / process management | Bash `screen` | List sessions, send SIGINT to named bot screens | `agent/ops` | `GATE_KILL_SWITCH` for termination | Read (`screen -ls`) is ungated; kill requires gate |
| BQ Writes (telemetry emit) | Telemetry collector | Append to `hlq_telemetry` tables only | all roles (via telemetry collector) | none | Skills emit structured events via `TelemetryCollector`, not raw BQ writes |

#### 6.4.2 Forbidden actions (hard list)

Document actions no skill or agent may take regardless of gate outcome:
- Read, log, print, or transmit the value of any `HLQ_*_PRIVATE_KEY` or equivalent secret.
- Place an order directly via `Exchange` outside the prompt 14 execution layer.
- Drop or truncate any BQ table.
- Delete or overwrite GCS telemetry data.
- Push to `main` branch directly (PRs only).
- Modify or delete Cloud Build triggers.
- Expand a plugin's permission scope without Paul approval.

---

### 6.5 Skill authoring standard

Every skill added to `.claude/skills/` must conform to this standard.

#### 6.5.1 SKILL.md front-matter schema

```yaml
---
description: <one-line human-readable description, used in skill picker>
user_invocable: true | false
argument: <argument spec string, e.g. "symbol and optional --days N">
version: <MAJOR.MINOR.PATCH>
category: read-only | propose | act
autonomy_level: fully-autonomous | propose-only | gated-act | paul-approval-required
gates_required: [<gate-id>, ...]   # empty list for read-only
side_effects: [<one-line per effect>]   # empty list for read-only
dry_run_supported: true | false
idempotency_key_pattern: "<pattern or 'N/A'>"
owning_role: agent/<role>
lifecycle_stages: [<stages>]
---
```

All fields are required. The harness reads `category`, `gates_required`, and
`dry_run_supported` at skill load time to enforce §6.3.1 before any invocation.

#### 6.5.2 Skill body template

The SKILL.md body (after front-matter) follows a fixed structure:

```
# <Skill Name>

<Two-sentence purpose statement.>

## How to Use

<invocation examples>

## Inputs

<named parameters table: name | type | default | description>

## Outputs

<what the skill returns or prints; if it emits telemetry events, list them>

## Gate integration

<For act skills: verbatim description of the IF-AGENT-ACTION it constructs and the
IF-GATE-DECISION call it makes. For read-only: "None — this skill has no side effects.">

## Dry-run mode

<For act skills: exactly what --dry-run does; which calls are suppressed; what testnet
endpoint is used. For read-only: "N/A".>

## Workflow

### Phase 1: <name> (<budget e.g. "2 min">)
...
### Phase N: Report
<Report template with all required fields, times in EST.>

## Error handling

<Timeout behavior, gate-deny behavior, API error retries.>

## Security notes

<Any secret-handling or permission scope notes. Reference IF-SECRET-REF.>
```

#### 6.5.3 Skill file layout

```
.claude/skills/<skill-name>/
  SKILL.md          # The skill prompt (authoritative)
  tests/
    test_<skill-name>.sh  # Smoke tests: invocation with --dry-run, arg validation
  CHANGELOG.md      # Version history (one line per PATCH, paragraph per MINOR/MAJOR)
```

For new production skills, the `tests/` directory is mandatory. Tests must run with
`bash .claude/skills/<name>/tests/test_<name>.sh` and exit 0 on success.

#### 6.5.4 Adding a skill to the repo

Steps a consumer agent follows when writing a new skill:
1. Draft SKILL.md following the template in §6.5.2.
2. Set `category`, `gates_required`, and `dry_run_supported` correctly in front-matter.
3. Write at minimum one smoke test covering: (a) `--dry-run` succeeds with valid args,
   (b) invalid args produce a clear error and exit non-zero.
4. Run the smoke test before committing.
5. Open a PR. `agent/reviewer` runs `/code-review` and `/security-review` on the PR.
6. Paul merges. Skill becomes available immediately to all agents.
7. Register the skill in `IF-SKILL-MANIFEST` (§7) within the same PR.

#### 6.5.5 Skill versioning policy

- **PATCH** (`0.0.x`): bug fixes, log-message clarifications, no interface change.
- **MINOR** (`0.x.0`): new optional input, new output field, backward-compatible.
- **MAJOR** (`x.0.0`): breaking change to required inputs or output format.
  On MAJOR bump: (a) keep old skill file with `-v{N}` suffix for 30 days, (b) notify all
  agent roles via a PR comment, (c) update any loop that invokes the skill in the same PR.

#### 6.5.6 Dry-run and idempotency requirements

- Every `act` skill must implement `--dry-run` (Q10). Dry run: logs all planned actions,
  makes no exchange or GCP writes, targets testnet for any API calls.
- Idempotency key (Q11): `{skill_name}/{worker_id}/{iso8601_minute}`. Skills must check for
  a prior successful run within the same minute and return the cached result without
  re-executing. Store the key in a local temp file or BQ `sessions` table.
- Skills that are truly non-idempotent (e.g. `rotate-keys` — rotating twice is bad) must
  document this explicitly, implement a human confirmation prompt (even in autonomous mode),
  and require `paul-approval-required` autonomy level.

---

### 6.6 Composability patterns

Define how skills chain and how the system prevents loops from conflicting.

#### 6.6.1 Canonical composability chains

Document these chains explicitly (each as a numbered sequence with the skill invoked, the
output it produces, and the condition that triggers the next step):

**Chain A — Performance degradation → retune proposal:**
```
monitor-ops detects metric outside healthy band (e.g. win_rate < 50% over 24 h)
  → emits IF-AGENT-ACTION{type=RETUNE_PROPOSAL, target=worker/dc_adaptive/HYPE/prod}
  → retune-params --dry-run (computes new params within prompt 21 bounds)
  → opens GitHub PR with param diff
  → agent/reviewer runs /code-review on PR
  → Paul reviews and merges → deploy-worker applies new config
```

**Chain B — Worker failure → restart:**
```
kill-watch-loop: health-check returns DEAD for worker
  → monitor-ops Phase 1 confirms (re-checks after 60 s)
  → IF no open position: emit IF-AGENT-ACTION{type=WORKER_RESTART}
  → GATE_DEPLOY pass → monitor-ops Phase 3 restarts worker
  → reconcile-positions verifies state matches HL
  → health-check confirms LIVE
  → telemetry RECONNECT event logged
```

**Chain C — Daily drawdown breach → auto kill-switch:**
```
kill-watch-loop: health-check reads account_value from HL
  → computes daily_loss = (start_of_day_value - current_value) / start_of_day_value
  → if daily_loss >= MAX_DAILY_LOSS_PCT:
      emit IF-AGENT-ACTION{type=KILL_SWITCH, scope=global, justification=daily_drawdown_breach}
      GATE_KILL_SWITCH: this breach is within autonomy band → auto-pass
      kill-switch flattens all positions + halts all workers
      daily-report emits KILL_SWITCH_EVENT notification to Paul
```

**Chain D — Strategy promotion:**
```
agent/tuner: retune-params finds a candidate config that passes backtest + testnet criteria
  → promote-strategy --from backtest --to testnet (dry-run first)
  → GATE_PROMOTE pass → deploys to testnet worker
  → verify skill runs against testnet for 24 h
  → if IF-EVAL-RESULT pass: promote-strategy --from testnet --to prod (requires Paul merge)
```

**Chain E — Weekly health review → scaling laws re-validation:**
```
weekly-health-loop fires
  → scaling-laws (all active symbols, 7-day window from BQ ticks)
  → analyze-mfe (all active workers, 7-day window)
  → review-trades (all active workers, 7-day window)
  → daily-report synthesizes findings
  → if any finding out of band: retune-params proposes adjustments
  → PR opened for Paul
```

#### 6.6.2 Single-writer-per-worker guarantee

Each worker (`worker/<strategy>/<symbol>/<env>`) may have at most one loop writing its
state at any given time. Enforcement:
- The harness `loop` primitive tracks active loop instances. Starting a second instance for
  the same worker ID is refused with a `LOOP_CONFLICT` error.
- Skills that write worker state (config, position, lifecycle) take a BQ claim row in
  `hlq_telemetry.sessions` with `event_type=SKILL_LOCK` at start and
  `event_type=SKILL_UNLOCK` at end.
- If a SKILL_LOCK is older than 10 minutes with no corresponding SKILL_UNLOCK, it is treated
  as stale and can be overridden — but the overriding skill MUST log a `STALE_LOCK_OVERRIDE`
  event and alert Paul.
- Cross-reference: prompt 22's guardrails (ref `IF-AGENT-ACTION`) must enforce this at the
  role level. Flag `@paul` if 22 has a conflicting mechanism.

#### 6.6.3 Skill failure propagation

Define what happens when a skill in a chain fails:
- **Transient failure** (network, timeout ≤ 3 retries): retry with exponential back-off
  (1 s, 4 s, 16 s). If all retries fail, emit `SKILL_FAILURE` telemetry event and alert Paul.
- **Gate deny**: abort chain, open PR proposal, do not retry until Paul clears.
- **Assertion failure** (config invalid, test failure): abort chain, log full traceback to
  BQ `sessions`, alert Paul. Do not retry.
- **Partial success**: if a chain completes some steps before failing, skills must be
  idempotent so the chain can be re-run from scratch safely. Document any non-idempotent
  steps that require manual cleanup.

---

## 7. Interface contracts you own

You own exactly one contract. Append this row to context pack §6 (append-only):

| Contract ID | Owner prompt | Consumers | Status | Summary |
|-------------|--------------|-----------|--------|---------|
| `IF-SKILL-MANIFEST` | 23 | 22, 24 | TBD | Registry of all deployed skills: name, version, category, gates_required, side_effects, owning_role. Used by 22 to enforce role ↔ skill authorization and by 24 to scope agent evals. |

Define `IF-SKILL-MANIFEST` fully in your spec. Required fields for each entry in the manifest:

```
skill_name:          <kebab-case>
version:             <MAJOR.MINOR.PATCH>
category:            read-only | propose | act
gates_required:      [<gate-id>, ...]
side_effects:        [<strings>]
dry_run_supported:   true | false
idempotency_key:     <pattern>
owning_role:         agent/<role>
lifecycle_stages:    [<stages>]
user_invocable:      true | false
deployed_at:         <path to SKILL.md in repo>
```

The manifest is stored as `trading-agent/docs/production/skill-manifest.yaml` (a flat YAML
list). It is generated from SKILL.md front-matters by a CI step and committed on every merge
to `main`. Do not handwrite it — specify the generation rule so the CI step can implement it.

---

## 8. Acceptance criteria

Paul verifies this spec is complete when all of the following are true:

1. **Catalog completeness**: every skill in the master table (§6.1.1) has a full detailed
   entry in §6.1.2. No skill appears in a chain (§6.6.1) without a catalog entry.

2. **Gate coverage**: every skill with `category: act` appears in the gate ↔ skill mapping
   table (§6.3.2) with at least one gate ID. No act skill has an empty `gates_required` list.

3. **Loop registry completeness**: every loop in §6.2.1 has: cadence, owner role, harness
   primitive, output type, stop condition, back-off policy, and single-writer mechanism.

4. **Plugin scope defined**: every plugin in §6.4.1 has a `least-privilege scope` column
   entry. Forbidden actions list (§6.4.2) is non-empty and covers exchange writes, secret
   reads, and BQ destructive ops.

5. **Authoring standard self-consistent**: the SKILL.md template in §6.5.2 references only
   fields defined in the front-matter schema (§6.5.1). The tests requirement (§6.5.3) is
   checkable: `bash .claude/skills/<name>/tests/test_<name>.sh` exits 0.

6. **Composability chains cover the full lifecycle**: Chain A covers TUNE, Chain B covers
   OBSERVE→DEPLOY, Chain C covers GATE→EXECUTE (kill), Chain D covers DEPLOY→TUNE,
   Chain E covers OBSERVE→TUNE. All five chains are present and complete.

7. **`IF-SKILL-MANIFEST` defined**: the schema is complete, the storage path is specified,
   and the CI generation rule is described.

8. **Cross-prompt conflicts identified**: all `@paul` flags in §9 are actionable (each has a
   default and a clear question, not a vague "TBD").

9. **No ownership violations**: the spec does not redefine `IF-AGENT-ACTION`, gate logic,
   eval scorecards, dashboard layout, or IaC resources. Each reference is by contract ID
   only, with the owning prompt cited.

---

## 9. Handoff

**Downstream prompts that consume this spec:**
- **Prompt 24 (evaluations)**: consumes `IF-SKILL-MANIFEST` to scope agent evals; needs the
  skill catalog to know what actions are measurable.
- **Prompt 22 (agent roles)**: consumes `IF-SKILL-MANIFEST` to build the role ↔ skill
  authorization matrix; if 22 has not yet finalized `IF-AGENT-ACTION`, it should align with
  the gate integration rule in §6.3.1 here.
- **Prompt 19 (CI/CD)**: must implement the CI step that generates `skill-manifest.yaml`
  from SKILL.md front-matters.
- **Prompt 16 (risk gates)**: must confirm the placeholder gate IDs in §6.3.2 match the
  final `IF-GATE-DECISION` IDs; flag any gap to `@paul`.
- **Prompt 21 (param tuning)**: the `retune-params` skill wraps this spec's outputs; 21
  must expose the param-bounds interface that `retune-params` calls.

**One-paragraph summary to pass downstream:**

Spec 23 defines the complete agent skill catalog (9 existing + 9 new skills), each with
structured SKILL.md front-matter, gate integration requirements, dry-run mode, and
idempotency guarantees. Five composability chains cover the full lifecycle (degradation →
retune, failure → restart, drawdown → kill-switch, promotion, weekly health review). Every
`act` skill must pass an `IF-GATE-DECISION` before executing any side effect — this is a
hard rule enforced at skill load time via the front-matter `gates_required` field. Three
recurring loops run (15-min monitor, daily report, weekly health), preferring trigger-driven
one-shots elsewhere; all loops are single-writer-per-worker. The `IF-SKILL-MANIFEST` contract
(owned by 23) is a flat YAML registry generated by CI from SKILL.md front-matters, consumed
by prompts 22 and 24.

---

## Open questions / cross-prompt conflicts for @paul

| # | Prompt | Conflict / question | Default in this spec |
|---|--------|--------------------|-----------------------|
| OQ1 | 22 ↔ 23 | `IF-AGENT-ACTION` schema is owned by 22. This spec assumes fields `{type, target, justification, autonomy_check, estimated_impact}`. If 22 uses a different schema, §6.3.1 needs updating. | Use this spec's assumed fields until 22 finalizes. |
| OQ2 | 16 ↔ 23 | Gate IDs in §6.3.2 are placeholders (`GATE_TRADE_ENTRY`, etc.). 16 may assign different IDs or split/merge gates. | Replace placeholder IDs with 16's final IDs when spec 16 is complete. |
| OQ3 | 22 ↔ 23 | Role roster is assumed as `agent/ops`, `agent/tuner`, `agent/reviewer`, `agent/deployer`. If 22 defines different roles or merges tuner+reviewer, the catalog's "owning role" column needs updating. | Use assumed roster; update when 22 is finalized. |
| OQ4 | 19 ↔ 23 | The CI step that generates `skill-manifest.yaml` must be implemented in 19. This spec describes what it generates; 19 must describe how. Flag if 19 does not include this. | Include a note in the 23 spec; flag to 19 in a PR comment. |
| OQ5 | 21 ↔ 23 | `retune-params` skill calls into prompt 21's param-bounds interface. If 21 does not expose a machine-callable interface (only a human-readable spec), `retune-params` cannot be fully automated. | Default to `propose-only` until 21 exposes a callable interface. |
| OQ6 | — | Max concurrent scheduled remote agents (Q6 default: 3). If Paul runs more workers (>3 strategy×symbol), more loops may be needed. | Scale: one monitor-ops loop per worker, daily and weekly reviews shared. Revisit limit at ≥5 concurrent workers. |
| OQ7 | 15 ↔ 23 | `rotate-keys` skill requires read access to current secret names via `IF-SECRET-REF`. If 15's naming scheme changes, the skill's secret-resolution logic must be updated in lockstep. | Reference `IF-SECRET-REF` by contract ID only; never hardcode secret names in SKILL.md. |
