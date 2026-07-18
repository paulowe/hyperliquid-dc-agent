# Prompt 10 — System Architecture

> **You are authoring one production spec.** Read every word of the required reading
> before writing a single line of the spec. Fill every section of the skeleton below.
> When done, write your spec to
> `trading-agent/docs/production/specs/10-system-architecture.md`.

---

## 1. Role & mission

You are a **principal systems architect** for a Hyperliquid crypto trading system that
a single engineer (Paul) operates end-to-end. Your one deliverable is:

> **`specs/10-system-architecture.md`** — the foundation document that defines component
> boundaries, the compute-substrate decision, the data-flow topology, failure domains,
> and a component-to-owning-prompt traceability table. Every downstream spec (Tier 2–4)
> will reference boxes you draw here. Get the boundaries right; changing them later
> cascades across all 14 other specs.

You do NOT write code, Terraform, or strategy logic. You draw boxes, name boundaries,
score substrate options, and document why you decided what you decided.

---

## 2. Required reading

Read **all of the following** before starting. The context pack is authoritative; where
it and this prompt appear to disagree, the context pack wins.

1. `trading-agent/docs/production/01-shared-context-pack.md` — locked decisions §2,
   risk envelope §4, naming conventions §5, interface contract registry §6, environment
   facts §7, ownership map §8, glossary §9. This is non-negotiable prior reading.
2. No upstream specs yet (this is Tier 1, root node). Your inputs are context pack only.

Concretely internalize before writing:
- **D4**: strategy-agnostic framework; N strategy×symbol workers run concurrently.
- **D5 + D6**: NO GKE; substrate is an open comparison between three named options.
- **D7**: small pilot, $100–$1,000 total capital.
- **D8**: GCP Secret Manager + Hyperliquid API wallets per strategy/sub-account.
- **Context pack §7**: existing modules, BQ tables, wallet model, HL endpoints.
- **Context pack §3**: the trading lifecycle spine — every component you name must map
  to at least one lifecycle stage.

---

## 3. Locked decisions

Honor every locked decision in context pack §2. The ones most directly binding to your
spec are:

| Decision | What it means for you |
|----------|-----------------------|
| D4 — multi-strategy, multi-pair | Design for N independent strategy×symbol workers. The architecture must scale to `MAX_OPEN_STRATEGIES` without redesign. |
| D5 — GCP managed services, NO GKE | Container orchestration must use Cloud Run, Compute Engine, or Cloud Run Jobs only. |
| D6 — substrate is an open comparison | You MUST produce a decision matrix (defined in §6 skeleton) and end with a recommendation. |
| D7 — pilot envelope $100–$1k | Cost model must be honest at this scale; overengineering is a defect. |
| D8 — Secret Manager | All key references flow through GCP Secret Manager. You own the component boundary; prompt 15 owns the full secret spec. |
| D10 — region us-central1 | Single-region by default. Evaluate multi-zone within region. Flag multi-region as a non-goal for pilot. |
| D11 — HL mainnet + testnet | System must support both environments; testnet for validation before mainnet promotion. |

---

## 4. Scope & non-goals

### In scope (you own or seed these)
- The **C4-style decomposition** of the whole system (context, container, component levels).
- The **compute-substrate decision matrix** and recommendation.
- The **worker packing model** (one worker per instance vs multi-tenant process).
- The **data-flow diagram** across the lifecycle spine.
- **Failure domains**, blast radius, degraded-mode behavior, and RTO/RPO targets.
- **Environment topology** (dev / stage / prod) and what differs between them.
- **Non-functional requirements** (availability, latency, cost ceiling) for the pilot.
- **Component-to-owning-prompt traceability table** so every box in your diagrams maps
  to a downstream spec that will fully define it.
- **Seeding `IF-DEPLOY-ARTIFACT`** in the contract registry (you declare the structure;
  prompt 19 fills the final detail).

### Non-goals (explicitly out of scope — these are owned by other prompts)
- GCP resource naming / Terraform modules / cost line-items → prompt 11.
- Strategy interface, `Signal` schema, capital allocation per worker → prompt 12.
- Market-data ingestion implementation, tick schemas → prompt 13.
- Order execution, idempotency keys, reconciliation logic → prompt 14.
- Secret naming scheme, IAM bindings, rotation runbooks → prompt 15.
- Risk gate logic, kill-switch semantics, limit values → prompt 16.
- Metrics namespaces, alert policies, SLO definitions → prompt 17.
- Dashboard layouts, P&L reporting → prompt 18.
- CI/CD pipeline steps, rollback procedures → prompt 19 (which finalizes `IF-DEPLOY-ARTIFACT`).
- Verification/promotion criteria → prompt 20.
- Parameter-tuning loop → prompt 21.
- Agent roles, autonomy boundaries → prompt 22.
- Agent skills catalog → prompt 23.
- Evaluation harness → prompt 24.

When you draw a component box that falls in one of the above domains, **name the box,
state what it does in one sentence, and defer to the owning prompt**. Do not design
internals you don't own.

---

## 5. Open questions & defaults

For each question, use the default unless you have a compelling architecture reason to
deviate (and if you deviate, explain why in the spec). Questions marked `@paul` require
a human judgment call; note the default anyway so the spec is never blocked.

| # | Question | Default to use | Flag |
|---|----------|----------------|------|
| OQ-1 | Single-zone vs multi-zone within us-central1? | **Multi-zone MIG** if substrate = CE MIG; **multi-region min-instances** if Cloud Run. For pilot, single-zone is acceptable but design the topology to be zone-aware so production upgrade is non-breaking. | — |
| OQ-2 | How many concurrent workers to design for? | **`MAX_OPEN_STRATEGIES` = 10** (context pack §4). Design data-flow and packing for 10 workers; note what changes to reach 20 or 50. | — |
| OQ-3 | State store choice for open positions / in-flight orders / param versions? | **Lightweight**: Firestore (per-worker document) for live state, GCS for param snapshots, HL itself as source of truth for positions. Defer Firestore schema to prompt 12 and GCS layout to prompt 11. | — |
| OQ-4 | Shared vs per-worker market-data fan-out? | **Shared ingestion process / sidecar** that fans out to worker queues via Pub/Sub or in-process channel. Avoids N×HL WebSocket connections for the same symbol. Detail deferred to prompt 13. | — |
| OQ-5 | Container image: one image for all workers vs per-strategy image? | **One image, role selected by env var `HLQ_WORKER_STRATEGY`**. Simpler CI/CD; strategies are Python modules within the same package. Prompt 19 finalizes. | — |
| OQ-6 | Testnet vs prod environment separation: separate GCP projects vs namespaced resources in one project? | **Namespaced resources** in one project (`hlq-dev-*`, `hlq-stage-*`, `hlq-prod-*`) for pilot simplicity. Full project separation is a non-goal for pilot. Flag `@paul` if blast-radius concern. | @paul |
| OQ-7 | Availability target for pilot? | **99.0% uptime per worker** (allows ~7h downtime/month). Not 99.9% — cost of HA redundancy not justified at $100–$1k capital. | — |
| OQ-8 | Max acceptable data-to-order latency (tick received → order placed)? | **< 500 ms** end-to-end on the happy path. DC strategies are not HFT; sub-second is the bar. Latency budget allocated in data-flow section. | — |
| OQ-9 | Cost ceiling for infrastructure (not capital)? | **< $50 USD/month** for the pilot running ≤10 workers. Cloud Run always-on with CPU-allocated is ~$10–20/month for 10 lightweight processes. Detail to prompt 11. | — |
| OQ-10 | Should the agent-ops layer (Claude agents) run on the same compute as workers? | **No.** Agents run externally (Vertex AI VM / Cloud Run separate service). They issue commands via API/pub-sub; they do not share process space with trading workers. | — |

---

## 6. Spec skeleton to fill

> **This is the heart of the prompt.** Fill every subsection below. Do not skip or
> collapse sections. Where a section calls for a table or diagram, produce one — ASCII
> diagrams are fine if they are precise and labeled. Stub boxes for domains you don't own,
> but make them clearly named and cross-referenced.

---

### 6.1 C4 Context Diagram

Produce a labeled ASCII diagram at the **C4 Context level** showing:
- The **Hyperliquid Trading System** as the central system box.
- All **external actors and systems** it communicates with:
  - Paul (human operator)
  - Claude agents (ops, tuner, reviewer — prompt 22 defines roles)
  - Hyperliquid exchange (mainnet + testnet)
  - GCP services (Secret Manager, BQ, GCS, Cloud Monitoring, Cloud Build)
  - GitHub (source)
- For each external relationship: label the channel and direction (e.g.
  "WebSocket: market data in", "REST: orders out", "ADC: credentials in").

---

### 6.2 C4 Container Diagram

Decompose the system into **containers** (independently deployable units or major
in-process groupings). For each container produce a row in this table and include it in
an ASCII diagram:

| Container name | Short description | Tech | Owns lifecycle stage(s) | Owner prompt |
|---------------|-------------------|------|--------------------------|--------------|
| (fill in) | | | | |

Required containers to name (add more if justified):
1. **Market-Data Service** — normalized tick/DC-event feed. (Prompt 13 owns internals.)
2. **Strategy Worker(s)** — N instances of `strategy×symbol` runtime. (Prompt 12 owns internals.)
3. **Risk Gate** — pre-trade gate + kill-switch. (Prompt 16 owns internals.)
4. **Order Execution Service** — HL order placement + reconciliation. (Prompt 14 owns internals.)
5. **Telemetry / Observability Sink** — NDJSON → GCS → BQ pipeline. (Prompt 17 owns internals.)
6. **Agent-Ops Layer** — Claude agent runtime; issues commands but never holds keys. (Prompt 22 owns internals.)
7. **Config & Secrets Layer** — Secret Manager + param store. (Prompts 15/11 own internals.)
8. **CI/CD & Release** — build, test, promote. (Prompt 19 owns internals.)

For each container: state clearly whether it runs on Cloud Run / CE / Cloud Run Jobs /
Vertex AI VM / external (this informs §6.3).

---

### 6.3 Compute-Substrate Decision Matrix

**This is the central architectural artifact.** Produce a scored comparison table and a
narrative recommendation.

#### 6.3.1 Options under evaluation

| ID | Option | Description |
|----|--------|-------------|
| A | **Cloud Run always-on** | Cloud Run service with `min-instances ≥ 1` and CPU always allocated (not throttled). Each worker is a separate Cloud Run service or a single multi-worker service. |
| B | **Compute Engine Managed Instance Group (MIG) + process supervisor** | One or more e2-micro/e2-small VMs in a regional MIG; a process supervisor (systemd or supervisord) hosts multiple worker processes on each VM. |
| C | **Cloud Run Jobs** | Cloud Run Jobs for periodic/batch execution. Each job invocation is one worker run. |

Do NOT evaluate GKE (locked out by D5).

#### 6.3.2 Scoring rubric

Score each option 1–5 (5 = best) on each dimension. Provide a brief rationale per cell.
Produce this exact table:

| Dimension | Weight | Option A: Cloud Run always-on | Option B: CE MIG + supervisor | Option C: Cloud Run Jobs |
|-----------|--------|-------------------------------|-------------------------------|--------------------------|
| **COST** at pilot scale ($100–$1k capital, ≤10 always-on workers) | 30% | (score + rationale) | (score + rationale) | (score + rationale) |
| **LATENCY / cold-start** — can it maintain a long-lived HL WebSocket with no cold-start gap? | 25% | | | |
| **RELIABILITY** — crash recovery, WS reconnect, zonal failure resilience | 20% | | | |
| **MANAGEMENT / ops effort** for a solo engineer | 25% | | | |
| **Weighted total** | 100% | (compute) | (compute) | (compute) |

#### 6.3.3 Long-lived-WebSocket constraint analysis

Write a dedicated paragraph explaining:
- Why Hyperliquid market data and fill notifications require a persistent WebSocket
  connection (reconnect latency, state re-sync cost, missed-event risk during strategy
  decision window).
- Why naive scale-to-zero (Cloud Run default, Cloud Run Jobs) **disqualifies** those
  options unless the constraint is explicitly mitigated.
- What mitigation would look like for Options A and C (so the comparison is fair).
- Conclude with which option(s) satisfy the constraint natively and which require
  architectural workarounds.

#### 6.3.4 Recommendation

State your recommended option. Include:
1. The recommended option ID (A, B, or C).
2. A 3–5 sentence rationale covering cost, WS constraint, ops simplicity.
3. Explicit statement of what would cause you to revisit the recommendation (e.g.
   "if capital grows past $10k and >20 workers are needed, re-evaluate B for
   density economics").
4. One-sentence note on how the recommendation changes the container map in §6.2.

---

### 6.4 Worker Packing Model

Define how strategy×symbol workers are physically packed onto compute:

Produce a **comparison table** of two packing models:

| Model | Description | Pro | Con | Cost at 10 workers | Cost at 30 workers |
|-------|-------------|-----|-----|--------------------|--------------------|
| **One-worker-per-instance** | Each worker is its own isolated Cloud Run service / VM instance. | | | | |
| **Multi-tenant process host** | One instance runs a supervisor that spawns N worker processes (like a bot manager). | | | | |

Then answer these questions explicitly:
- Which model do you recommend for the pilot (≤10 workers)?
- At what worker count does the other model become attractive?
- How does the recommended model interact with the substrate decision from §6.3?
- Where does per-worker isolation matter most (crash blast-radius, resource limits,
  secret isolation, per-worker kill-switch)?
- What is the **minimum footprint** configuration (single VM or single service running
  all workers) and when is it acceptable?

---

### 6.5 Data-Flow Diagram

Produce an ASCII data-flow diagram covering the full lifecycle spine (context pack §3):

```
DATA INGESTION → STRATEGY SIGNAL → RISK GATE → ORDER EXECUTION → RECONCILE
      │               │                │               │
      └───────────────┴────── TELEMETRY / OBSERVABILITY SINK ──────────┘
```

For each arrow in the diagram label:
- The **interface contract ID** it carries (from context pack §6 registry, e.g.
  `IF-MARKETDATA-EVENT`, `IF-SIGNAL-SCHEMA`, `IF-ORDER-REQUEST`, etc.).
- Whether the boundary is **synchronous** (in-process call / blocking RPC) or
  **asynchronous** (Pub/Sub, queue, event bus, fire-and-forget).
- Approximate **latency budget** contribution toward the 500 ms end-to-end target
  (OQ-8).

Then produce a **state-residency table** for the three key live-state objects:

| State object | Where it lives (primary) | Where it lives (replica/cache) | Source of truth | Owner prompt |
|-------------|--------------------------|-------------------------------|-----------------|--------------|
| Open positions | | | Hyperliquid on-chain | 12 / 14 |
| In-flight orders | | | | 14 |
| Param versions | | | | 12 / 21 |
| Worker liveness | | | | 17 |

---

### 6.6 Failure Domains & Blast Radius

Produce a **failure scenario table**. For each scenario, state:
- What fails.
- Which components are affected.
- Whether the impact is **contained** (blast radius limited) or **cascading**.
- What the degraded-mode behavior should be (e.g. "stop accepting new signals,
  hold open positions, alert Paul").
- Recovery action (automated vs manual).

Required scenarios to cover (add more if architecturally significant):

| # | Failure scenario | Affected components | Blast radius | Degraded-mode behavior | Recovery |
|---|-----------------|---------------------|--------------|------------------------|----------|
| F1 | Single strategy worker crashes | | | | |
| F2 | Market-data WebSocket drops | | | | |
| F3 | HL exchange unreachable (mainnet outage) | | | | |
| F4 | Risk gate service/process crashes | | | | |
| F5 | Global kill-switch triggered (daily loss limit hit) | | | | |
| F6 | GCP zone failure (if single-zone) | | | | |
| F7 | Secret Manager unavailable at startup | | | | |
| F8 | BQ / GCS telemetry sink unavailable | | | | |
| F9 | Agent-ops layer issues a bad command (bug in agent) | | | | |

Then state the **RTO and RPO targets** for the pilot:
- **RTO** (Recovery Time Objective): maximum acceptable downtime per incident before
  trading resumes.
- **RPO** (Recovery Point Objective): maximum acceptable data loss (missed ticks,
  missed fills) per incident.
- Justify these numbers in the context of a $100–$1k capital pilot where downtime
  cost ≪ complexity cost.

---

### 6.7 Environment Topology

Describe the **dev / stage / prod** environment structure:

| Aspect | dev | stage | prod |
|--------|-----|-------|------|
| GCP resource suffix | `hlq-dev-*` | `hlq-stage-*` | `hlq-prod-*` |
| HL endpoint | testnet | testnet | mainnet |
| Capital deployed | $0 (no live capital) | $0 (paper or testnet) | $100–$1k |
| Worker count | 1 (single symbol, for dev) | 1–3 (representative set) | up to `MAX_OPEN_STRATEGIES` |
| Secret Manager namespace | `hlq-dev-*` | `hlq-stage-*` | `hlq-prod-*` |
| Telemetry destination | (fill in) | (fill in) | `hlq_telemetry` BQ dataset |
| Agent autonomy | (fill in — agents may be more aggressive in dev) | (fill in) | bounded by autonomy rule §4 |
| Promotion gate | — | backtest pass (prompt 20) | testnet validation pass (prompt 20) |
| Notes | | | |

Also state: what is the **minimum viable dev environment** Paul can spin up in under
30 minutes to test a new strategy worker end-to-end without touching prod?

---

### 6.8 Non-Functional Requirements (Pilot)

Produce a binding NFR table for the pilot phase. Each NFR must have a measurable target,
a rationale grounded in trading context, and an owning prompt that will specify how it
is measured.

| NFR ID | Attribute | Target | Rationale | Measured by (prompt) |
|--------|-----------|--------|-----------|----------------------|
| NFR-01 | Availability (per worker) | ≥ 99.0% per calendar month | Allows ~7h downtime/month; DC strategy signals on minute-timescale so brief gaps are acceptable; HA overkill at pilot capital | 17 |
| NFR-02 | Data-to-order latency (p99) | < 500 ms end-to-end | DC strategies are not HFT; sub-second is the bar; market orders have no price-sensitivity to ms-level timing | 17 |
| NFR-03 | Infrastructure cost ceiling | < $50 USD/month | At $100–$1k capital, infra cost must be < 5% of max capital/month | 11 |
| NFR-04 | Mean Time to Recovery (MTTR) per worker crash | < 5 minutes (automated) | Supervisor restart or Cloud Run restart policy; human alert if > 5 min | 17 |
| NFR-05 | State recovery after restart | Reconcile with HL within 60 s of restart | HL is source of truth; worker must re-sync open positions before placing new orders | 14 |
| NFR-06 | Kill-switch latency | < 10 s from trigger to all-orders-cancelled | Hard safety requirement; agent or human triggers must materialize as cancelled orders fast | 16 |
| NFR-07 | Secret rotation downtime | Zero downtime | Workers read secrets at startup and on rotation signal; no restart required | 15 |

Add any additional NFRs you identify as architecturally binding. Mark each as
**PILOT** or **PRODUCTION** to distinguish what must hold now vs later.

---

### 6.9 Component-to-Owning-Prompt Traceability Table

Every component box or container you named in §6.1–§6.2 must appear here. This is the
navigation aid for Paul and downstream agents: "I want to spec component X — which
prompt do I run?"

| Component / container | Brief description | Owning prompt | Interface contracts it produces | Interface contracts it consumes |
|-----------------------|-------------------|--------------|--------------------------------|--------------------------------|
| Market-Data Service | | 13 | `IF-MARKETDATA-EVENT`, `IF-TELEMETRY-EVENT` | — |
| Strategy Worker Runtime | | 12 | `IF-SIGNAL-SCHEMA` | `IF-MARKETDATA-EVENT`, `IF-SECRET-REF` |
| Risk Gate | | 16 | `IF-GATE-DECISION`, `IF-KILLSWITCH` | `IF-SIGNAL-SCHEMA`, `IF-ORDER-REQUEST` |
| Order Execution Service | | 14 | `IF-ORDER-REQUEST` | `IF-GATE-DECISION`, `IF-SECRET-REF` |
| Telemetry / Observability Sink | | 17 | `IF-TELEMETRY-EVENT`, `IF-METRIC-NAME` | — |
| Agent-Ops Layer | | 22 | `IF-AGENT-ACTION` | `IF-GATE-DECISION`, `IF-KILLSWITCH`, `IF-METRIC-NAME` |
| Config & Secrets Layer | | 15 | `IF-SECRET-REF` | — |
| CI/CD & Release | | 19 | `IF-DEPLOY-ARTIFACT` | — |
| GCP Infrastructure | | 11 | — | `IF-DEPLOY-ARTIFACT`, `IF-SECRET-REF` |
| Dashboards | | 18 | — | `IF-METRIC-NAME`, `IF-TELEMETRY-EVENT` |
| Verification / Promotion | | 20 | `IF-PROMOTION-GATE` | `IF-DEPLOY-ARTIFACT`, `IF-GATE-DECISION` |
| Param Tuning | | 21 | — | `IF-EVAL-RESULT`, `IF-METRIC-NAME`, `IF-PROMOTION-GATE` |
| Agent Roles & Autonomy | | 22 | `IF-AGENT-ACTION` | all gates |
| Agent Skills & Plugins | | 23 | — | `IF-AGENT-ACTION` |
| Evaluations | | 24 | `IF-EVAL-RESULT` | `IF-PROMOTION-GATE`, `IF-AGENT-ACTION` |

Extend this table with any additional components you identify (e.g. a shared Pub/Sub
bus, a reconciliation poller, a parameter config store).

---

## 7. Interface contracts you own

You own the **seed row** for `IF-DEPLOY-ARTIFACT`. Fill in enough detail to unblock
downstream consumers (prompt 10 → 11 → 19). Prompt 19 will finalize the fields; you
establish the structure.

Append this row to context pack §6 (do not touch other rows):

```
| `IF-DEPLOY-ARTIFACT` | 10 (seed) / 19 (final) | 11, 22 | SEED | Container image tag scheme: `gcr.io/derivatives-417104/hlq-worker:<git-sha>[-<env>]`; release metadata includes: image_tag, git_sha, strategy_modules_hash, promoted_by (human|agent), promotion_timestamp, env (dev|stage|prod). Prompt 19 to finalize schema. |
```

After writing the spec, update the status in context pack §6 from `TBD` to `SEED` for
this row. Do NOT change other rows.

---

## 8. Acceptance criteria (definition of done)

The spec is complete when Paul can answer **yes** to every item below:

- [ ] **C4 diagrams present**: context diagram and container diagram both exist, all
      boxes labeled with name + owner prompt + lifecycle stage.
- [ ] **Substrate matrix complete**: all three options (A, B, C) scored on all four
      dimensions with rationale per cell; weighted totals computed; recommendation
      stated with rationale and revisit conditions.
- [ ] **Long-lived WebSocket constraint explicitly addressed**: paragraph present,
      scale-to-zero disqualification stated, mitigation path for each option
      described, conclusion clear.
- [ ] **Worker packing model decided**: comparison table present, recommendation
      stated, worker-count thresholds for model switch stated.
- [ ] **Data-flow diagram complete**: every arrow labeled with contract ID and
      sync/async boundary; latency budget allocated; state-residency table filled.
- [ ] **All 9 failure scenarios present** in the failure table; RTO/RPO targets stated
      and justified.
- [ ] **Environment topology table complete** (dev/stage/prod rows fully filled);
      minimum viable dev environment procedure stated.
- [ ] **NFR table complete**: all 7 baseline NFRs present with measurable targets;
      additional NFRs added if architecturally binding.
- [ ] **Traceability table complete**: every component/container box maps to an owning
      prompt; no orphan components.
- [ ] **`IF-DEPLOY-ARTIFACT` seed row registered** in context pack §6 with status
      `SEED`; no other registry rows modified.
- [ ] **Open questions resolved or explicitly flagged `@paul`**: no silent assumptions.
- [ ] **No non-goals violated**: spec does not design internals of domains owned by
      prompts 11–24.

---

## 9. Handoff

### Downstream consumers of spec 10

| Prompt | Relationship | What it needs from your spec |
|--------|-------------|-------------------------------|
| **15** key-management-security (Tier 1, runs in parallel) | Peer | Container topology and substrate decision inform which IAM bindings and workload-identity patterns apply (e.g. Cloud Run service account vs VM service account). |
| **11** gcp-provisioning-iac (Tier 2) | Direct consumer | Container map (§6.2), substrate recommendation (§6.3.4), worker packing model (§6.4), environment topology (§6.7), NFR cost ceiling (NFR-03). Needs these before provisioning resources. |
| **12** strategy-runtime-framework (Tier 2) | Direct consumer | Worker packing model (§6.4), state-residency decisions (§6.5), compute substrate, per-worker isolation model. |
| **13** market-data-ingestion (Tier 2) | Direct consumer | Whether market data is a shared service or per-worker (OQ-4 default), substrate for the ingestion container, fan-out topology. |
| **14** order-execution-layer (Tier 2) | Direct consumer | Substrate decision, failure domain analysis (F3, F5, F8), state-residency for in-flight orders, RTO/RPO targets. |
| **19** cicd-release (Tier 3) | Consumer | `IF-DEPLOY-ARTIFACT` seed, environment topology, container image scheme. Finalizes the contract. |
| **22** agent-roles-responsibilities (Tier 4) | Consumer | Agent-ops layer placement (OQ-10), blast-radius analysis, which actions require human gate vs autonomous. |

### One-paragraph summary for downstream agents

> Spec 10 establishes the whole-system component boundary map at C4 context and
> container levels, scores three compute substrates (Cloud Run always-on, CE MIG +
> process supervisor, Cloud Run Jobs) against the long-lived-WebSocket constraint and
> the $100–$1k pilot economics, and makes a binding recommendation. It defines how
> up to 10 strategy×symbol workers are packed onto compute, how live state (positions,
> in-flight orders, param versions) is distributed, and where each synchronous vs
> async boundary falls in the data-flow. It sets the failure-domain blast-radius
> analysis, RTO/RPO targets, environment topology (dev/stage/prod), and non-functional
> requirements (availability ≥99%, latency <500ms, cost <$50/month). Every component
> box is traced to an owning downstream prompt. The `IF-DEPLOY-ARTIFACT` contract is
> seeded here. Feed this spec as context when running prompts 11, 12, 13, 14, 15, 19,
> and 22.
