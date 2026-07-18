# 19 — CI/CD & Release

> **Prompt for a consuming agent.** You will read this file and produce one production spec:
> `trading-agent/docs/production/specs/19-cicd-release.md`.
> Before doing anything else, read `trading-agent/docs/production/01-shared-context-pack.md`
> IN FULL. That file wins every disagreement.

---

## 1. Role & mission

You are the **CI/CD & Release engineer** for the Hyperliquid trading system.
Your single deliverable is a complete, implementation-ready spec that covers every stage of
the software delivery pipeline: code change → automated test gates → container build →
artifact registry → deployment to stateful long-lived trading workers → canary validation →
rollback, for a solo operator (Paul) running on GCP.

This spec defines:
- A **pipeline topology** choosing and justifying Cloud Build vs GitHub Actions for a
  solo GCP-native engineer, with triggers for PR checks, main-branch merges, and release tags.
- **Test gates** that are fail-closed and block merge/deploy: lint, type-check, unit tests,
  integration tests against Hyperliquid TESTNET, and a **backtest regression gate** that
  prevents a strategy change from silently degrading key metrics beyond tolerance.
- **Build and artifact** conventions: container image construction, Artifact Registry push,
  and the final definition of `IF-DEPLOY-ARTIFACT` (image tag scheme + release metadata).
- A **deployment strategy** designed for long-lived stateful trading workers that hold open
  positions and maintain WebSocket connections — the hardest part of the spec.
- A **canary rollout** pattern: new image to one symbol/small capital first, with auto-promote
  or auto-rollback based on metric gates from prompt 17.
- A **one-command rollback** procedure that handles in-flight orders and open positions.
- **Environment promotion**: dev → stage (testnet) → prod (mainnet pilot), gated by the
  verification criteria owned by prompt 20 (`IF-PROMOTION-GATE`).
- **Secrets hygiene** in CI: no mainnet keys in pipelines; testnet keys only for integration
  tests; coordination with prompt 15 (`IF-SECRET-REF`).
- **Branch and release strategy** appropriate for a solo developer.

This spec does NOT provision GCP infrastructure (prompt 11 owns Terraform). It does NOT
define what constitutes a passing promotion (prompt 20 owns `IF-PROMOTION-GATE`). It does
NOT define risk gates or kill-switch logic (prompt 16 owns those). It references all of these
by contract ID and defers to their owners.

---

## 2. Required reading

Before writing the spec, read:

1. `trading-agent/docs/production/01-shared-context-pack.md` — ALL of it. Particularly:
   - §2 locked decisions (D5 no-GKE, D6 substrate comparison, D8 secrets, D10 project,
     D12 GitHub + Cloud Build and/or GitHub Actions).
   - §5 naming conventions — `hlq-<env>-<component>`, `HLQ_` env var prefix, image name.
   - §6 Interface Contract Registry — you finalize `IF-DEPLOY-ARTIFACT`; you consume
     `IF-SECRET-REF` (15), `IF-PROMOTION-GATE` (20), `IF-METRIC-NAME` (17).
   - §8 ownership map — your boundary is CI/CD and release. IaC → 11. Promotion criteria → 20.
2. Upstream specs (Tier 1–2) when they exist: specs/10, 11, 15.
   If a spec does not yet exist, use these fallback facts:
   - **10 (architecture):** compute substrate TBD (Cloud Run always-on vs CE MIG); workers
     are long-lived WebSocket processes, identity `worker/<strategy>/<symbol>/<env>`.
     D6 states the substrate comparison is open — your spec must work for BOTH options.
   - **11 (IaC):** GCP project `derivatives-417104`, region `us-central1`; Terraform modules
     in `terraform/modules/<component>`, state per env. Artifact Registry is provisioned here.
   - **15 (keys):** Secret Manager; `IF-SECRET-REF` defines secret naming
     `hlq-<env>-<purpose>` and workload-identity access pattern. No secrets in CI logs.
     Testnet keys only in CI integration tests; mainnet keys NEVER touch CI runners.
3. The existing codebase conventions (UV workspace monorepo, Python 3.11, package
   `hyperliquid-trading-bot`):
   - `make test-trading` — unit tests for the trading agent.
   - `make test-adaptive` — 50 DC Adaptive strategy tests.
   - `make backtest symbol=HYPE threshold=0.02 days=7` — single backtest.
   - `make backtest-sweep symbol=HYPE days=14` — parameter sweep (1,296 combos).
   - `make validate-bot` — config validation only.
   - `uv sync` — install all workspace dependencies.
   - `uv run --package hyperliquid-trading-bot <cmd>` — run in package context.
   - Existing test coverage threshold: 80% minimum (enforced for `pipelines/`; extend to
     `trading-agent/` in this spec).
   - `Makefile` is the canonical command surface; CI must call `make` targets, not raw
     commands, so refactors inside Makefile don't require CI changes.

---

## 3. Locked decisions (must honor, do not relitigate)

| Ref | Decision |
|-----|----------|
| D2  | Agents autonomous inside risk envelope; any deploy that would breach the envelope requires human gate (e.g. releasing a config that raises `MAX_LEVERAGE` above the locked ceiling requires Paul's explicit approval). |
| D5/D6 | No GKE. Compute substrate is Cloud Run (always-on) or CE MIG — BOTH must be addressable by the deploy spec since the choice is made in prompt 10. |
| D7  | Pilot capital $100–$1,000, ≤2%/day max loss. Canary thresholds must be calibrated to this scale; a single bad canary trade must not breach the daily-loss gate. |
| D8  | GCP Secret Manager; secrets never appear in CI logs, artifact layers, or env files committed to git. Mainnet API keys NEVER in CI environment. |
| D10 | GCP project `derivatives-417104`, region `us-central1`. Discover at runtime; do not hardcode. |
| D11 | Mainnet execution; testnet for all automated validation. |
| D12 | Repo host GitHub; CI on GCP Cloud Build and/or GitHub Actions — this spec makes the final choice with justification (see OQ1). |
| §5  | Image name: `hlq-worker` (finalize tag scheme in `IF-DEPLOY-ARTIFACT`). Registry: GCP Artifact Registry. Env naming: dev/stage/prod. |

---

## 4. Scope & non-goals

**IN SCOPE (you own this):**
- CI/CD pipeline topology, tool choice (Cloud Build vs GitHub Actions), trigger definitions.
- All test gates: lint, type-check, unit, integration (testnet), backtest regression.
- Container image build process, multi-stage Dockerfile requirements, layer hygiene.
- Artifact Registry push, image tag scheme, release metadata — final `IF-DEPLOY-ARTIFACT`.
- Deployment strategy for long-lived stateful workers (drain, hand-off, rollover semantics).
- Canary rollout: scope, metric gates, promote/rollback thresholds.
- Rollback procedure: one-command revert, open-position handling on rollback.
- Environment promotion flow: dev → stage → prod, gating on `IF-PROMOTION-GATE`.
- Secrets hygiene in CI/CD pipelines.
- Branch and release strategy (trunk-based vs gitflow; tag conventions).
- BQ schema migration step in the build pipeline (referenced by prompt 17 §6.7.3).

**EXPLICIT NON-GOALS:**
- Provisioning GCP resources (Artifact Registry, Cloud Run services, VMs) → prompt 11 owns
  Terraform. This spec references those resources; it does not create them.
- Defining what "passing" means for a backtest regression or promotion → prompt 20 owns
  `IF-PROMOTION-GATE`. This spec wires the gate call into the pipeline; it does not define
  the pass/fail criteria.
- Risk gate logic or kill-switch semantics at runtime → prompt 16.
- Observability metric definitions → prompt 17. This spec emits deploy lifecycle events; it
  references `IF-METRIC-NAME` by name and does not extend it.
- IAM role definitions or secret rotation runbooks → prompt 15. This spec states which
  identities CI jobs must run as; prompt 15 defines those identities.
- Strategy parameter tuning or promotion decisions (which params to run next) → prompt 21.
- Agent role definitions or autonomy boundaries → prompt 22.

---

## 5. Open questions & defaults

For each question, use the stated default unless Paul has updated the context pack or upstream
specs. Flag anything genuinely unresolvable with `@paul` in §6.9 — do not block.

| # | Question | Default to use |
|---|----------|----------------|
| OQ1 | **Cloud Build vs GitHub Actions?** | **Cloud Build** (default). Rationale: native GCP ADC authentication to Artifact Registry and Secret Manager with no extra credential injection; tighter integration with Cloud Run/CE deploy commands; Pub/Sub triggers for agent notification (prompt 23); no per-minute billing surprise for a solo engineer at low commit frequency. GitHub Actions is cheaper for pure compute if billing becomes a concern — flag the crossover in the spec. Document the cost comparison so Paul can revisit. |
| OQ2 | **Deploy trigger for prod: auto or manual approve?** | **Manual approve for prod** (Cloud Build approval gate or GitHub Environments "required reviewers" set to Paul). Dev and stage are auto-triggered on push/merge. The approval gate creates an audit trail which is useful for a regulated trading system. |
| OQ3 | **Strategy config: baked into image or mounted at runtime?** | **Mounted at runtime** (default): YAML bot configs in `trading-agent/bots/` are stored in GCS (`gs://hlq-{env}-configs/bots/`) and mounted into the container via an entrypoint download step, or passed as Secret Manager secrets for sensitive fields. Rationale: hot config changes without image rebuild; configs are not part of `IF-DEPLOY-ARTIFACT`'s immutability contract. Bake only the code + dependencies into the image. |
| OQ4 | **Backtest regression gate: blocking or advisory?** | **Blocking** (default): a strategy change that degrades net P&L below tolerance, or drops win rate below threshold, must not merge to main. Advisory-only is insufficient for a live money system. The tolerance thresholds are defined by prompt 20 (`IF-PROMOTION-GATE`); this spec wires the call. |
| OQ5 | **Integration test scope against testnet: full order round-trip or read-only?** | **Full round-trip against testnet** (default): place a small order, confirm fill, cancel/close. Testnet keys (stored in Secret Manager `hlq-dev-apiwallet-*`) are injected into the CI job via workload identity. Mainnet keys are NEVER injected. |
| OQ6 | **Canary scope: one symbol, one env, fixed duration?** | **One symbol (HYPE), stage env (testnet initially, then prod-canary sub-account), 24-hour window** (default). The canary sub-account on prod uses a small capital allocation (floor: 10% of `PILOT_CAPITAL_USD` or $10 minimum). Auto-rollback if any metric gate from prompt 17 fires: `daily_loss_warn`, `reconciliation_drift_high`, or `order_error_spike`. |
| OQ7 | **Image base: slim Python or distroless?** | **`python:3.11-slim`** (default). Distroless reduces attack surface but complicates debugging; slim is a reasonable pilot trade-off. Switch to distroless in a hardening pass. |
| OQ8 | **Test coverage threshold for trading-agent?** | **80% minimum** (matches existing `pipelines/` threshold). Enforced by `pytest --cov` with `--cov-fail-under=80`. |
| OQ9 | **BQ schema migration timing?** | Run as a dedicated Cloud Build step before the deploy step (not after). Migrations are backward-compatible ADD COLUMN operations (as specified in prompt 17 §6.7.3); running pre-deploy ensures the new schema is live before any worker emitting new fields starts. |
| OQ10 | **Branch strategy: trunk-based or gitflow?** | **Trunk-based** with short-lived feature branches (default). Solo engineer → gitflow overhead is not justified. Branches merge to `main` via PR; releases are tagged `v<major>.<minor>.<patch>`. The current branch `feat/dc-vol-adaptive` is an example of the short-lived pattern. |
| OQ11 | **Rollback: does it close open positions?** | **No auto-close on rollback** (default). Rollback restores the previous image and config; the worker restarts and reconnects to HL, where the existing open position is discovered via reconciliation (prompt 14 `IF-ORDER-REQUEST`). The position is NOT flattened automatically unless the global kill-switch (`IF-KILLSWITCH`) was already triggered. Flag `@paul OQ-19-A` for confirmation since this is a money-at-risk decision. |

---

## 6. Spec skeleton to fill

> This is the exact set of headings and tables your output spec must contain.
> Fill every section completely. Do not skip or rename headings.
> "TBD" is not acceptable in the final spec — use the defaults from §5 if uncertain.

---

### 6.1 Pipeline topology

#### 6.1.1 Tool choice and justification

State clearly: **Cloud Build** (default per OQ1) or a justified alternative. The spec must
include a **comparison table** with at minimum these dimensions:

| Dimension | Cloud Build | GitHub Actions | Winner (justify) |
|-----------|-------------|----------------|-----------------|
| GCP credential injection | | | |
| Artifact Registry auth | | | |
| Cost at low commit frequency (estimate $/month) | | | |
| Trigger flexibility (PR, push, tag, Pub/Sub, manual) | | | |
| Secret Manager integration | | | |
| Deploy to Cloud Run / CE from CI | | | |
| Audit trail | | | |
| Solo-engineer ops burden | | | |

After the table, state the **final decision** and any scenario under which Paul should
switch (e.g. if commit frequency grows above X/day, GitHub Actions becomes cheaper because...).

#### 6.1.2 Trigger matrix

Produce a table of every CI/CD trigger. Each row must specify: event, branch/tag filter,
pipeline(s) invoked, gates run, and outcome on failure.

| Trigger event | Branch/tag filter | Pipeline(s) | Gates included | On failure |
|---------------|-------------------|-------------|----------------|------------|
| Pull request opened/updated | any non-main branch | pr-checks | lint, type-check, unit tests, backtest regression (advisory on PR, blocking on merge) | Block merge |
| Push to `main` | main | ci-main | lint, type-check, unit tests, integration (testnet), backtest regression (blocking), build+push image | Block deploy |
| Release tag pushed | `v*.*.*` | ci-release | full gate suite + canary deploy to stage | Block promote to prod |
| Manual trigger (Cloud Build console or `gcloud builds submit`) | any | ci-manual | configurable subset | Configurable |
| Pub/Sub message from agent (prompt 23) | N/A | ci-agent-deploy | unit tests + build + deploy to dev | Alert on failure |

For every pipeline name, define whether it lives as a `cloudbuild.yaml` file or a GitHub
Actions workflow `.yml` file, and its path in the repo.

#### 6.1.3 Pipeline definitions (skeleton — one per pipeline)

For each pipeline named in §6.1.2, specify the ordered list of steps, the step image/tool,
and the `make` target or command. Show the structure as a YAML skeleton (not full YAML —
show the step names and commands; the full YAML is implementation detail). Example pattern:

```
# ci-main pipeline steps:
1. setup        — uv sync
2. lint         — make lint (or: uv run ruff check / mypy)
3. unit-tests   — make test-trading && make test-adaptive
4. coverage     — pytest --cov --cov-fail-under=80
5. int-tests    — make test-integration-testnet  (inject HLQ_TESTNET_KEY from Secret Manager)
6. backtest-reg — make backtest-regression  (see §6.2)
7. build        — docker build (see §6.4)
8. push         — docker push to Artifact Registry (see §6.4)
9. bq-migrate   — make bq-migrate  (backward-compatible DDL; see §6.7 / prompt 17 §6.7.3)
10. deploy-dev  — make deploy-dev  (auto; no approval)
11. deploy-stage — make deploy-stage (auto; testnet workers)
```

The spec must also describe how the `pr-checks` pipeline differs (no build/push/deploy steps;
backtest regression is advisory not blocking on PR, becomes blocking at merge).

---

### 6.2 Test gates (fail-closed)

Define every test gate that can block a merge or deploy. For each gate:

| Gate name | What it checks | Tool / make target | Blocking? | Scope (PR / merge / release) |
|-----------|---------------|-------------------|-----------|------------------------------|

**Required gates (minimum — add more as needed):**

1. **lint**: Code style + import order. Tool: `ruff` (or existing linter in codebase). Make
   target: define `make lint` if not present. Blocks: PR merge.
2. **type-check**: Static type correctness. Tool: `mypy` (strict mode on `trading-agent/src/`).
   Make target: `make type-check`. Blocks: PR merge.
3. **unit-tests**: All unit tests pass, coverage ≥ 80%. `make test-trading && make test-adaptive`.
   Blocks: PR merge AND main push.
4. **integration-testnet**: Place → fill → cancel round-trip on Hyperliquid testnet. Uses
   testnet API key from Secret Manager `hlq-dev-apiwallet-*`. Make target: `make test-integration-testnet` (new target — spec must define what it runs). Blocks: main push AND release.
5. **backtest-regression**: Strategy change must not degrade key metrics beyond tolerance.
   Make target: `make backtest-regression`. Blocks: main push AND release (advisory on PR).

#### 6.2.1 Backtest regression gate — detailed spec

This gate is the hardest to specify correctly. The consuming agent must define:

- **Trigger condition**: runs whenever any file in `trading-agent/src/strategies/` or
  `trading-agent/src/backtesting/` is changed. SKIP for pure doc or config changes (use
  git diff path filter in Cloud Build `includedFiles` / `ignoredFiles`).
- **Baseline**: a frozen reference result stored in `trading-agent/tests/regression/backtest_baseline.json`. Format: `{ "symbol": "HYPE", "days": 7, "threshold": 0.02, "metrics": { "net_pnl_usd": X, "win_rate": Y, "profit_factor": Z, "max_drawdown_pct": W } }`. The baseline is updated intentionally (with a separate PR that only updates the baseline, not strategy code) — never auto-updated by CI.
- **Tolerance thresholds**: reference `IF-PROMOTION-GATE` (prompt 20) for the canonical
  criteria. As a fallback default before prompt 20's spec exists, use:
  - `net_pnl_usd` must not drop more than 20% below baseline.
  - `win_rate` must not drop more than 5 percentage points below baseline.
  - `profit_factor` must not drop below 1.0 (i.e. must remain profitable).
  - `max_drawdown_pct` must not increase more than 50% above baseline.
- **Failure output**: on gate failure, the CI step must emit a structured JSON diff showing
  baseline vs actual for every metric, and the pass/fail verdict. This output is surfaced
  in the PR comment and in the Cloud Build log.
- **Fast path**: `make backtest-regression` runs a 7-day single-symbol backtest (not the
  1,296-combo sweep) using the baseline params. Target runtime: < 5 minutes on a Cloud Build
  `e2-standard-2` machine.
- **Cross-reference**: explicitly note that the full sweep (`make backtest-sweep`) is run
  manually by Paul or by the retune agent (prompt 21), NOT in CI. The regression gate is a
  smoke test, not an optimization run.

---

### 6.3 Secrets hygiene in CI

State every secret involved in CI/CD and how it is handled:

| Secret name (Secret Manager) | Purpose | CI context where injected | Injected how | Present in logs? |
|-------------------------------|---------|--------------------------|--------------|-----------------|

**Mandatory rules (non-negotiable):**
1. **Mainnet API keys NEVER in CI.** If a step requires mainnet access, it is a manual
   step performed by Paul outside the pipeline (e.g. the final prod deploy is triggered by
   Paul pressing "Approve" in Cloud Build console, but the actual deploy step runs as
   workload identity with no mainnet key in the env).
2. **Testnet keys in CI** only via Secret Manager, injected at step level (not job level),
   with minimum lifetime scope. Reference `IF-SECRET-REF` (prompt 15) for the naming scheme.
3. **No secrets in image layers.** The Dockerfile must not `COPY` any `.env` file or
   `ADD` credentials. Image build steps must not receive secret env vars.
4. **Log scrubbing:** Cloud Build logs that contain secret values must use the `secretEnv`
   mechanism (not plain `env`) so Cloud Build automatically redacts values from the log.
   Reference prompt 17's redaction rules (`IF-METRIC-NAME` / log redaction) for consistency.
5. **Audit log**: every Secret Manager access in CI is automatically logged via Cloud Audit
   Logs. State that this audit trail should be monitored per prompt 17's
   `secret_access_anomaly` alert.

For the integration-testnet gate (§6.2 gate 5), provide the exact Cloud Build `secretEnv`
YAML pattern to inject the testnet key without exposing it in logs.

---

### 6.4 Build and artifact (`IF-DEPLOY-ARTIFACT` — FINALIZE HERE)

This section defines `IF-DEPLOY-ARTIFACT` in full. It is the authoritative definition that
prompts 10, 11, and 22 consume.

#### 6.4.1 Dockerfile requirements

The consuming agent must specify:
1. **Multi-stage build**: stage 1 (`builder`) uses `python:3.11-slim`, runs `uv sync --frozen`
   to produce a virtual-env layer; stage 2 (`runtime`) copies only the venv + source, does
   NOT include build tools or cache. This keeps the final image small and the attack surface
   minimal.
2. **Entrypoint**: `python -m trading_agent.main` (or the actual entry module — verify against
   codebase). The entrypoint downloads the bot config YAML from GCS (per OQ3) using workload
   identity ADC before starting the strategy loop.
3. **No secrets in image**: `.env` files, private keys, and `cloudbuild.yaml` are excluded via
   `.dockerignore`. The image is safe to push to a non-private registry (though it goes to
   a private Artifact Registry by default).
4. **Health endpoint**: the image must expose a minimal HTTP server on `HLQ_HEALTH_PORT`
   (default: `8080`) serving `/healthz` and `/readyz` (as specified by prompt 17 §6.6).
   This is required for both Cloud Run health checks and CE MIG autohealing.
5. **Config mounting**: the entrypoint accepts `HLQ_BOT_CONFIG_GCS_PATH` env var pointing to
   the GCS object for this worker's YAML config.

#### 6.4.2 Image tag scheme (the core of `IF-DEPLOY-ARTIFACT`)

State the complete tag scheme. The consuming agent must define:

```
Registry:   {region}-docker.pkg.dev/{project}/hlq-{env}-registry/hlq-worker
Tags:
  - {git-sha}               — immutable, primary tag, 7-char short SHA
  - {git-sha}-{env}         — e.g. abc1234-prod (env-stamped for traceability)
  - {release-tag}           — only on release builds (e.g. v1.2.3)
  - latest-{env}            — mutable convenience tag (never used for deploy; docs only)
```

**Deployment always uses the immutable `{git-sha}` tag.** Mutable tags (`latest-*`) are
documented-only and MUST NOT appear in deploy manifests or bot configs.

For `latest-{env}`, state explicitly that it is updated by CI as a convenience for debugging
(`docker pull hlq-worker:latest-dev`) but deploy commands reference only `{git-sha}`.

#### 6.4.3 Release metadata (baked into image)

Every image must contain a metadata file `/app/release.json` baked in at build time:

```json
{
  "git_sha": "<7-char sha>",
  "git_sha_full": "<40-char sha>",
  "git_ref": "<branch or tag>",
  "build_time_utc": "<ISO 8601>",
  "build_id": "<Cloud Build $BUILD_ID>",
  "python_version": "3.11",
  "uv_version": "<from uv --version>",
  "test_gate_results": {
    "lint": "pass|fail|skip",
    "type_check": "pass|fail|skip",
    "unit_tests": "pass|fail|skip",
    "coverage_pct": 0.0,
    "integration_testnet": "pass|fail|skip",
    "backtest_regression": "pass|fail|skip",
    "backtest_baseline_sha": "<sha of baseline file used>"
  },
  "strategy_configs_mounted": true,
  "env": "dev|stage|prod"
}
```

The consuming agent must specify:
- Which Cloud Build substitution variables (`$SHORT_SHA`, `$BUILD_ID`, `$BRANCH_NAME`)
  populate which fields.
- That `test_gate_results` is populated by each step writing a status file, and the build
  step aggregates them into `release.json` before the image push step.
- That `/app/release.json` is exposed by the `/healthz` endpoint (`{"status":"alive",
  "release": <contents of release.json>}`) so operators can confirm what version is running.

#### 6.4.4 Artifact Registry details

- **Repository name**: `hlq-{env}-registry` (provisioned by prompt 11 IaC).
- **Cleanup policy**: keep the 10 most recent images per env; delete older untagged digests
  after 30 days. Define the cleanup policy config (Artifact Registry supports lifecycle rules).
- **Image scanning**: enable Artifact Analysis (Container Scanning API) on push. Spec must
  state what happens on a CRITICAL vulnerability: advisory (log + alert) for pilot; blocking
  deploy for hardened prod (flag this as a future state, default: advisory).

---

### 6.5 Deployment strategy for stateful long-lived workers

This is the architecturally distinctive section. Trading workers are NOT stateless HTTP
services — they hold WebSocket connections, track in-flight orders, and may have open
positions. A naive restart mid-trade risks a double-entry or orphaned position.

#### 6.5.1 Options comparison

The spec must compare the following options. For each, state: mechanism, pros, cons, and
suitability for this system (solo engineer, pilot capital, 1–N workers per env).

**Option A — Rolling deploy with graceful drain (recommended default)**
- Signal the running worker to enter "drain" mode: stop accepting new DC events → let any
  open signal complete → wait for the position to close or reach a safe checkpoint.
- After drain, stop the container, start the new one.
- Risk: drain timeout; if the market doesn't cooperate, the worker may hold a position
  indefinitely. Mitigate with a `HLQ_DRAIN_TIMEOUT_S` (default: 300s); after timeout, do
  NOT force-close — instead pause the strategy (no new entries) and deploy the new container
  in "hold-position-only" mode (monitor + exit existing, no new entries).
- Best for: Cloud Run (built-in graceful shutdown via SIGTERM → grace period).

**Option B — Blue-green with reconciliation**
- Spin up the new container (green) alongside the old (blue), both in "standby" mode.
- Blue transfers its position state to green via a shared state store (GCS or BQ), then
  hands off by stopping itself.
- Green validates the state matches HL's source of truth via reconciliation (`IF-ORDER-REQUEST`
  prompt 14), then resumes trading.
- Risk: state transfer complexity; dual containers briefly consuming resources.
- Best for: CE MIG where instances are more persistent.

**Option C — Maintenance-window deploy**
- Deploy only during a pre-defined low-activity window (e.g. 02:00–04:00 UTC; crypto trades
  24/7 but these hours are lower volatility for HYPE historically).
- Worker closes any open position before the window (strategy controlled: add a
  `HLQ_MAINTENANCE_FLATTEN` env flag that causes the worker to flatten and halt at a given
  UTC time).
- Simplest option; acceptable for pilot where downtime is recoverable.
- Risk: missing trades in the window; if the flatten fails, the window is missed.

**Recommendation and justification**: the spec must state a clear winner for the default
path. Suggested default: **Option A** (rolling drain) for Cloud Run, **Option C** (maintenance
window) as fallback for CE MIG or for complex multi-position scenarios. Option B is the long-
term target if workers grow in complexity but is over-engineered for pilot.

#### 6.5.2 In-flight order handling

Define the protocol for what happens to in-flight orders during a deploy:

1. **Detection**: on SIGTERM received, the worker calls `info.open_orders()` on HL.
2. **Safe states**: if no open orders and no open position — clean shutdown immediately.
3. **Open order present**: cancel it via `exchange.cancel_order()`, then shut down.
   If the cancel fails after N retries: log a CRITICAL event, emit to telemetry, do NOT
   shut down — instead stay alive until the order resolves (enter hold-only mode).
4. **Open position, no open order** (i.e. in a trade with trailing stop active): this is
   the canonical case. Do NOT close the position (that would be a strategy exit, not an
   operator action). Enter hold-only mode: maintain the WebSocket, track price, execute
   existing exit logic (stop / take-profit), block new entries. After the position closes,
   shut down cleanly.
5. **Timeout**: if hold-only mode runs longer than `HLQ_DRAIN_TIMEOUT_S` (default: 300s),
   emit WARNING to telemetry, notify Paul via alert (prompt 17 alerting table), and continue
   waiting. Do NOT auto-flatten unless the global kill-switch fires.

#### 6.5.3 WebSocket reconnection on deploy

State that on restart of the new container:
- The worker must re-establish its WebSocket subscription from scratch (no state
  carried across container restart via WS; the WS connection is process-scoped).
- The first action after WS connects is a reconciliation call to HL to discover any
  open position inherited from the previous worker incarnation.
- This reconciliation must complete before the strategy loop is entered (i.e. the readiness
  probe `/readyz` must return 200 only after reconciliation succeeds).
- Reference `IF-ORDER-REQUEST` (prompt 14) for the reconciliation API contract.

---

### 6.6 Canary rollout

Define the canary procedure in enough detail that an agent (prompt 22/23) could execute it
autonomously within the autonomy band (D2).

#### 6.6.1 Canary scope and trigger

- **Scope**: one symbol (`HYPE` by default, configurable via `HLQ_CANARY_SYMBOL`), stage
  env first (testnet), then prod-canary sub-account (e.g. a dedicated sub-account with
  `HLQ_CANARY_CAPITAL_USD` = 10% of `PILOT_CAPITAL_USD`, minimum $10).
- **Trigger**: automatically on every release tag build after the stage gates pass; or
  manually by Paul running `make canary-deploy release=v1.2.3`.
- **Duration**: 24 hours (configurable via `HLQ_CANARY_WINDOW_H`).

#### 6.6.2 Auto-promote criteria

After `HLQ_CANARY_WINDOW_H` hours, the canary is evaluated by a Cloud Build step or agent
loop that reads the metrics from prompt 17's `IF-METRIC-NAME`:

| Metric (from `IF-METRIC-NAME`) | Pass condition | Fail condition |
|-------------------------------|---------------|----------------|
| `hlq/trading/net_pnl_usd` (canary worker) | ≥ baseline pnl × (1 − tolerance) | < baseline pnl × (1 − tolerance) |
| `hlq/worker/up` | 1.0 throughout window | Any period of 0 longer than 5 min |
| `hlq/trading/daily_loss_pct` | Never exceeded `daily_loss_warn` threshold | Exceeded `daily_loss_warn` threshold |
| `hlq/execution/reconciliation_drift` | < 0.1 throughout | > 0.1 at any point |
| `hlq/execution/order_errors` rate | < 3/5min throughout | Spike detected |

Tolerances reference `IF-PROMOTION-GATE` (prompt 20) for the authoritative values.
The spec must state the fallback defaults to use before prompt 20's spec exists.

#### 6.6.3 Auto-rollback criteria

Any of the following trigger immediate auto-rollback during the canary window (these are
within the autonomy band — D2 — because they are fail-safe actions that reduce risk):

- `daily_loss_warn` alert fires (prompt 17 §6.5 item 3).
- `reconciliation_drift_high` alert fires.
- `order_error_spike` alert fires.
- `hlq/worker/up == 0` for > 5 consecutive minutes.

On auto-rollback: restore previous image (identified by `PREVIOUS_SHA` stored in a Cloud
Build substitution or GCS state file), execute the same graceful drain procedure as §6.5.2,
then deploy the previous image. Emit a `ROLLBACK` event to telemetry and alert Paul.

#### 6.6.4 Auto-promote procedure

On canary pass: the ops agent (or Paul, if manual) promotes by tagging the image
additionally with `{release-tag}-prod` and running `make deploy-prod release=<sha>`.
The prod deploy is subject to the manual approval gate (OQ2).

---

### 6.7 Rollback procedure

Define the one-command rollback in enough detail for Paul or an agent to execute it safely.

#### 6.7.1 Rollback command

```bash
make rollback env=prod release=<previous-git-sha>
# or equivalently:
make rollback env=prod  # uses PREVIOUS_SHA from gs://hlq-prod-release-state/current.json
```

The `rollback` Make target must:
1. Read the previous stable SHA from GCS state file `hlq-{env}-release-state/current.json`
   (updated on every successful deploy; format: `{"current_sha": "abc1234",
   "previous_sha": "xyz9876", "deployed_at_utc": "..."}`).
2. Verify the previous image exists in Artifact Registry (do not proceed if image is gone).
3. Execute the deploy procedure (§6.5) using the previous image SHA.
4. Update the GCS state file (swap current ↔ previous).
5. Emit a ROLLBACK telemetry event and alert Paul.

#### 6.7.2 Open position handling on rollback

State explicitly (per OQ11 default and `@paul` flag):
- **Default**: rollback does NOT auto-close open positions. The new (rolled-back) container
  starts, reconnects to HL, and discovers the existing position via reconciliation. It then
  applies the previous version's exit logic to manage it.
- **Exception**: if the rollback is triggered because the previous container was crashing in
  a loop (worker/up == 0), and the position has been unmanaged for > `HLQ_DRAIN_TIMEOUT_S`,
  Paul must manually decide whether to flatten. The spec must define a `make emergency-flatten
  worker=<worker-id>` command that uses the HL API directly (not via a worker container) to
  close the position — for use by Paul only, never auto-triggered by an agent.
- Flag `@paul OQ-19-A`: confirm this default is acceptable. An alternative is to always
  flatten on rollback (simpler, but guarantees a loss on the round-trip exit).

#### 6.7.3 Rollback time objective

The spec must state a rollback time objective (RTO) appropriate for a trading system.
Suggested default: **< 5 minutes from rollback command to new worker receiving ticks** (not
a hard SLA, but a design target). Break this down per step (drain timeout + image pull +
container start + WS reconnect + reconciliation).

---

### 6.8 Environment promotion flow

Define the full dev → stage → prod promotion chain. This section must be a state machine or
flowchart description (not just a table) showing every gate and approval step.

#### 6.8.1 Environment definitions

| Env | Exchange | Capital | Workers | Config source | Deploy trigger |
|-----|----------|---------|---------|---------------|----------------|
| dev | Testnet | None (paper) | 1 worker per strategy×symbol | Local/GCS dev bucket | Auto on main push |
| stage | Testnet | $10 test capital (testnet mock) | Full worker set but testnet | GCS stage bucket | Auto on release tag |
| prod | Mainnet | `PILOT_CAPITAL_USD` (real) | Canary first, then full | GCS prod bucket | Manual approve (OQ2) |

#### 6.8.2 Promotion gates between environments

Between dev→stage: unit tests + integration-testnet pass (no manual gate).
Between stage→prod: all test gates pass + `IF-PROMOTION-GATE` criteria met (prompt 20) +
manual approval by Paul in Cloud Build approval gate.

**Important**: the spec must state that `IF-PROMOTION-GATE` is owned by prompt 20 and
provide only the gate wire-up here (how the CI step calls it), not the criteria definition.
Use the fallback defaults from OQ4/§6.2.1 only if prompt 20's spec does not yet exist.

#### 6.8.3 Promotion state file

GCS object `hlq-{env}-release-state/current.json` (defined in §6.7.1) is the canonical
record of what is deployed in each env. The spec must define its schema fully and state that
it is the input to the rollback command and the canary evaluation step.

---

### 6.9 Branch and release strategy

Define the complete branch model and release naming for a solo developer.

#### 6.9.1 Trunk-based development (default per OQ10)

- **`main`**: always deployable; protected branch (PRs required, 1 reviewer = Paul, or auto-
  merge if all CI gates pass and no review is pending — solo engineer trade-off).
- **`feat/<description>`**: short-lived feature branches (days, not weeks); example:
  `feat/dc-vol-adaptive` (the current branch in this repo). Merge to main when CI passes.
- **`fix/<description>`**: hotfix branches; same merge process.
- **`docs/production`**: the existing docs branch — treated as a long-lived branch for this
  prompt library only; normal code changes do not flow through it.
- **NO `develop` branch, NO `release` branch**: trunk-based, single integration point.

#### 6.9.2 Release tagging

```
v<major>.<minor>.<patch>
```

- **patch**: bug fix, config change, no strategy code change. CI runs without backtest regression gate (or regression is advisory only).
- **minor**: new feature, strategy change. CI runs full gate suite including backtest regression (blocking).
- **major**: breaking interface change (e.g. `IF-DEPLOY-ARTIFACT` schema change, `IF-STRATEGY-API` revision). Requires explicit `@paul` approval and a migration plan.

Tag creation convention:
```bash
git tag -a v1.2.3 -m "Release v1.2.3: <one-line description>"
git push origin v1.2.3
```

The CI pipeline is triggered by `v*.*.*` tag patterns (as specified in §6.1.2).

#### 6.9.3 CHANGELOG and release notes

The spec must state that a lightweight CHANGELOG entry is required for every minor/major
release (not patch). Format: one paragraph per release, noting: strategy changes, backtest
regression delta from baseline, and whether the release was canary-tested.
The CHANGELOG lives at `trading-agent/CHANGELOG.md`.

---

### 6.10 Makefile targets added by this spec

The spec must define every new `make` target introduced (in addition to existing ones):

| Target | Command(s) invoked | Purpose |
|--------|--------------------|---------|
| `make lint` | `uv run ruff check trading-agent/src/ trading-agent/tests/` | Lint gate |
| `make type-check` | `uv run mypy trading-agent/src/` | Type gate |
| `make test-integration-testnet` | `uv run pytest trading-agent/tests/integration/ -m testnet` | Testnet round-trip |
| `make backtest-regression` | `uv run python -m backtesting.regression_check` | Backtest gate vs baseline |
| `make build image=<tag>` | `docker build -t hlq-worker:<tag> .` | Build image |
| `make push image=<tag>` | `docker push <registry>/hlq-worker:<tag>` | Push to AR |
| `make deploy-dev release=<sha>` | Cloud Build / gcloud run deploy | Deploy to dev |
| `make deploy-stage release=<sha>` | Cloud Build / gcloud run deploy | Deploy to stage |
| `make deploy-prod release=<sha>` | Cloud Build approval + deploy | Deploy to prod (manual gate) |
| `make canary-deploy release=<sha>` | Deploy canary worker | Start canary |
| `make canary-promote release=<sha>` | Tag + promote | Promote canary |
| `make canary-rollback` | Restore previous sha | Rollback canary |
| `make rollback env=<env>` | Drain + redeploy previous sha | Full rollback |
| `make emergency-flatten worker=<id>` | Direct HL API call | Paul-only position flatten |
| `make bq-migrate` | `uv run python -m telemetry.migrations.run` | BQ schema migration |

For every new target, state the expected runtime and whether it requires GCP auth
(`gcloud auth application-default login` or workload identity).

---

### 6.11 Open questions / cross-prompt conflicts

List every decision that remains unresolved after applying the defaults in §5, plus any
apparent conflicts with other prompts' ownership domains. Flag with `@paul`.

**Seed questions for the consuming agent to resolve or flag:**

- `@paul OQ-19-A`: **Open position on rollback.** Default (§6.7.2) does NOT auto-close.
  Confirm this is acceptable. If not, specify the flatten trigger condition and which agent
  role (prompt 22) is authorized to trigger `emergency-flatten`.

- `@paul OQ-19-B`: **Cloud Build vs GitHub Actions final choice.** Default is Cloud Build
  (OQ1). If prompt 10's substrate spec chooses CE MIG (which may be deployed via Ansible or
  gcloud compute rather than Cloud Run deploy commands), confirm Cloud Build's native deploy
  step still works — or flag that a custom deploy script is needed.

- `@paul OQ-19-C`: **Backtest regression tolerances.** This spec uses fallback defaults
  (20% P&L, 5pp win rate, PF > 1.0, DD +50%). Once prompt 20's spec exists and defines
  `IF-PROMOTION-GATE`, this spec's §6.2.1 fallback values must be replaced with a reference
  to that contract. Flag to sync 19 and 20 authors after both specs are written.

- `@paul OQ-19-D**: **Canary sub-account on mainnet.** Using a dedicated sub-account for
  canary (e.g. a new sub-account `CICanary0718`) requires initial setup outside CI (one-time
  IaC in prompt 11 and key provisioning in prompt 15). Confirm whether the canary sub-account
  already exists or needs to be created, and whether its key is provisioned in Secret Manager
  under `hlq-prod-apiwallet-canary`.

- `@paul OQ-19-E`: **BQ migration DDL source of truth.** Prompt 17 §6.7.3 defines the
  backward-compatible migration DDL. This spec wires it as a CI step (`make bq-migrate`).
  Confirm the migration module path (`telemetry/migrations/run.py` is assumed here) and that
  it is idempotent (uses `ADD COLUMN IF NOT EXISTS`) so re-running on a re-deploy is safe.

- `@paul OQ-19-F`: **`IF-PROMOTION-GATE` timing.** This spec consumes `IF-PROMOTION-GATE`
  from prompt 20, which is in the same Tier (Tier 3). The two prompts can run in parallel
  per the orchestration guide (§4). However, §6.2.1 and §6.6.2 both reference it. If running
  Tier 3 in one session, ensure prompts 19 and 20 are reviewed together before the specs are
  locked, and that the fallback defaults used here are replaced by the canonical values from
  prompt 20's spec.

---

## 7. Interface contracts you own

When writing your spec, append the following row to the Interface Contract Registry
(context pack §6). Use the exact contract ID. Fill the "Summary" column with the precise
definition from your spec.

### Contract: `IF-DEPLOY-ARTIFACT` (OWNER: prompt 19)

| Field | Value |
|-------|-------|
| Contract ID | `IF-DEPLOY-ARTIFACT` |
| Owner | Prompt 19 (this spec) |
| Seeded by | Prompt 10 (architecture) — prompt 10 seeds the artifact concept; prompt 19 finalizes it |
| Consumers | Prompts 10 (architecture), 11 (IaC provisions the Artifact Registry), 22 (agent roles trigger deploys by image SHA) |
| Status | TBD → DEFINED once spec is written |
| Summary | Container image `{region}-docker.pkg.dev/{project}/hlq-{env}-registry/hlq-worker:{git-sha}`. Tags: immutable `{git-sha}`, env-stamped `{git-sha}-{env}`, release `v*.*.*`, mutable-docs-only `latest-{env}`. Deploy always uses immutable `{git-sha}` tag. Image contains `/app/release.json` with git sha, build time, build ID, test gate results, and strategy config mount flag. Image exposes `/healthz` and `/readyz` on `HLQ_HEALTH_PORT` (default 8080). Cleanup: keep 10 most recent per env, delete untagged digests after 30 days. |

The consuming agent MUST add this row to the context pack §6 registry when writing the spec.

---

## 8. Acceptance criteria

Paul verifies the spec is complete when ALL of the following are true:

- [ ] §6.1 pipeline topology includes a completed comparison table (Cloud Build vs GitHub
  Actions) with a clear final decision and justification; trigger matrix has ≥ 4 rows covering
  PR, main push, release tag, and manual; every pipeline is named with a file path.
- [ ] §6.2 test gate table has ≥ 5 rows (lint, type-check, unit, integration-testnet,
  backtest-regression), each with tool, make target, and blocking scope; §6.2.1 specifies the
  backtest regression gate fully (trigger condition, baseline format, tolerances, output,
  fast-path target runtime < 5 min).
- [ ] §6.3 secrets table covers every CI secret; all 5 mandatory rules are present; the
  `secretEnv` YAML pattern for testnet key injection is shown.
- [ ] §6.4 defines `IF-DEPLOY-ARTIFACT` completely: Dockerfile requirements (multi-stage,
  entrypoint, health endpoint, no secrets), image tag scheme (immutable sha, env-stamp,
  release, mutable-docs-only `latest`), `release.json` schema with all required fields,
  Artifact Registry cleanup policy, and image scanning policy.
- [ ] §6.5 compares all three deployment options (A/B/C) and states a clear recommendation;
  §6.5.2 covers all in-flight order states (no order, open order, open position no order);
  §6.5.3 covers WS reconnect and reconciliation sequence.
- [ ] §6.6 canary section defines scope, trigger, duration, auto-promote table (≥ 5 metric
  conditions), auto-rollback triggers (≥ 4 conditions), and promote procedure.
- [ ] §6.7 rollback section defines the one-command `make rollback`, GCS state file schema,
  open-position handling, and RTO breakdown.
- [ ] §6.8 env promotion section defines the three environments in a table, the two gate
  boundaries (dev→stage, stage→prod), and the GCS state file.
- [ ] §6.9 branch strategy states trunk-based with explicit protection rules; release tag
  convention with major/minor/patch semantics; CHANGELOG policy.
- [ ] §6.10 Makefile target table has ≥ 15 rows, each with expected runtime and auth
  requirement.
- [ ] §6.11 lists all cross-prompt conflicts with `@paul` tags; minimum: OQ-19-A through
  OQ-19-F. No ownership boundary violations.
- [ ] `IF-DEPLOY-ARTIFACT` contract row is in §7 with complete Summary matching the tag
  scheme and `release.json` schema in §6.4.
- [ ] No secrets, private keys, or mainnet wallet addresses appear in the spec.
- [ ] All naming conventions from context pack §5 are followed (resource names, env vars,
  image name, registry path).

---

## 9. Handoff

**Downstream prompts that consume this spec's outputs:**

| Downstream prompt | What they need from this spec |
|-------------------|-------------------------------|
| 10 (Architecture) | `IF-DEPLOY-ARTIFACT` final tag scheme — confirms the artifact contract seeded by 10 is finalized. |
| 11 (IaC) | Artifact Registry repository names (`hlq-{env}-registry`), cleanup policy, image scanning toggle, Cloud Build service account IAM needs, GCS state bucket names (`hlq-{env}-release-state`). |
| 20 (Verification) | The backtest regression gate wire-up (§6.2.1) and the canary auto-promote/rollback criteria (§6.6.2-3) reference `IF-PROMOTION-GATE`. Prompt 20 must define the criteria that replace the fallback defaults in this spec. |
| 22 (Agent roles) | Deploy autonomy boundary: agents may trigger dev/stage deploys and canary rollbacks autonomously (fail-safe); prod deploy always requires Paul's manual approval. `make emergency-flatten` is Paul-only. |
| 23 (Agent skills) | Pub/Sub trigger path for `ci-agent-deploy` pipeline (§6.1.2 manual/Pub/Sub trigger); `make rollback` and `make canary-rollback` as agent-callable commands (within autonomy band). |
| 17 (Observability) | BQ migration step (`make bq-migrate`) is wired in CI before deploy (§6.10); confirms the rollout order from prompt 17 §6.8. |

**One-paragraph summary to pass to downstream agents:**

Prompt 19 produces the CI/CD and release spec. Its key outputs are: (1) **Cloud Build
as the default CI/CD platform** (native GCP ADC, no credential injection, Pub/Sub triggers
for agent loops) with a four-trigger matrix (PR checks, main merge, release tag, agent-
triggered); (2) five **fail-closed test gates** (lint, type-check, unit, testnet integration,
backtest regression) with the backtest regression gate running a < 5-minute smoke-test
against a frozen baseline at tolerances referenced from `IF-PROMOTION-GATE` (prompt 20);
(3) **`IF-DEPLOY-ARTIFACT` finalized** — immutable `{git-sha}` tag scheme, `release.json`
embedded in image with test gate results, health endpoint required, no secrets in layers;
(4) a **stateful-worker deployment strategy** — rolling drain (Option A, default for Cloud
Run) with graceful in-flight order handling, hold-only mode on drain timeout, and WS
reconnect + reconciliation before trading resumes; (5) a **24-hour canary** on one symbol
with auto-rollback on four metric gate conditions and auto-promote subject to `IF-PROMOTION-GATE`;
(6) a **one-command rollback** (`make rollback env=prod`) restoring the previous image SHA
from a GCS state file, without auto-closing open positions (flag `@paul OQ-19-A`); and
(7) **trunk-based development** with semantic release tags and a secrets-hygiene contract
ensuring mainnet keys never touch CI.

**Cross-prompt conflict summary for @paul:**

- `OQ-19-A`: Rollback does not auto-close open positions (default). Confirm.
- `OQ-19-B`: Confirm Cloud Build's deploy command works for whichever substrate (Cloud Run vs
  CE MIG) prompt 10 selects.
- `OQ-19-C`: Backtest regression tolerances are fallback defaults until prompt 20 defines
  `IF-PROMOTION-GATE`; prompts 19 and 20 must be reviewed together.
- `OQ-19-D`: Canary mainnet sub-account needs one-time setup by prompts 11 + 15.
- `OQ-19-E`: BQ migration module path and idempotency — sync with prompt 17.
- `OQ-19-F`: Prompts 19 and 20 are Tier 3 parallel; review both specs together before locking.
