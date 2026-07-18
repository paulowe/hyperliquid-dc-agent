# Prompt 15 — Key Management & Security

> **For the consuming agent:** You are authoring a production spec for the Hyperliquid trading
> system. Follow the instructions in this file exactly. Do not skip sections of the skeleton.
> Register `IF-SECRET-REF` in the context pack §6 (append-only) when you are done. Write the
> completed spec to `trading-agent/docs/production/specs/15-key-management-security.md`.

---

## 1. Role & Mission

You are the **Key Management & Security spec author** for a production Hyperliquid
multi-strategy trading system operated by a single engineer (Paul) on GCP.

You will produce **exactly one output document**: the production spec
`trading-agent/docs/production/specs/15-key-management-security.md`.

This spec is **Tier 1 / foundation** — it defines the credential topology, the
`IF-SECRET-REF` contract, and the rotation + incident-response runbooks that every
runtime component depends on. Nothing touches a live key until this spec is approved.

Your authority is:
- All decisions about **secret naming, versioning, storage, access, rotation, and audit**
  for the Hyperliquid trading system.
- The `IF-SECRET-REF` interface contract (owned by prompt 15; consumed by prompts 11, 12, 14).

Your explicit non-goals (do not decide these — reference the owning spec by name):
- **Infrastructure provisioning**: prompt 11 (`gcp-provisioning-iac`) creates the Secret
  Manager resources, service accounts, and IAM bindings you define here — do not specify
  Terraform syntax or GCP resource creation steps.
- **Execution-layer secret consumption**: prompt 14 (`order-execution-layer`) consumes the
  `IF-SECRET-REF` contract to load keys at worker startup — do not specify how the trading
  code reads the secret.
- **Risk gates and kill-switch wiring**: prompt 16 (`risk-gates-killswitch`) owns
  `IF-KILLSWITCH`; you reference it by that name in the incident-response runbook.

---

## 2. Required Reading

Before filling the spec skeleton, read the following **in full**:

1. `trading-agent/docs/production/01-shared-context-pack.md` — ALL sections, especially:
   - §2 locked decisions (D8, D10, D11)
   - §5 naming conventions (secret naming pattern)
   - §6 interface contract registry (`IF-SECRET-REF` row you will fill)
   - §7 environment & platform facts (wallet model, `MAINNET_ACCOUNT_ADDRESS`)
2. `trading-agent/docs/production/specs/10-system-architecture.md` — the compute substrate
   decision (Cloud Run / Compute Engine MIG / Cloud Run Jobs) determines how workload
   identity attaches to workers; you must reflect the chosen substrate.

If spec 10 does not yet exist when this prompt runs (Tier 1 parallel execution), use this
**fallback**: treat compute substrate as undecided and write the secret-access pattern to
work for all three candidates — annotate each substrate-specific note clearly so the
consuming agent for spec 11 can complete the binding.

---

## 3. Locked Decisions (Honor Without Relitigating)

| Decision | Source | Constraint |
|----------|--------|------------|
| D8 | Context pack §2 | **GCP Secret Manager** is the secret store. Hyperliquid API wallets are **per-strategy / per-sub-account**. Master/main wallet private key **never touches any runtime host**. Rotation runbook is required. |
| D10 | Context pack §2 | GCP project `derivatives-417104`, region `us-central1`. Do NOT hardcode in code — discover at runtime. Stated here for spec context only. |
| D11 | Context pack §2 | Execution venue is Hyperliquid mainnet; testnet for validation. |
| Naming | Context pack §5 | Secrets follow `hlq-<env>-<purpose>` pattern. Example: `hlq-prod-apiwallet-<strategy>-<symbol>`. Env vars use `HLQ_` prefix for new vars; keep existing `HYPERLIQUID_*` / `MAINNET_ACCOUNT_ADDRESS` names. |
| Wallet model | Context pack §7 | API wallet (delegated signer) ≠ main/account wallet (holds funds). Fills recorded on main wallet. `vault_address or account_address or wallet.address` resolution order is canonical. |
| No GKE | Context pack D5 | GCP managed services only; no Kubernetes. |

---

## 4. Scope & Non-Goals

### In scope — you decide:
- The Hyperliquid wallet architecture: master wallet, API wallets, sub-accounts, and the
  delegation model.
- The **`IF-SECRET-REF` contract**: secret naming scheme, version handling, the access
  pattern (workload identity + ADC, no key files on disk), least-privilege IAM bindings,
  and how a worker receives a secret reference at startup (env var name vs resource path).
- Rotation runbook (planned cadence + emergency), step-by-step, no-downtime.
- Secret hygiene rules: git exclusion, log redaction, CI/CD secret handling, `.env` for
  local dev only.
- Audit & detection: Cloud Audit Logs configuration, alerting on anomalous secret reads,
  periodic access review cadence.
- Incident response runbook: key compromise → revoke → flatten → rotate → post-mortem.
- Blast-radius table per credential tier.

### Explicit non-goals:
- **Do NOT provision** Secret Manager secrets, service accounts, or IAM bindings — that is
  prompt 11's domain. Define the names, IAM policy intent, and resource shape; let spec 11
  create the Terraform.
- **Do NOT specify** how worker code reads the secret at runtime (Python SDK calls, env-var
  injection) — that is prompt 14's domain. Define the contract (`IF-SECRET-REF`); let
  spec 14 implement it.
- **Do NOT design** the kill-switch channel or position-flatten logic — reference
  `IF-KILLSWITCH` (prompt 16) by name in the incident-response checklist.
- **Do NOT decide** compute substrate — reference spec 10's decision and annotate
  substrate-specific workload identity notes.

---

## 5. Open Questions & Defaults

For each question below, the consuming agent **uses the stated default** and records it as a
decision in the spec. If a question is flagged `@paul`, the agent records it as "open /
pending human decision" but still fills the spec using the default so the spec is complete.

| # | Question | Default | Flag |
|---|----------|---------|------|
| OQ-1 | Add KMS envelope-encryption on top of Secret Manager? | **No for pilot** — Secret Manager alone satisfies D8. Note KMS as future hardening option once volume exceeds pilot. | @paul: revisit when > 10 active strategies or regulatory requirement arises. |
| OQ-2 | Granularity: one secret per strategy×symbol worker, or one per strategy (all symbols share)? | **Per strategy×symbol worker** — tightest blast radius. A dc_adaptive/HYPE secret compromise does not expose dc_adaptive/SOL. | — |
| OQ-3 | Can API wallets have withdrawal rights on Hyperliquid? | **No.** API wallets must be trade-only (no withdrawal permission). Withdrawal requires manual action from main wallet. | — |
| OQ-4 | Secret rotation cadence for non-compromised keys? | **90-day planned rotation** for API wallet keys. Triggered automatically via a Cloud Scheduler job that opens a GitHub issue + alerts. | @paul: adjust cadence if exchange recommends otherwise. |
| OQ-5 | Should testnet and prod API wallets be distinct secrets (separate Secret Manager entries)? | **Yes** — `hlq-dev-apiwallet-*` and `hlq-prod-apiwallet-*` are entirely separate, so a dev leak cannot touch prod funds. | — |
| OQ-6 | How many active API wallets per strategy? During rotation, should old and new coexist? | **Two-version overlap during rotation** — Secret Manager keeps `AWSPENDING` (new) alongside `AWSCURRENT` (active) for ≤ 15 minutes before revoking delegation on old. | — |
| OQ-7 | Should the `IF-SECRET-REF` contract pass the raw private key or a Secret Manager resource path to workers? | **Resource path + workload identity** — worker fetches at startup via ADC; raw key never written to disk, never in env vars printed to logs. | — |

---

## 6. Spec Skeleton to Fill

> **Instructions for the consuming agent:** The headings below define the EXACT structure of
> the output spec. Replace every `<!-- ... -->` placeholder with concrete content. Do NOT
> remove or rename headings. Where a table is specified, populate every column. Where a
> runbook is specified, write numbered steps (not prose). Cross-reference locked decisions
> and open-question resolutions by their IDs (e.g. "per D8", "per OQ-2").

---

### 6.1 Wallet Architecture

**Fill this section with a complete description of the Hyperliquid credential topology.**

#### 6.1.1 Wallet Tiers

Produce a table with columns:

| Tier | Name / example address | Role | Where private key lives | Connects to HL as | Can withdraw? | Compromise impact |
|------|------------------------|------|------------------------|-------------------|---------------|-------------------|

Required rows (at minimum):
- **Master / main wallet** (`0xFfe839...` pattern) — holds all funds; receives fills; the
  delegation authority. Key is OFFLINE (cold wallet / hardware wallet). NEVER on any VM or
  runner. This is the wallet that the Hyperliquid account model calls the "main" or "account"
  wallet.
- **Per-strategy API wallet** (one per strategy×symbol×env, e.g. `dc_adaptive/HYPE/prod`) —
  delegated signer only; created on Hyperliquid as an API wallet scoped to one sub-account.
  Private key lives in Secret Manager under `hlq-prod-apiwallet-dc_adaptive-HYPE`. Trade-only
  (per OQ-3). Delegation granted by main wallet; revocable on-chain without disrupting other
  workers.
- Include the two real examples from the existing codebase: Archon sub-account
  (`0xe614...`), Ethereum0422 sub-account (`0x8ccc...`). Show which API wallet serves each.

#### 6.1.2 Delegation Model

Explain, in 3–5 numbered steps, how a new strategy gets a wallet:
1. Paul generates a fresh EOA offline (e.g. using `eth-account` or a hardware wallet
   derivation) — this becomes the API wallet for this strategy.
2. Paul adds the API wallet as a delegated signer on the Hyperliquid sub-account for that
   strategy (on-chain delegation via HL UI or API, **not** automated).
3. Paul stores the API wallet private key in Secret Manager under
   `hlq-<env>-apiwallet-<strategy>-<symbol>` (initial version = `1`).
4. Paul grants the strategy worker's GCP service account `secretmanager.versions.access`
   on that one secret only (least-privilege, per OQ-2).
5. Worker boots, fetches secret via ADC at startup, holds key in memory only.

#### 6.1.3 Sub-Account Isolation Map

Produce a table mapping each existing and planned sub-account to its owning strategy and
API wallet secret name:

| Sub-account name | Sub-account address | Owning strategy | API wallet secret (`hlq-prod-*`) | Notes |
|-----------------|---------------------|-----------------|----------------------------------|-------|

Include: main account (master), Archon sub-account, Ethereum0422 sub-account, and a
`<new-strategy>` placeholder row showing the pattern for future additions.

#### 6.1.4 Fill Query Resolution

Document the canonical fill-query address resolution rule (from context pack §7):
```
query_addr = vault_address or account_address or wallet.address
```
Explain why this matters: omitting `vault_address` causes the API wallet address to be
queried, finds no positions, and ghost-closes sub-account trades (the delegation gotcha
recorded in project memory). Reference this rule as a constraint `IF-SECRET-REF` consumers
must follow.

---

### 6.2 `IF-SECRET-REF` Contract Definition

**This is the heart of the spec. Define the contract precisely enough that prompts 11, 12,
and 14 can implement against it without ambiguity.**

#### 6.2.1 Secret Naming Scheme

Define the exact pattern:

```
hlq-<env>-apiwallet-<strategy>-<symbol>
```

Where:
- `<env>` ∈ `{dev, stage, prod}` — matches context pack §5 convention.
- `<strategy>` is the canonical strategy identifier, lower_snake (e.g. `dc_adaptive`,
  `dc_trend_adaptive`, `dc_vol_adaptive`, `archon`).
- `<symbol>` is the Hyperliquid asset symbol, uppercase (e.g. `HYPE`, `SOL`, `BTC`).

Produce a table of all currently-known secrets (active + planned):

| Secret name | Env | Strategy | Symbol | Sub-account | Status |
|-------------|-----|----------|--------|-------------|--------|

Include dev+prod rows for each active strategy, plus `hlq-dev-apiwallet-*` rows for
testnet validation workflows.

Also define the naming pattern for **non-API-wallet secrets** (future: BQ service account
keys if needed, webhook signing keys, etc.):
```
hlq-<env>-<purpose>
```
where `<purpose>` is a short hyphenated descriptor (e.g. `bq-writer`, `webhook-signing`).

#### 6.2.2 Secret Schema (what is stored)

Define the JSON payload stored in each `apiwallet` secret version:

```json
{
  "private_key": "0x...",
  "address": "0x...",
  "strategy": "<strategy>",
  "symbol": "<symbol>",
  "sub_account": "<sub_account_name_or_null>",
  "created_at_utc": "ISO-8601",
  "rotation_due_utc": "ISO-8601"
}
```

Explain each field. Note that `private_key` is the only field that is secret; all others
are metadata that aids rotation automation and auditability.

#### 6.2.3 Secret Versioning

Explain Secret Manager's automatic versioning. Document:
- Version labels: `latest` always points to current live version.
- During rotation: new version is created (status = `ENABLED`), old version is `DISABLED`
  (not destroyed) after a brief overlap window (per OQ-6: ≤ 15 minutes).
- Version destruction policy: disabled versions destroyed after 30-day retention (unless
  under active incident investigation).
- Workers always fetch `latest` at startup; a mid-flight worker does NOT hot-reload the
  secret (it holds the key in memory until restart).

#### 6.2.4 Access Pattern (the `IF-SECRET-REF` wire)

Define precisely how a worker receives and uses a secret. This is what prompt 14 implements.

**Step 1 — Identity**: Each strategy×symbol×env worker runs as a dedicated GCP service
account named:
```
hlq-<env>-worker-<strategy>-<symbol>@derivatives-417104.iam.gserviceaccount.com
```
(exact naming deferred to spec 11, but the pattern is fixed here)

**Step 2 — Workload identity / ADC**: The worker process authenticates to GCP via
Application Default Credentials (ADC). On Compute Engine or Cloud Run, this is automatic
via the instance's attached service account. No key file is ever written to disk.

**Step 3 — Secret reference at startup**: The runtime passes a single env var to the worker:
```
HLQ_SECRET_NAME=hlq-prod-apiwallet-dc_adaptive-HYPE
```
This is the **Secret Manager secret name** (not the full resource path, not the private key).
The worker constructs the full resource path:
```
projects/<project_id>/secrets/<HLQ_SECRET_NAME>/versions/latest
```
and fetches it via the Secret Manager SDK using ADC at startup. The private key is held in
memory only for the lifetime of the process.

**Step 4 — IAM binding (least-privilege)**: The worker service account has ONLY:
```
roles/secretmanager.secretAccessor  on  projects/.../secrets/hlq-prod-apiwallet-dc_adaptive-HYPE
```
It has NO access to any other secret. A compromise of the worker process cannot read a
different strategy's key (per OQ-2).

**Step 5 — No fallback to disk / env raw key**: If the Secret Manager fetch fails, the
worker must fail-fast (not fall back to reading a key from a file or `HYPERLIQUID_*` env
var). Log the failure, alert, and exit with a non-zero code.

Produce a diagram (ASCII) showing the flow:

```
Worker process (SA: hlq-prod-worker-dc_adaptive-HYPE)
        │
        │  HLQ_SECRET_NAME=hlq-prod-apiwallet-dc_adaptive-HYPE (env var, not the key)
        │
        ▼
GCP Secret Manager API  ◄── ADC (instance service account, no key file)
        │
        │  returns JSON payload (private_key + metadata)
        ▼
Worker holds private_key in memory only
        │
        ▼
Hyperliquid SDK: exchange = Exchange(private_key, account_address=MAINNET_ACCOUNT_ADDRESS)
```

#### 6.2.5 Contract Summary Table

Produce a precise summary table that prompt 11 (IaC) and prompt 14 (execution) use as the
authoritative reference:

| Attribute | Value |
|-----------|-------|
| Secret name pattern | `hlq-<env>-apiwallet-<strategy>-<symbol>` |
| Secret Manager version fetched | `latest` |
| Passed to worker via | `HLQ_SECRET_NAME` env var (name only, not value) |
| Worker fetches via | ADC + Secret Manager SDK at startup |
| Key stored on disk | Never |
| Raw key in env vars | Never (only the secret name) |
| IAM scope per worker | `secretAccessor` on that one secret only |
| Fill query address | `vault_address or account_address or wallet.address` (see §6.1.4) |
| Withdrawal permission on API wallet | Never (trade-only, per OQ-3) |
| KMS envelope encryption | Not in pilot (per OQ-1); note as future hardening |

---

### 6.3 Rotation Runbook

#### 6.3.1 Planned Rotation (No Compromise, 90-Day Cadence)

Write a numbered checklist (production runbook style — operator follows this top-to-bottom):

1. **Pre-rotation check**: Confirm no open positions on the sub-account for this strategy
   (or bring to flat first). Log current `HLQ_SECRET_NAME` version number.
2. **Generate new API wallet**: Offline, using a hardware wallet or air-gapped machine.
   Record `new_address` and `new_private_key`. Do NOT touch a networked machine for this step.
3. **Register new API wallet on Hyperliquid**: On the sub-account's delegation settings
   (HL UI), add `new_address` as an authorized API wallet. Do NOT yet revoke the old one.
   Test that the new wallet can place and cancel a $1 test order on testnet.
4. **Create new Secret Manager version**: Using `gcloud` or Terraform:
   ```
   gcloud secrets versions add hlq-prod-apiwallet-<strategy>-<symbol> \
       --data-file=<(echo '{"private_key":"0xNEW","address":"0xNEW",...}')
   ```
   New version status = `ENABLED`; old version remains `ENABLED` (both live briefly).
5. **Roll workers**: Restart the strategy×symbol worker(s) for this secret. Each worker
   fetches `latest` on startup → picks up new key. Allow ≤ 15 minutes for restart (per OQ-6).
6. **Verify**: Confirm the restarted worker logs show the new `address` in its startup
   banner. Place a test order on testnet with the new key. Check that fills route correctly
   to the sub-account.
7. **Revoke old delegation on Hyperliquid**: Remove the old API wallet address from the
   sub-account's delegation list (HL UI). The old key is now useless on-chain even if it
   were somehow leaked.
8. **Disable old Secret Manager version**:
   ```
   gcloud secrets versions disable <old-version-number> \
       --secret=hlq-prod-apiwallet-<strategy>-<symbol>
   ```
9. **Update rotation metadata**: Write `rotation_completed_utc` and `next_rotation_due_utc`
   to the secret's labels or to a rotation-log BQ table.
10. **Destroy old key material**: Securely wipe the locally-generated `new_private_key` from
    any temporary files.

#### 6.3.2 Emergency Rotation (Suspected Compromise)

Write a numbered incident checklist. Emphasize speed over elegance.

1. **Declare incident**: Post in the incident channel (or a GH issue tagged `P0-security`).
   Record `incident_start_utc`.
2. **Revoke delegation on Hyperliquid IMMEDIATELY**: HL UI → sub-account → remove the
   compromised API wallet address. This is the fastest on-chain revocation. The attacker
   can no longer place orders even if they hold the private key.
3. **Halt affected worker**: Stop the strategy×symbol worker that uses the compromised
   secret. This triggers `IF-KILLSWITCH` (prompt 16) for that worker scope.
4. **Flatten open positions** (if attacker has not already): Use an emergency uncompromised
   key (or the main wallet via HL UI) to close any open positions on the affected
   sub-account. Reference `IF-KILLSWITCH` for the automated flatten path.
5. **Assess blast radius**: Check the sub-account's recent trade history and open orders.
   Confirm the attacker could not withdraw (API wallets are trade-only per OQ-3). Check
   main wallet for any unexpected delegation changes.
6. **Disable compromised secret version**: Immediately disable (not destroy yet — preserve
   for forensics):
   ```
   gcloud secrets versions disable <current-version> \
       --secret=hlq-prod-apiwallet-<strategy>-<symbol>
   ```
7. **Rotate**: Follow steps 2–10 of the planned rotation runbook (§6.3.1), compressing the
   timeline. New key must be live before marking incident resolved.
8. **Audit Cloud Audit Logs**: Pull all `AccessSecretVersion` events for the compromised
   secret in the 30 days prior to incident. Identify the breach vector.
9. **Review all other secrets**: If the breach vector is the worker service account itself
   (not a leaked private key), rotate ALL secrets that SA had access to.
10. **Post-mortem**: Within 5 business days, produce a written post-mortem with: timeline,
    root cause, blast-radius assessment, and remediation actions.

#### 6.3.3 Rotation Trigger Automation

Describe (no code, just design) a Cloud Scheduler job that:
- Runs weekly (every Monday 09:00 UTC).
- Queries each secret's `rotation_due_utc` label.
- If `rotation_due_utc` < 14 days away, opens a GitHub issue titled
  `[KEY ROTATION DUE] hlq-prod-apiwallet-<strategy>-<symbol>` and emits a Cloud Monitoring
  alert on metric `custom.googleapis.com/hlq/security/rotation_due_days`.
- Does NOT auto-rotate (rotation requires human action for key generation step).

---

### 6.4 Secret Hygiene

#### 6.4.1 Git Exclusion

Document the required `.gitignore` and pre-commit rules:

- `trading-agent/.env` (existing pattern) is always `.gitignore`d. Confirm this in the spec.
- Private keys must never appear in any committed file. Enumerate the blocked patterns for a
  `detect-secrets` or `git-secrets` pre-commit hook:
  - `0x[0-9a-fA-F]{64}` (64-hex-char Ethereum private key)
  - Any line containing `private_key` (case-insensitive)
  - Any line matching `HYPERLIQUID_.*PRIVATE_KEY`
- The `_ENV_FILE` loading pattern (existing: `_ENV_FILE = _SRC_DIR.parent / ".env"`) is
  correct; document that it must only be used in local dev, never in production workers
  (production uses `HLQ_SECRET_NAME` + Secret Manager).

#### 6.4.2 Log Redaction

Define the redaction contract for runtime logs:

- `private_key` field of a secret payload MUST be redacted before any log write. Pattern:
  `"private_key": "<REDACTED>"`.
- The first 6 and last 4 characters of a wallet address MAY appear in logs (for
  identification); full `0x` + 40-hex addresses are acceptable in logs (they are public).
- Any log line containing a 64-hex string that does NOT appear in a known-address list
  MUST be redacted before writing.
- Define a `sanitize_for_log(obj: dict) -> dict` contract (signature only; prompt 14 implements):
  recursively replaces values for keys matching `[Pp]rivate[_]?[Kk]ey` with `"<REDACTED>"`.

#### 6.4.3 CI/CD Secret Handling

- No private keys in CI/CD pipelines. CI needs only the GCP service account for building
  and deploying containers — not a Hyperliquid key.
- Cloud Build service account (`hlq-prod-cicd-sa@...`) MUST NOT have `secretAccessor` on
  any `apiwallet` secret. It is a build-only identity.
- If integration tests need a Hyperliquid key, they use testnet only, and the testnet key
  is stored under `hlq-dev-apiwallet-<strategy>-<symbol>` with a separate test-only GCP
  service account (`hlq-dev-worker-<strategy>-<symbol>@...`) that has `secretAccessor`
  only on `hlq-dev-*` secrets (never prod).
- `HYPERLIQUID_TESTNET_PRIVATE_KEY` in local `.env` is for developer convenience only;
  it MUST NOT be set in any CI environment variable — testnet tests use Secret Manager too.

#### 6.4.4 Local Development

Document the allowed local-dev pattern:
- Developer (Paul) may keep `trading-agent/.env` with `HYPERLIQUID_TESTNET_PRIVATE_KEY`
  for local iteration.
- This `.env` file is ONLY read when `HYPERLIQUID_TESTNET=true` is set, ensuring local
  dev code cannot accidentally connect to mainnet using a file-based key.
- Production workers on GCP must set `HLQ_SECRET_NAME` and MUST NOT set
  `HYPERLIQUID_TESTNET_PRIVATE_KEY` (the code should assert this at startup).

---

### 6.5 Audit & Detection

#### 6.5.1 Cloud Audit Logs Configuration

Document the required audit log settings:

- Enable **Data Access audit logs** for Secret Manager API in GCP project
  `derivatives-417104`, specifically the `DATA_READ` log type (covers
  `AccessSecretVersion`). This is off by default; it must be explicitly enabled in the
  project's IAM audit config.
- All `AccessSecretVersion` calls produce a log entry in Cloud Logging with:
  - `protoPayload.methodName = "google.cloud.secretmanager.v1.SecretManagerService.AccessSecretVersion"`
  - `protoPayload.resourceName` = the full secret resource path
  - `protoPayload.authenticationInfo.principalEmail` = the SA that accessed it

#### 6.5.2 Alerting on Anomalous Access

Define the alert policies (prompt 17 wires the metrics; this section defines the semantic
thresholds):

| Alert name | Trigger condition | Severity | Response |
|------------|-------------------|----------|----------|
| `hlq-secret-unexpected-accessor` | `AccessSecretVersion` by any principal NOT in the expected worker SA list for that secret | P0 | Page Paul + begin incident response |
| `hlq-secret-high-frequency-reads` | > 10 `AccessSecretVersion` calls on a single secret within any 5-minute window (normal is ≤ 1 at worker startup) | P1 | Investigate; may indicate key-scraping process |
| `hlq-rotation-overdue` | `rotation_due_days` metric < 0 (i.e., rotation is past due) | P2 | Open rotation issue; no trade impact |
| `hlq-secret-access-outside-hours` | `AccessSecretVersion` at an unusual hour (e.g., 02:00–06:00 UTC when no deployments are scheduled) | P1 | Review; may be legitimate restart or attacker |

#### 6.5.3 Access Review Cadence

- **Monthly**: Paul reviews Cloud Audit Logs for all `apiwallet` secrets. Confirm that only
  expected worker SAs accessed each secret. Use Cloud Logging query (provide the template):
  ```
  resource.type="audited_resource"
  protoPayload.serviceName="secretmanager.googleapis.com"
  protoPayload.methodName:"AccessSecretVersion"
  protoPayload.resourceName=~"hlq-prod-apiwallet"
  ```
- **Quarterly**: Review IAM bindings on all `hlq-*` secrets. Confirm no stale SAs (e.g.,
  from decommissioned strategies) retain `secretAccessor`. Revoke immediately if found.
- **On every strategy decommission**: Within 24 hours, revoke HL delegation, disable and
  schedule destruction of the corresponding Secret Manager secret, revoke SA IAM binding.

---

### 6.6 Blast-Radius Table

Produce a table answering: **if an attacker obtains this credential, what can and cannot
they do?**

| Credential tier | What attacker can do | What attacker CANNOT do | Containment action |
|-----------------|---------------------|------------------------|-------------------|
| **API wallet private key** (one strategy×symbol) | Place and cancel orders on the associated sub-account only. Run up fees. Force bad trades on that sub-account. | Access any other sub-account. Withdraw funds (trade-only per OQ-3). Access main wallet. Read or write any other Secret Manager secret. | Revoke HL delegation (§6.3.2 step 2). Rotate key. Max loss ≤ sub-account balance (isolated). |
| **Worker GCP service account credentials** (e.g., via SSRF or metadata endpoint) | `AccessSecretVersion` on the ONE secret bound to this SA. Impersonate the worker process on GCP. Read telemetry written by this worker. | Access secrets for other strategies. Modify IAM. Access BQ tables (no BQ role on worker SA unless explicitly granted by spec 11). | Revoke SA, rotate all secrets the SA could access (in this design: just one). |
| **`HLQ_SECRET_NAME` env var value** (the secret NAME, not key) | Nothing by itself — it is a string, not a credential. An attacker knowing the name can attempt to call `AccessSecretVersion` but will be denied without the SA credential. | Access the actual private key without the SA. | No immediate action needed; rotate out of caution if broader compromise suspected. |
| **Main / master wallet private key** | Full control of the main account: add/remove API wallet delegations, control all sub-accounts, initiate withdrawals. Complete loss of all funds. | Nothing further — this is the root. | This key MUST be kept offline. If compromised, transfer all funds to a new wallet immediately (HL UI). This is a catastrophic event. |
| **GCP project-level admin credentials** | Modify IAM, read all secrets, modify all resources. Lateral movement across the entire system. | Nothing further within GCP. HL funds limited to what API wallets can trade. | Immediately escalate; rotate all secrets; revoke compromised admin account. |

Additional guidance:
- Note that even a fully compromised API wallet CANNOT withdraw funds (OQ-3). This is the
  most important blast-radius limiter.
- Note that sub-account isolation means a single strategy's API wallet compromise cannot
  affect other strategies' positions.
- Note the master wallet's role: it grants delegation. If an attacker adds their own API
  wallet as a delegated signer (only possible if master key is compromised), they gain
  trading access. Monitor HL delegation events as a secondary alert.

---

### 6.7 Cross-Prompt Conflicts & Open Items

This section is for recording conflicts or uncertainties discovered during spec authoring
that cannot be resolved without @paul input or await another spec.

Fill each row as you discover conflicts. Leave no rows blank — if no conflicts are found,
write a single row: "No conflicts found at time of authoring."

| ID | Description | Owning spec | Blocking? | @paul action needed |
|----|-------------|-------------|-----------|---------------------|
| C-15-01 | Spec 10 (system architecture) may choose Cloud Run vs Compute Engine. Workload identity attachment differs: Cloud Run uses service account bound at deploy time; Compute Engine uses `--service-account` at instance creation. Both use ADC transparently. This spec assumes ADC works in both cases. If spec 10 chooses a substrate where ADC is unavailable or non-trivial, spec 15 access pattern must be updated. | 10 | No (ADC works for all three substrate candidates) | Review after spec 10 is finalized; adjust workload identity notes if needed. |
| C-15-02 | Spec 11 (IaC) must create Secret Manager resources, service accounts, and IAM bindings per this spec's definitions. If spec 11 diverges on service account naming or IAM role granularity, the `IF-SECRET-REF` contract breaks for spec 14. | 11 | Yes (spec 11 must follow the naming in §6.2.1 and §6.2.4) | @paul: confirm spec 11 treats §6.2 as its binding schema for secret + SA names. |
| C-15-03 | The existing codebase uses `MAINNET_WALLET_ADDRESS` and `MAINNET_ACCOUNT_ADDRESS` env vars with different semantics (API wallet vs main wallet). New production workers must clarify which var is which and assert at startup. Spec 14 must handle the transition from old `HYPERLIQUID_*` vars to `HLQ_SECRET_NAME`. | 14 | No (backward compatible if handled carefully) | @paul: decide whether to deprecate old env vars immediately or keep them for `.env` local-dev parity. |
| C-15-04 | Rotation runbook step 2 requires offline key generation. For a fully automated rotation (future), this step would need a Hardware Security Module (HSM) or a dedicated key-generation Cloud Function with no network egress. Currently out of scope for pilot. | Future | No | @paul: flag for post-pilot if regulatory or scale requirements demand fully automated rotation. |

---

### 6.8 Interface Contract Definition

> **Consuming agent instruction:** After filling §6.1–§6.7, copy the completed contract
> summary into the context pack §6 Interface Contract Registry. Find the row with
> `IF-SECRET-REF` and update its `Status` from `TBD` to `DEFINED` and its `Summary` column
> to the one-line description below. Do NOT edit any other row.

**Contract: `IF-SECRET-REF`**

| Attribute | Value |
|-----------|-------|
| Contract ID | `IF-SECRET-REF` |
| Owner prompt | 15 |
| Status | DEFINED |
| One-line summary | Secret naming `hlq-<env>-apiwallet-<strategy>-<symbol>` in Secret Manager; worker receives `HLQ_SECRET_NAME` env var (name only); fetches via ADC + Secret Manager SDK at startup; raw key never on disk; least-privilege `secretAccessor` on that one secret per worker SA. |
| Consumers | 11 (provisions resources), 12 (passes `HLQ_SECRET_NAME` to worker config), 14 (fetches and uses the key) |
| Key constraints | Trade-only API wallets (no withdrawal). `vault_address or account_address or wallet.address` fill-query resolution. Worker fails-fast if Secret Manager fetch fails. |
| Fill-query constraint | See §6.1.4; `MAINNET_ACCOUNT_ADDRESS` takes priority for fill queries. |
| Related locked decision | D8 |
| Related open questions | OQ-1 (KMS), OQ-2 (granularity), OQ-3 (withdrawal), OQ-6 (rotation overlap) |

---

## 7. Interface Contracts You Own

When writing the spec, you must define `IF-SECRET-REF` (the only contract this prompt owns)
and append it to the context pack §6 registry. The required fields to fill in the registry
row are:

- **Contract ID**: `IF-SECRET-REF`
- **Owner prompt**: 15
- **Consumers**: 11, 12, 14
- **Status**: DEFINED (change from TBD)
- **Summary**: "Secret naming `hlq-<env>-apiwallet-<strategy>-<symbol>` in Secret Manager;
  worker receives `HLQ_SECRET_NAME` env var; fetches via ADC at startup; raw key never on
  disk; least-privilege per-worker `secretAccessor`."

You do NOT own any other contract in the registry. Do not modify `IF-KILLSWITCH` (owned by
prompt 16) or any other row.

---

## 8. Acceptance Criteria

Paul reviews the completed spec against this checklist. The spec is **done** when every
item is checked:

- [ ] §6.1 Wallet architecture table has all required tiers (master, per-strategy API,
      Archon, Ethereum0422) with complete rows.
- [ ] §6.1.2 Delegation model is a numbered 5-step procedure (not prose).
- [ ] §6.1.3 Sub-account isolation map table is present and includes all known sub-accounts
      plus a `<new-strategy>` placeholder.
- [ ] §6.1.4 Fill-query resolution rule is documented and the delegation gotcha is
      explained.
- [ ] §6.2.1 Secret naming pattern matches context pack §5 exactly. Table of known secrets
      populated.
- [ ] §6.2.2 Secret JSON schema defined with all fields explained.
- [ ] §6.2.3 Secret versioning lifecycle explained (ENABLED → overlap → DISABLED → destroyed).
- [ ] §6.2.4 Access pattern shows all 5 steps: identity → ADC → env var → fetch → memory
      only. ASCII diagram present.
- [ ] §6.2.5 Contract summary table has all required rows.
- [ ] §6.3.1 Planned rotation runbook is a numbered checklist of ≥ 10 steps. No step
      requires more than one operator action.
- [ ] §6.3.2 Emergency rotation runbook is a numbered checklist of ≥ 10 steps. Step 2
      (revoke HL delegation) is the FIRST substantive action.
- [ ] §6.3.3 Rotation trigger automation is described (no code required, design only).
- [ ] §6.4 Secret hygiene covers all four sub-sections: git exclusion, log redaction,
      CI/CD, local dev.
- [ ] §6.4.2 `sanitize_for_log` contract signature is defined.
- [ ] §6.5 Audit and detection covers all three sub-sections. Alert table has all 4 rows.
      Cloud Logging query template is provided.
- [ ] §6.6 Blast-radius table has all 5 credential tiers. "Cannot withdraw" is explicitly
      stated for API wallet tier.
- [ ] §6.7 Cross-prompt conflicts table populated (or "No conflicts found" if clean).
- [ ] `IF-SECRET-REF` row updated to `DEFINED` status in context pack §6.
- [ ] All open questions (OQ-1 through OQ-7) are resolved in the spec body (decisions
      recorded, @paul flags noted for deferral items).
- [ ] Spec contains no `<!-- ... -->` unfilled placeholders.
- [ ] No hardcoded GCP project IDs in code examples (use the discover-at-runtime pattern).

---

## 9. Handoff

### Downstream prompts that consume this spec:

| Prompt | What they need from spec 15 |
|--------|-----------------------------|
| **11** `gcp-provisioning-iac` | The complete list of Secret Manager secrets to create (§6.2.1 table), service account names and IAM bindings (§6.2.4 steps 1 & 4), and audit log configuration (§6.5.1). |
| **12** `strategy-runtime-framework` | The `HLQ_SECRET_NAME` env var pattern (§6.2.4 step 3) — the worker runner must inject this var when launching a strategy×symbol process. |
| **14** `order-execution-layer` | The full `IF-SECRET-REF` contract (§6.2 entirely) — how to fetch the key, the fail-fast requirement, the `sanitize_for_log` contract, and the fill-query resolution rule. |

### One-paragraph summary for downstream agents:

Spec 15 defines the complete key management architecture for the Hyperliquid trading system.
The core model is: one offline master wallet (never touches runtime) delegates signing to
per-strategy×symbol API wallets (trade-only, no withdrawal rights). Each API wallet's
private key is stored in GCP Secret Manager under `hlq-<env>-apiwallet-<strategy>-<symbol>`.
Workers receive only the secret **name** via `HLQ_SECRET_NAME` env var and fetch the key at
startup via ADC — raw keys never touch disk. IAM is per-worker/per-secret so a single
compromised worker cannot read any other strategy's key. Rotation is a 10-step manual
runbook (90-day cadence) triggered by a Cloud Scheduler alert; emergency rotation starts
with on-chain delegation revocation on Hyperliquid (fastest containment) before any GCP
action. The `IF-SECRET-REF` contract is now DEFINED; prompts 11, 12, and 14 may proceed.
