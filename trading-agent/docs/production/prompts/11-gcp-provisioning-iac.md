# 11 — GCP Provisioning & IaC

> **Prompt for a consumer agent.** You will read this file and produce one production spec:
> `trading-agent/docs/production/specs/11-gcp-provisioning-iac.md`. Fill every section of
> the skeleton in §6 completely. Do not skip a heading; write "N/A — reason" if genuinely
> not applicable. Register your interface contracts (§7) in the shared context pack §6.

---

## 1. Role & mission

You are the **GCP Infrastructure & IaC architect** for the Hyperliquid trading system. Your
single deliverable is a complete, GCP-specific provisioning spec that covers every resource
the system touches: compute, storage, networking, IAM, secrets access, cost guardrails, and
the Terraform module structure that manages it all declaratively.

You do NOT choose the compute substrate — prompt 10 owns that decision and you consume it.
You do NOT define what secrets contain — prompt 15 owns that. You DO wire the IAM bindings
that let runtime identities access secrets, and you DO provision the infrastructure that
runs whatever substrate 10 chose.

Your spec must be complete enough that a single engineer (Paul) can run `terraform init &&
terraform apply -var-file=env/prod.tfvars` from a cold start and have a fully functional,
production-ready GCP environment within 30 minutes — with no manual click-ops required.

---

## 2. Required reading

Before writing a single line of your spec, read these files **in full**, in order:

1. `trading-agent/docs/production/01-shared-context-pack.md` — locked decisions, naming
   conventions, Interface Contract Registry, risk envelope.
2. `trading-agent/docs/production/specs/10-system-architecture.md` — the compute substrate
   decision (Cloud Run vs Compute Engine MIG vs Cloud Run Jobs), component map, concurrency
   model, and the seed definition of `IF-DEPLOY-ARTIFACT`. You cannot size or provision
   compute without this.
3. `trading-agent/docs/production/specs/15-key-management-security.md` — secret naming
   scheme (`hlq-<env>-<purpose>`), the `IF-SECRET-REF` contract (workload identity
   pattern, no long-lived keys), rotation runbook skeleton. You provision the Secret Manager
   resources and IAM bindings that fulfill `IF-SECRET-REF`.

If either spec 10 or 15 is not yet written, note its absence as a blocking dependency in
§5 (Open questions & defaults) and proceed with the most conservative reasonable assumption
— do NOT block the whole spec. State your assumption explicitly so Paul can override it.

---

## 3. Locked decisions

These are constraints from the shared context pack §2. Do not relitigate them.

| # | Decision you must honor |
|---|------------------------|
| D5 | GCP managed services only. **NO GKE**. Cost + reliability + management-effort optimized. |
| D6 | Compute substrate is whatever prompt 10 decided (Cloud Run always-on / CE MIG / Cloud Run Jobs). You provision it; you do not re-litigate it. |
| D7 | Risk envelope: $100–$1,000 total pilot capital, ≤2%/day max loss. Infrastructure cost must be proportionate — a $50/month infra bill is fine; a $500/month bill is not. |
| D8 | Secrets: GCP Secret Manager. No long-lived service-account key files at runtime. Rotation runbook required. |
| D10 | GCP project `derivatives-417104`, region `us-central1`. Do NOT hardcode in Terraform resource arguments — use variables with these as defaults. |
| D11 | Execution venue: Hyperliquid mainnet + testnet. Egress to both must be reachable from every compute component. |
| D12 | CI/CD on Cloud Build and/or GitHub Actions — prompt 19 owns the pipeline, but you must provision any Cloud Build triggers, service accounts, and Artifact Registry repos they depend on. |
| — | **Naming convention (mandatory):** `hlq-<env>-<component>[-<qualifier>]`, env ∈ {dev,stage,prod}. Terraform resource names and GCP display names must follow this. BQ dataset `hlq_telemetry` (existing — do not recreate). |
| — | **Terraform layout (mandatory):** `terraform/modules/<component>`, per-env variable files, remote state in GCS. |
| — | **Python 3.11, UV workspace monorepo.** Container images built from this repo. |

---

## 4. Scope & non-goals

### In scope (you decide these)

- Complete GCP resource inventory for pilot scale in `derivatives-417104` / `us-central1`.
- Terraform module structure: one module per logical component, per-env composition.
- Remote state backend: GCS bucket name, bucket config, state locking.
- IAM design: one least-privilege service account per component; workload-identity / ADC
  bindings; no long-lived key files.
- Networking: VPC, subnets, static egress IP, Cloud NAT, VPC connector (if Cloud Run),
  firewall rules, egress reachability to `api.hyperliquid.xyz` and
  `api.hyperliquid-testnet.xyz`.
- Cost model: per-resource monthly estimates at pilot scale (low/expected/high band),
  total monthly cap, Cloud Billing budget alert design.
- Bootstrapping runbook: one-time setup (state bucket, APIs, Workload Identity pool) before
  `terraform apply` works.
- Scaling model: how adding a new strategy×symbol worker is expressed declaratively
  (data-driven, not copy-paste Terraform).
- Drift detection approach and teardown procedure.
- Artifact Registry repo(s) for container images (consumed by CI/CD via `IF-DEPLOY-ARTIFACT`).
- Cloud Scheduler jobs for any cron/loop workloads (parameter sweeps, daily reviews, agent
  loops) — note their schedule but defer exact job payloads to owning prompts (21, 22, 23).

### Non-goals (these are owned by other prompts — reference by contract ID only)

| What | Owned by | How you reference it |
|------|----------|----------------------|
| What secrets contain (key material, wallet addresses) | Prompt 15 | `IF-SECRET-REF` — you provision the Secret Manager resource; 15 defines the value and rotation runbook. |
| Compute substrate choice (Cloud Run vs CE MIG vs Jobs) | Prompt 10 | Consume from spec 10. Do not re-litigate. |
| Strategy logic, worker concurrency, allocation | Prompt 12 | You provision the *container* or *VM* that runs the worker; 12 defines what runs inside. |
| Market data schemas | Prompt 13 | You provision GCS/BQ storage; 13 defines schemas. |
| Order execution idempotency, reconciliation | Prompt 14 | 14 owns execution logic; you provision any Pub/Sub topics it needs. |
| Risk gate semantics, kill-switch channel | Prompt 16 | You provision any Pub/Sub topic wired to the kill switch; 16 defines the protocol. |
| Metrics/logs/traces/SLOs/alerting policies | Prompt 17 | You enable Cloud Monitoring & Logging APIs and provision log sinks; 17 defines alert policies and metric descriptors. |
| CI/CD pipeline logic, build steps | Prompt 19 | You provision Cloud Build trigger infrastructure (SA, Artifact Registry); 19 defines the pipeline YAML. |
| Agent roles, autonomy | Prompt 22 | 22 defines what agents can do; you ensure the infra service accounts have only what the components need. |

---

## 5. Open questions & defaults

For each question below, use the stated default unless spec 10 or 15 contradicts it or
Paul has overridden it. Record your choice explicitly in the spec.

| # | Question | Default | Flag for @paul? |
|---|----------|---------|----------------|
| Q1 | **Single project vs project-per-env?** Dev, stage, prod all share `derivatives-417104`, differentiated by resource naming (`hlq-dev-*` / `hlq-stage-*` / `hlq-prod-*`) and labels (`env=dev`). | Single project, env via naming/labels for pilot. Migrate to separate projects if capital exceeds $10k or audit requirements change. | Flag if Paul wants hard billing isolation now. |
| Q2 | **Terraform state bucket name?** | `hlq-tfstate-derivatives-417104` in `us-central1`, versioning enabled, uniform bucket-level access, 90-day object versioning retention. | No — derive from project ID to guarantee global uniqueness. |
| Q3 | **Hard monthly budget cap?** Pilot capital $100–$1,000; infra should be small fraction of that. | $75/month hard cap with budget alerts at 50% ($37.50) and 90% ($67.50). Cloud Billing budget set on project with email + Pub/Sub alert. | Flag if Paul wants a different ceiling. |
| Q4 | **Compute substrate (if spec 10 is unavailable)?** | Assume **Cloud Run always-on** (min-instances=1 per worker, CPU always allocated) since bots need persistent WebSocket connections. Revisit when 10 is written. | Yes — blocking on spec 10; flag this assumption prominently. |
| Q5 | **How are new strategy×symbol workers declared?** | A `workers` list variable in `terraform/modules/strategy-worker/` drives a `for_each` loop. Adding a worker = adding one map entry to `tfvars`. No copy-paste. | No. |
| Q6 | **Static egress IP / Hyperliquid allowlisting?** | Hyperliquid's public API does not currently require IP allowlisting. Provision a Cloud NAT with a reserved static external IP anyway for observability (egress IP visible in HL logs) and future allowlisting. | Flag if Paul has confirmed HL allowlisting requirements. |
| Q7 | **VPC design?** | One custom-mode VPC (`hlq-prod-vpc`), one subnet per env tier (`hlq-prod-subnet` 10.10.0.0/24), Private Google Access enabled, no public IPs on compute nodes, all egress via Cloud NAT. VPC connector for Cloud Run if substrate = Cloud Run. | No — standard for a small single-region system. |
| Q8 | **Artifact Registry: one repo or per-env?** | One repo (`hlq-prod-images`, us-central1), images tagged by env+semver (e.g. `prod-1.2.3`). Dev/stage use same repo with different tags. Simplifies pilot ops; split if attack surface becomes a concern. | No. |
| Q9 | **Cloud Scheduler region?** | `us-central1` — same region as all other resources to minimize cross-region latency for scheduler→Cloud Run invocations. | No. |
| Q10 | **BQ dataset — existing `hlq_telemetry`?** | Do NOT recreate or manage the existing dataset with Terraform (to avoid import conflicts). Document it as an adopted resource. Terraform manages only **new** BQ resources (e.g. tables added post-pilot, new datasets). | Flag if Paul wants to bring existing BQ under Terraform state. |

---

## 6. Spec skeleton to fill

> The consuming agent MUST produce a spec that contains exactly these sections, with every
> table fully populated and every checklist item addressed. Write "TBD — reason" only if
> you are genuinely blocked on an upstream spec; otherwise decide and explain.

---

### 6.1 GCP Resource Inventory (pilot scale, `derivatives-417104` / `us-central1`)

Produce a table with **one row per resource instance** (not per resource type). For Cloud
Run services or CE instances, one row per component (e.g. one row for the strategy-worker
service, not one row per worker instance — use Q5's `for_each` model). Include:

| Column | What to fill |
|--------|-------------|
| Resource type | GCP product (e.g. Cloud Run Service, GCS Bucket, BQ Dataset) |
| Name (exact, per naming convention) | `hlq-<env>-<component>[-<qualifier>]` |
| Purpose | One sentence: what breaks if this is missing |
| Configuration | Key settings (e.g. `min-instances=1, max-instances=4, cpu=1, memory=512Mi`) |
| IAM principals | Which service account(s) act on this resource |
| Monthly cost estimate (USD) | Low / expected / high at pilot scale |
| Terraform module | Which `terraform/modules/<x>` manages it |

Required resource categories (every row must appear — do not omit a category):

- **Compute** — whatever substrate spec 10 chose (Cloud Run services / CE MIG / Cloud Run Jobs)
  for: strategy workers (one service/template, N instances), the ops-agent (if any), the
  forward observer / exit tuner (if running continuously vs on-demand).
- **Artifact Registry** — container image repo(s); consumed by `IF-DEPLOY-ARTIFACT`.
- **Secret Manager** — one secret resource per secret defined by spec 15 / `IF-SECRET-REF`
  (list them; contents not your concern). Include the `hlq-prod-apiwallet-*` secrets.
- **Cloud Monitoring + Cloud Logging** — log sink(s) to BQ or GCS for retention; Workspace
  is project-level (no extra cost). Note: alert policies are prompt 17's job — you enable
  the APIs and provision any log-based metric infrastructure.
- **BigQuery** — `hlq_telemetry` (existing, adopted, not Terraform-managed); any NEW tables
  or datasets you need to create.
- **GCS** — telemetry bucket (`TELEMETRY_GCS_BUCKET`); Terraform state bucket; any other
  buckets (backtest cache, log export, etc.).
- **Pub/Sub** — any topics/subscriptions needed (kill-switch channel per prompt 16; Cloud
  Scheduler→worker HTTP or Pub/Sub triggers; billing budget alerts).
- **Cloud Scheduler** — cron jobs for agent loops, daily P&L reviews, parameter sweeps,
  backtest jobs. List schedule, target, and owning prompt for payload definition.
- **VPC + Networking** — VPC, subnets, Cloud NAT, static external IP, VPC connector (if
  Cloud Run), firewall rules.
- **Service Accounts** — one row per SA (see §6.3 for the full IAM design table).
- **Cloud Build** — trigger(s) and SA (CI/CD; payload defined by prompt 19).
- **Cloud Billing Budget** — budget alert resource (GCP `google_billing_budget` Terraform
  resource or equivalent).
- **IAM / Workload Identity** — Workload Identity Pool + Provider (if Cloud Run uses WIF);
  or ADC-via-SA-attachment (if CE).

---

### 6.2 Cost Model & Monthly Estimate

Fill this table. Derive each number from official GCP pricing (us-central1, as of
2026-07-18). Show your arithmetic inline or in a footnote.

| Resource | Low (USD/mo) | Expected (USD/mo) | High (USD/mo) | Driver |
|----------|-------------|------------------|---------------|--------|
| Compute (workers) | | | | |
| Compute (ops/agent processes) | | | | |
| Artifact Registry | | | | |
| Secret Manager (API calls + storage) | | | | |
| GCS (telemetry + state + cache) | | | | |
| BigQuery (query + streaming inserts) | | | | |
| Cloud Monitoring (custom metrics + log ingestion) | | | | |
| Pub/Sub | | | | |
| Cloud Scheduler | | | | |
| Cloud NAT (egress data) | | | | |
| Cloud Build (CI/CD minutes) | | | | |
| Misc (DNS, KMS if used, BQ storage) | | | | |
| **TOTAL** | | | | |

Then answer:

1. **Top 3 cost drivers** at pilot scale and what would cause them to spike.
2. **Cost guardrail design** — exact `google_billing_budget` Terraform resource config:
   budget amount, alert thresholds (50%, 90%, 100%), notification channels (Pub/Sub topic
   `hlq-prod-billing-alerts` + email `paulowe.ai@gmail.com`), and what happens at 100%
   (recommended: automated alert only at pilot scale; do NOT auto-disable billing — that
   stops the bots).
3. **Cost scaling projection** — if we double the number of strategy×symbol workers (from
   pilot N to 2N), what is the new expected monthly total? Is the cost model linear?

---

### 6.3 IAM Design

Produce a table with **one row per service account**:

| SA name (email) | Purpose | Roles / bindings (least privilege) | Workload identity binding | Long-lived key? |
|-----------------|---------|-------------------------------------|--------------------------|-----------------|
| `hlq-prod-strategy-worker@...` | Runs strategy workers | ... | ... | NO |
| `hlq-prod-cicd@...` | Cloud Build CI/CD | ... | ... | NO |
| ... | | | | |

Rules to enforce:
- **No SA may have `roles/owner` or `roles/editor`** — always custom or predefined roles.
- **No long-lived key files** — use Workload Identity Federation (Cloud Run) or SA attachment
  to VM (Compute Engine). If spec 10 chose CE, use SA attachment; if Cloud Run, use WIF or
  the built-in identity.
- **Secret Manager access** follows `IF-SECRET-REF`: each SA gets
  `roles/secretmanager.secretAccessor` scoped to only the secrets it needs (resource-level
  binding, not project-level).
- **BQ access** — telemetry writer SA gets `roles/bigquery.dataEditor` on dataset
  `hlq_telemetry` only.
- **GCS access** — telemetry writer gets `roles/storage.objectCreator` on telemetry bucket
  only; Terraform state SA gets `roles/storage.objectAdmin` on state bucket only.
- List the **Workload Identity Pool** name and provider if Cloud Run is the substrate.

---

### 6.4 Networking Design

Cover all of these — use a diagram (ASCII is fine) plus a prose table:

1. **VPC topology:** name, mode (custom), subnets (name, CIDR, region, Private Google Access).
2. **Cloud NAT:** name, router name, static external IP name (for Hyperliquid egress).
   Answer: does Hyperliquid require IP allowlisting? If unknown, state assumption and flag
   `@paul`.
3. **VPC connector** (only if Cloud Run substrate): name, CIDR range, throughput.
4. **Firewall rules:** ingress rules (health checks, Cloud Run→worker if internal), egress
   rules (allow HTTPS to `api.hyperliquid.xyz:443`, `api.hyperliquid-testnet.xyz:443`;
   allow Google APIs; deny all other egress by default).
5. **Private vs public IPs:** no public IPs on compute nodes; Cloud Run services internal
   (no unauthenticated public ingress) unless a specific component needs it (state which).
6. **DNS:** any custom DNS needed? (Probably not at pilot scale — note if so.)

---

### 6.5 Terraform Module Map

Produce this table:

| Module path | Manages | Key input variables | Key outputs | Env composition |
|-------------|---------|--------------------|-----------:|-----------------|
| `terraform/modules/networking` | VPC, subnets, NAT, static IP, VPC connector, firewall | `project_id`, `env`, `region`, `subnet_cidr` | `vpc_id`, `subnet_id`, `nat_ip`, `connector_id` | Used by all envs |
| `terraform/modules/iam` | Service accounts, WIF pool/provider, IAM bindings | `project_id`, `env`, `secret_ids`, `bq_dataset_id` | `sa_emails` map | Used by all envs |
| `terraform/modules/secrets` | Secret Manager secret resources (not values) | `project_id`, `env`, `secret_names` list | `secret_ids` map | Used by all envs |
| `terraform/modules/artifact-registry` | Docker repo(s) | `project_id`, `env`, `region` | `repo_url` | Usually prod-only |
| `terraform/modules/strategy-worker` | Compute resources for workers (Cloud Run / CE) | `project_id`, `env`, `workers` map, `image_tag`, `sa_email`, `connector_id` | `worker_urls` map | Per env; `for_each` over `workers` |
| `terraform/modules/storage` | GCS buckets (telemetry, state, cache) | `project_id`, `env`, `buckets` list | `bucket_names` map | Used by all envs |
| `terraform/modules/bigquery` | Any new BQ datasets/tables (not existing `hlq_telemetry`) | `project_id`, `env`, `datasets` | `dataset_ids` | Used by all envs |
| `terraform/modules/scheduler` | Cloud Scheduler jobs | `project_id`, `env`, `region`, `jobs` map | `job_names` | Used by all envs |
| `terraform/modules/pubsub` | Pub/Sub topics + subscriptions | `project_id`, `env`, `topics` map | `topic_ids` map | Used by all envs |
| `terraform/modules/monitoring` | Log sinks, log-based metrics, billing budget | `project_id`, `env`, `budget_usd`, `alert_email` | `sink_ids` | Used by all envs |
| `terraform/modules/cicd` | Cloud Build triggers, SA, Artifact Registry IAM | `project_id`, `env`, `repo`, `branch` | `trigger_ids` | Usually prod+stage |

For each module, the consumer must also specify:
- **File layout** within the module (`main.tf`, `variables.tf`, `outputs.tf`, `versions.tf`).
- **Provider requirements** (google >= 5.x, google-beta if needed).
- **Variable strategy:** what is hardcoded in the module vs passed in from the env-level
  `tfvars`? Rule: nothing env-specific is hardcoded in a module.

Then describe the **per-env composition pattern**:

```
terraform/
  modules/              # reusable modules (no provider block)
  envs/
    dev/
      main.tf           # instantiates modules with dev tfvars
      terraform.tfvars  # dev-specific variable values
      backend.tf        # GCS state: hlq-tfstate-.../dev/terraform.tfstate
    stage/
      ...               # same structure
    prod/
      ...
  shared/
    versions.tf         # provider version constraints (shared)
    locals.tf           # project_id, region (read from env vars at plan time)
```

---

### 6.6 Scaling Model: Adding New Workers Declaratively

Show the exact Terraform variable schema for adding a new strategy×symbol worker. Example:

```hcl
# In terraform/envs/prod/terraform.tfvars
workers = {
  "dc_adaptive-HYPE-prod" = {
    strategy   = "dc_adaptive"
    symbol     = "HYPE"
    env        = "prod"
    image_tag  = "prod-1.2.3"
    cpu        = "1"
    memory     = "512Mi"
    min_instances = 1
    max_instances = 2
    secret_refs = ["hlq-prod-apiwallet-dc_adaptive-HYPE"]
  }
  # Adding a new worker = adding one block here. No other files change.
}
```

State explicitly: what is the maximum number of workers the module supports before
additional Terraform changes are needed? (It should be unlimited within GCP quotas.)

Document the **quota implications**: Cloud Run services per region, CE instances, GCS
bucket limits, Secret Manager secrets — state the GCP default limits and how many pilot
workers fit comfortably within them.

---

### 6.7 Bootstrapping Runbook

A step-by-step procedure to go from zero (fresh GCP project) to a running `terraform apply`
in the correct order. Number each step. Include:

1. Enable required GCP APIs (list every API needed: `run.googleapis.com`,
   `secretmanager.googleapis.com`, etc.). Provide the `gcloud services enable` command.
2. Create the Terraform state bucket (`hlq-tfstate-derivatives-417104`) with versioning
   and uniform ACL. Show the `gcloud` or `gsutil` command.
3. Create the bootstrap service account (used only for the first `terraform apply`) and
   grant it minimal permissions. State exactly what permissions are needed.
4. Run `terraform init` in each env directory (show the `backend.tf` config).
5. Run `terraform plan` — review and sign off on the plan output checklist (list what to
   look for).
6. Run `terraform apply` — ordered by module dependency (networking → iam → secrets →
   storage → compute → scheduler).
7. Post-apply smoke tests — for each critical resource, state the `gcloud` command that
   confirms it exists and is healthy.
8. After bootstrap: revoke/delete the bootstrap SA (or reduce to read-only). Explain the
   ongoing ops SA model.

---

### 6.8 `terraform plan/apply` Runbook (Ongoing Operations)

For day-to-day infra changes:

1. **Branch + PR model** — all Terraform changes go through a PR; `terraform plan` runs in
   CI (prompt 19 owns the pipeline, you provision the Cloud Build trigger SA and bucket
   read permissions).
2. **Plan review checklist** — a list of things to check before approving any apply:
   - No `destroy` operations on stateful resources (BQ, GCS, Secret Manager) without
     explicit human approval.
   - No changes to IAM bindings that add broad roles (`editor`, `owner`).
   - Cost delta: estimate the monthly cost change from the plan.
3. **State locking** — GCS state backend provides locking; document what to do if a lock
   is stuck (`terraform force-unlock <lock-id>`).
4. **Drift detection** — schedule a `terraform plan -detailed-exitcode` run (Cloud Scheduler
   or CI cron) daily or on-demand; alert if exit code = 2 (diff found). Route alert to
   `paulowe.ai@gmail.com`.

---

### 6.9 Teardown Procedure

For each environment, the procedure to destroy resources **safely**:

1. Stop all strategy workers first (pause bots, wait for open positions to close or force
   flat via kill switch — prompt 16 owns the mechanism, reference it here).
2. Export all BQ data and telemetry to GCS before destroying compute.
3. Run `terraform destroy` with explicit `-target` ordering: compute first, then scheduler/
   pubsub, then storage (after export), then secrets, then networking, then IAM.
4. State which resources **must NOT be destroyed automatically** (e.g. the BQ `hlq_telemetry`
   dataset — it holds trading history; protect with `prevent_destroy = true` in Terraform).
5. Post-teardown: confirm via `gcloud asset search-all-resources` that no billable resources
   remain.

---

## 7. Interface contracts you own

You must APPEND these two rows to the Interface Contract Registry in
`trading-agent/docs/production/01-shared-context-pack.md` §6. Do not edit any existing row.
For each contract, fill in the Summary field with the exact wire format you define in §6 of
your spec.

### Contract: `IF-RESOURCE-INVENTORY`

| Field | Value |
|-------|-------|
| Contract ID | `IF-RESOURCE-INVENTORY` |
| Owner prompt | 11 |
| Consumers | 10 (substrate sizing), 17 (log sinks + monitoring API enablement), 19 (Artifact Registry repo URL for image push), 22 (SA emails for agent identity) |
| Status | Fill in when spec is written |
| Summary | The canonical GCP resource inventory table (§6.1). Consumers look up resource names, SA emails, topic IDs, bucket names, and repo URLs here — do not redeclare them. |

### Contract: `IF-TF-MODULE-MAP`

| Field | Value |
|-------|-------|
| Contract ID | `IF-TF-MODULE-MAP` |
| Owner prompt | 11 |
| Consumers | 10 (substrate module), 19 (CI/CD provisions Artifact Registry via this module map), 22 (agent infra uses this to know what SA email to assume) |
| Status | Fill in when spec is written |
| Summary | The Terraform module map (§6.5) defining `terraform/modules/<component>` paths, key inputs/outputs, and the per-env composition pattern. Adding a new worker = one `tfvars` block; no module changes needed. |

When you write your spec, also confirm that `IF-SECRET-REF` (owned by prompt 15) and
`IF-DEPLOY-ARTIFACT` (owned by prompt 19, seeded by prompt 10) are correctly referenced
in §6.3 (IAM bindings for secret access) and §6.1 (Artifact Registry row) respectively.
Do NOT redefine those contracts — consume them by ID.

---

## 8. Acceptance criteria

Paul (or a reviewing agent) checks the spec against this list before approving it. Every
item must be satisfied; a "partial" is a fail.

### Completeness

- [ ] Every resource category in §6.1 has at least one row; no category is omitted.
- [ ] Every row in the resource inventory has a monthly cost estimate (not "TBD").
- [ ] Cost model §6.2 has a filled total table with low/expected/high and top-3 drivers.
- [ ] Budget alert `google_billing_budget` Terraform resource is fully specified.
- [ ] IAM table §6.3 has one row per service account; no SA has `roles/editor` or `roles/owner`.
- [ ] No long-lived SA key files anywhere in the design.
- [ ] Networking section §6.4 covers all 6 sub-topics (VPC, NAT, VPC connector, firewall,
  public-vs-private, DNS).
- [ ] Terraform module map §6.5 has one row per module; each module has file layout specified.
- [ ] Worker scaling model §6.6 includes the exact `tfvars` schema and quota analysis.
- [ ] Bootstrapping runbook §6.7 is fully numbered with exact `gcloud` commands.
- [ ] Ongoing ops runbook §6.8 covers plan review checklist, state locking, and drift detection.
- [ ] Teardown §6.9 lists resources with `prevent_destroy = true`.
- [ ] Both `IF-RESOURCE-INVENTORY` and `IF-TF-MODULE-MAP` are appended to the context pack §6.

### Correctness

- [ ] All resource names follow `hlq-<env>-<component>[-<qualifier>]` exactly.
- [ ] No GKE resources appear anywhere.
- [ ] No hardcoded project IDs in Terraform module files (only in `tfvars`).
- [ ] Monthly total (expected) does not exceed $75 at pilot scale.
- [ ] Secret Manager bindings are resource-scoped, not project-scoped.
- [ ] BQ `hlq_telemetry` is marked "adopted, not Terraform-managed" with a note on how to
  import it later if desired.
- [ ] `IF-SECRET-REF` and `IF-DEPLOY-ARTIFACT` are referenced, not redefined.
- [ ] Egress to `api.hyperliquid.xyz:443` and `api.hyperliquid-testnet.xyz:443` is explicitly
  allowed in firewall rules; default-deny-all-other-egress is stated.

### Scope discipline

- [ ] Spec does not decide the compute substrate — it states "per spec 10" and provisions
  whatever was decided there.
- [ ] Spec does not define secret values or rotation cadence — it defers to `IF-SECRET-REF`
  and spec 15.
- [ ] Spec does not define alert policy thresholds or SLO targets — it defers to prompt 17.
- [ ] Spec does not define CI/CD build steps — it defers to prompt 19 (you provision the SA
  and trigger resource, not the pipeline YAML).

### Self-consistency

- [ ] SA emails in §6.3 match the SA names referenced in §6.1 resource rows.
- [ ] Module names in §6.5 match the `terraform/modules/<component>` paths referenced in §6.1.
- [ ] Budget cap in §6.2 is consistent with Q3 default ($75/month) or explicitly overridden
  with Paul's approval noted.

---

## 9. Handoff

When your spec is complete, include this section at the bottom of the written spec file:

### Contracts registered

- `IF-RESOURCE-INVENTORY` — appended to context pack §6.
- `IF-TF-MODULE-MAP` — appended to context pack §6.
- Confirmed consumption (not redefinition) of: `IF-SECRET-REF`, `IF-DEPLOY-ARTIFACT`.

### Open cross-prompt conflicts for @paul

List any conflicts or ambiguities discovered during spec writing that require Paul's
decision. Format each as:

> **Conflict/Flag N:** [what the issue is] — [which prompts are in tension] — [recommended
> resolution] — **Needs: Paul decision / Prompt X revision / No action needed.**

Anticipated flags to escalate if not resolved by upstream specs:
- If spec 10 is unavailable: state your compute assumption and flag it.
- If spec 15 does not enumerate secrets per worker: you cannot fully populate §6.1 Secret
  Manager rows — flag it.
- Hyperliquid IP allowlisting: unknown at time of writing; flag for Paul to confirm with HL
  docs or support before go-live.
- Billing budget ownership: who gets paged if budget hits 90%? Flag if Paul wants a second
  notification channel (Slack, PagerDuty, etc.) beyond email.

### Downstream prompts that consume this spec

| Prompt | What they take from spec 11 |
|--------|-----------------------------|
| 12 (strategy-runtime-framework) | Compute resource names, SA email for worker identity, VPC connector ID |
| 13 (market-data-ingestion) | GCS bucket name (telemetry), BQ dataset ID, Pub/Sub topic IDs |
| 14 (order-execution-layer) | Pub/Sub topic for fill events / kill-switch, SA email for execution |
| 17 (observability-monitoring) | Log sink destinations, Cloud Monitoring API enabled, SA for metric writing |
| 19 (cicd-release) | Artifact Registry repo URL (`IF-DEPLOY-ARTIFACT`), Cloud Build trigger SA email |
| 22 (agent-roles-responsibilities) | SA emails for each agent role identity, Cloud Scheduler job names |

### One-paragraph summary to pass to downstream agents

> Spec 11 defines the complete GCP resource inventory, Terraform module map, IAM design,
> networking topology, cost model, and operational runbooks for the Hyperliquid trading
> system at pilot scale in `derivatives-417104` / `us-central1`. All compute is provisioned
> per the substrate decision in spec 10 (default assumption: Cloud Run always-on if spec 10
> is unavailable). Workers are declared data-driven via a `workers` map in `tfvars` — adding
> a new strategy×symbol pair requires one block, no module changes. IAM follows least-
> privilege, no long-lived keys, workload-identity / ADC throughout. Monthly cost target is
> ≤$75 (expected), hard-capped at $75 via `google_billing_budget`. Resource names, SA
> emails, bucket names, topic IDs, and Terraform module paths are the canonical reference for
> all other Tier 2–4 specs — look them up in `IF-RESOURCE-INVENTORY` and `IF-TF-MODULE-MAP`.
