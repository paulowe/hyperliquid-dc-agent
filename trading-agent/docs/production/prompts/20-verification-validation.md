# Prompt 20 — Verification & Validation

> **Tier 3 prompt.** Hand this file, plus the context pack path and the upstream spec paths
> listed below, to a fresh Claude agent. The agent fills the embedded spec skeleton (§6) and
> writes the result to `trading-agent/docs/production/specs/20-verification-validation.md`.
> It also appends the owned contract to the context pack §6 registry.

---

## 1. Role & mission

You are authoring the **Verification & Validation spec** for the Hyperliquid production trading
system. This spec owns the **pre-promotion gate pipeline**: the staged sequence of checks a
strategy configuration must clear before it is allowed to trade real capital, and the
demotion/rollback criteria that remove it from live trading when it degrades.

Your single deliverable is a complete, unambiguous spec that any engineer (or a future build
agent) can implement from scratch with no further design decisions. Every promotion stage must
be implementable as a deterministic pass/fail evaluation against observable metrics. Every
threshold must be a number, not a description.

This is NOT a runtime risk gate (that is prompt 16). This is pre-promotion validation — the
quality bar a strategy must clear before the system trusts it with live capital. Prompt 19
(CI/CD) consumes your gate output to block or allow releases. Prompt 21 (tuning) consumes your
demotion criteria to trigger re-optimization. Prompt 24 (evals) consumes your `IF-PROMOTION-GATE`
object as a scored evidence record.

---

## 2. Required reading

Read these documents **in full** before touching the spec skeleton:

1. `trading-agent/docs/production/01-shared-context-pack.md` — locked decisions (especially
   D7 risk envelope, D11 testnet/mainnet), naming conventions §5, contract registry §6 (the
   `IF-PROMOTION-GATE` row is yours to define), ownership map §8.
2. Upstream spec `specs/12-strategy-runtime-framework.md` — the `IF-STRATEGY-API` and
   `IF-SIGNAL-SCHEMA` contracts; strategy worker identity format
   (`worker/<strategy>/<symbol>/<env>`); how capital is allocated per worker. If this spec
   does not yet exist, use the registry entry and context pack §7 as ground truth.
3. Upstream spec `specs/16-risk-gates-killswitch.md` — the `IF-GATE-DECISION` and
   `IF-KILLSWITCH` contracts; pilot limit values (§6.2 limit table); which gates must be
   exercised during testnet promotion testing (minimum: G5 daily-loss, G8 kill-switch state,
   CB1 loss-streak breaker). If this spec does not yet exist, use the registry entry and
   prompt 16 §6.2 defaults as ground truth.
4. Upstream spec `specs/19-cicd-release.md` — the `IF-DEPLOY-ARTIFACT` contract; how CI/CD
   consumes the promotion gate verdict to block or allow a release to production. If this spec
   does not yet exist, note the dependency explicitly and use the registry entry.

Additionally, skim these existing repo modules for grounding before filling the skeleton:

- `trading-agent/src/backtesting/` — `engine.py`, `sweep.py`, `metrics.py`: understand
  `BacktestEngine`, `ParameterSweep`, `compute_metrics()`, `BacktestMetrics` field names.
  These are the existing tools Stage 1 (backtest) invokes directly.
- `trading-agent/src/forward_observer/` — `observer.py`, `scorer.py`: understand
  `ForwardObserver`, `ObserverConfig`, `score_all_configs()`. This is the tool Stage 3
  (forward-observe) invokes directly.

---

## 3. Locked decisions

Honor all context pack §2 locked decisions without relitigating them. Key ones for this spec:

| # | Decision | Implication for this spec |
|---|----------|--------------------------|
| D2 | Agents autonomous within hard risk limits; breach → human gate | Auto-vs-human gate rules in each promotion stage must respect this. Agents may run stages 1–3 autonomously; stages 4–5 (live capital) require Paul's explicit approval. |
| D7 | Pilot: $100–$1,000 capital, ≤2%/day max loss | All dollar-denominated thresholds (drawdown limits, canary capital) must fit inside this envelope. |
| D11 | Testnet for validation; mainnet for live trading | Stage 2 (testnet soak) runs against `https://api.hyperliquid-testnet.xyz`. Stage 3 forward-observer runs against mainnet in shadow mode (no orders placed). |
| Context pack §7 | Round-trip taker fee ≈ 0.07% (0.035%/side) | Fee-ratio threshold is one of the primary acceptance gates. A config that spends >30% of gross P&L on fees must be rejected even if net P&L is positive. |
| Context pack §7 | Fills recorded on main/account wallet | All live P&L evidence links in `IF-PROMOTION-GATE` must reference the main/account wallet (`MAINNET_ACCOUNT_ADDRESS`), not the API wallet. |

Additional local locked decisions for this spec:

| # | Decision |
|---|----------|
| L1 | **Fail-closed**: a stage with insufficient data (fewer than the minimum trade count) produces a `hold` verdict, never `promote`. Insufficient evidence is not the same as passing. |
| L2 | **Out-of-sample required**: the sweep optimization window and the promotion evaluation window must not overlap. A config evaluated on the same data it was tuned on produces a `reject` verdict regardless of metrics. |
| L3 | **Backtest→live parity check is mandatory before Stage 4**: if live/testnet metrics diverge from backtest by more than the defined tolerance on any tracked metric, the config is blocked at Stage 2 regardless of absolute performance. |
| L4 | This spec owns promotion criteria and demotion criteria. It does NOT own runtime risk limits (those are prompt 16's domain, referenced by name only). It does NOT own CI/CD mechanics (prompt 19's domain). It does NOT own param tuning (prompt 21's domain). |
| L5 | All `IF-PROMOTION-GATE` objects are append-only records. They are never mutated after emission; a new evaluation produces a new object. They accumulate as evidence for prompt 24 (evals). |

---

## 4. Scope & non-goals

**This spec OWNS:**

- The five-stage promotion pipeline definition (Backtest → Testnet Soak → Forward-Observe →
  Canary Live → Full Pilot), including: entry criteria, what is measured, minimum duration and
  sample size, exit/promote criteria, and auto-vs-human gate rule for each stage.
- The `IF-PROMOTION-GATE` object schema (the promotion verdict object consumed by prompts 19,
  21, and 24).
- The acceptance thresholds table with concrete, grounded pilot defaults.
- Statistical rigor rules: minimum sample sizes, out-of-sample enforcement, walk-forward
  validation, and live-vs-backtest divergence detection.
- Backtest→live parity check specification (fee model, slippage, fill assumptions, divergence
  tolerance).
- The pre-live checklist (keys, gates, telemetry, kill switch, reconciliation, capital).
- Demotion and rollback criteria: when a live strategy is auto-demoted back to observe.

**Explicit non-goals (do NOT decide these — defer to owning prompt):**

- Runtime risk gates (per-Signal pass/fail during live trading) → prompt 16. Reference its
  gate names (G1–G9, CB1–CB4) and limit params by name; do NOT redefine their logic here.
- CI/CD pipeline mechanics, artifact naming, deploy rollback procedures → prompt 19. You
  produce the `IF-PROMOTION-GATE` verdict; prompt 19 consumes it to gate a release.
- Parameter tuning algorithms, optimization loop → prompt 21. You produce the demotion signal
  that triggers re-tuning; you do NOT define how tuning is done.
- Agent roles, approval workflows beyond "human-gated" → prompt 22.
- Evaluations framework → prompt 24. You provide the evidence record; prompt 24 scores it.
- Infrastructure for running testnet soak or forward-observer → prompt 11.
- Observability wiring, metric sinks → prompt 17. You name the metrics you require; prompt 17
  builds the sinks.
- Strategy signal logic — you treat strategy as a black box that produces trades.

---

## 5. Open questions & defaults

Decide each of the following in the spec. The default is the safe/conservative answer.
Flag anything that genuinely requires Paul's input as `@paul`.

| # | Question | Default | Rationale |
|---|----------|---------|-----------|
| Q1 | Minimum trade count before trusting any metric (win rate, profit factor) | **30 trades** | Below 30, binomial confidence intervals on win rate are too wide to be actionable. At 60% WR, n=30 gives ±18pp CI at 95%; n=30 is the floor for Stage 2 (testnet). Raise to 50 for Stage 4 (canary live). |
| Q2 | Testnet soak minimum duration | **5 calendar days** | A DC strategy at 2% threshold generates ~4 lifecycle events/day (from HYPE scaling laws empirical data). 5 days × 4 events/day = ~20 potential trades — tight but acceptable when combined with the 30-trade floor (the binding constraint). Extend to 7 days if trade count not reached. |
| Q3 | Minimum profit factor for promotion | **1.3** (Stage 2 testnet), **1.5** (Stage 4 canary), **1.5** (Stage 5 full pilot) | Below 1.3, the strategy is too close to breakeven to absorb parameter drift and execution variance. 1.5 is the long-run target. DC Overshoot empirical: 2% threshold on HYPE achieved PF 3.40 on 7d backtest — the bar is achievable. |
| Q4 | Minimum net win rate | **55% net of fees** | Gross WR of ~65% maps to net ~55–60% at 2% threshold. Below 55% net, expected loss per trade is negative with standard TP/SL ratios. |
| Q5 | Maximum fee ratio (fees as % of gross P&L) | **30%** | Empirical: at threshold=0.002 (HYPE live), fees were 275% of gross — a catastrophic failure mode. At threshold=0.02 (optimal), fees should be well under 10% of gross. 30% is a generous ceiling that still filters fee-dominated configs. Reject if `fee_pct_of_gross > 30`. |
| Q6 | Maximum drawdown as % of deployed capital for promotion | **10%** (Stage 2/3), **5%** (Stage 4/5) | At $100 pilot capital, 10% = $10 max backtest drawdown to qualify. Tighter for live stages to protect real capital. |
| Q7 | Maximum reversal count / trade | **0.25 reversals per trade** (i.e. max 25% of trades end in reversal) | Reversals are structurally expensive: reversal loss ≈ threshold (by DC mechanics). At 2% threshold, each reversal costs ~2% of position. >25% reversal rate makes the strategy mechanically unprofitable under any TP setting. |
| Q8 | Walk-forward validation windows | **Training: 14 days, Validation: 7 days, step: 7 days** | Creates ~3 folds per month of data. Optimal params must be in the top quartile in at least 2 of 3 out-of-sample windows. A config that wins only the in-sample window is an overfit. |
| Q9 | Live-vs-backtest divergence tolerance | **±20pp on win rate, ±0.5 on profit factor** | Backtest is idealized (taker fill, no partial fills, no latency). A 10–15pp degradation is expected in live; 20pp flags a model failure (e.g. fee model wrong, slippage underestimated). |
| Q10 | Canary capital (Stage 4) | **$50** (or 5% of `PILOT_CAPITAL_USD`, whichever is smaller) | Minimal real-capital exposure during first live validation. Must be within context pack §4 risk envelope. @paul: confirm this is acceptable as the canary size. |
| Q11 | Canary stage minimum duration and trade count | **7 calendar days, min 20 trades** | Shorter than testnet soak because the forward observer has already validated DC event rate. 20 trades at canary capital gives meaningful signal before committing full pilot. |
| Q12 | Auto-demotion trigger (live → observe) | **Net loss > 2× max backtest drawdown within 7 rolling days, OR profit factor < 1.0 over last 30 trades** | Two independent triggers: absolute loss and deteriorating edge. The 2× drawdown multiple accounts for normal variance above backtest conditions. |
| Q13 | Out-of-sample enforcement mechanism | **Sweep optimization window must end ≥ 3 days before the Stage 2 start date. The `IF-PROMOTION-GATE` object must carry both window timestamps; if they overlap, verdict is `reject` automatically.** | Hard rule, no exceptions. A strategy that is tuned and evaluated on overlapping data is not out-of-sample by definition. |
| Q14 | Fee model parity check | **Backtest must use taker_fee_pct = 0.00035 (0.035%/side, 0.07% round-trip). If the live fee rate changes, the parity check re-runs against the new rate before Stage 4.** | The existing `BacktestEngine` already uses this constant (verified in engine.py). Parity check compares `per_trade_avg_fee` from backtest vs from live fills within ±0.01% tolerance. |
| Q15 | What happens to open positions when a strategy is demoted? | **Demotion triggers WORKER_HALT (not GLOBAL_FLATTEN) — open positions are left open for manual review. Paul decides whether to close or hold. An alert is raised via the observability layer.** | Do not force-close on demotion; forced market exits can worsen P&L. Paul reviews position before closing. |
| Q16 | Minimum reversal-cost bound in acceptance table | **Reversal cost ≤ 2× threshold** (i.e. average per-reversal loss must not exceed 2× the DC threshold). | DC mechanics guarantee reversal losses ≈ threshold. A cost of 2× threshold indicates something is wrong with position sizing or entry logic, not just unlucky timing. |

---

## 6. Spec skeleton to fill

> **Instructions for the consuming agent:** Fill every `[FILL]` placeholder. Do not leave any
> `[FILL]` in the output spec. Preserve all table structures and add rows as needed. Where a
> section says "define the schema", produce a concrete field table with types. Where it says
> "define the logic", produce explicit pseudocode or a decision table — prose alone is not
> sufficient. Reference existing modules by their Python import path where possible.

---

### 6.1 Overview & philosophy

[FILL: 2–3 paragraphs covering:]
- [FILL: The role of verification & validation in the trading lifecycle — it is the quality bar
  between "a config that looks good on paper" and "a config that earns the right to trade real
  capital". Every strategy starts at Stage 1 and must earn its way to Stage 5.]
- [FILL: The core principle: staged evidence accumulation with increasing stakes. Each stage
  costs more time/capital but reduces the probability of deploying a broken strategy. Failures
  at Stage 1–3 are free; failures at Stage 4 cost canary capital; failures at Stage 5 cost
  pilot capital.]
- [FILL: The two failure modes this pipeline guards against: (a) a strategy that is
  mathematically broken (fees destroy edge, reversal rate too high, threshold too low — all
  known failure modes from HYPE empirical data); and (b) a strategy that backtests well but
  fails in live due to fee model errors, fill assumptions, or regime mismatch (the
  backtest→live parity problem).]

---

### 6.2 The five-stage promotion pipeline

Each stage is a gate. Failing a gate produces a `hold` or `reject` verdict. Passing produces
`promote` to the next stage. The `IF-PROMOTION-GATE` object is emitted at the end of each
stage whether the verdict is promote, hold, or reject.

---

#### Stage 1 — Backtest

**Entry criteria:**
[FILL: What must exist before Stage 1 can run:]
- [FILL: A complete strategy config (symbol, threshold, sl, tp, trail, min-profit-to-trail,
  all params from `BacktestConfig` or `MultiScaleBacktestConfig`).]
- [FILL: Historical candle data covering at minimum the sweep window (14 days training +
  7 days out-of-sample = 21 days minimum). Uses `CandleFetcher` from
  `backtesting/candle_fetcher.py`.]
- [FILL: The optimization window end date must be ≥ 3 days before today (L2/Q13 enforcement).]

**What is measured:**
[FILL: The consuming agent must specify exactly which fields from `BacktestMetrics`
(`backtesting/metrics.py`) are recorded into the `IF-PROMOTION-GATE` object at this stage.
Required fields: `total_trades`, `win_rate_net`, `gross_pnl_usd`, `total_fees_usd`,
`net_pnl_usd`, `fee_pct_of_gross`, `profit_factor`, `max_drawdown_usd`,
`max_equity_drawdown_usd`, `reversal_exits`, `sl_exits`, `tp_exits`,
`per_trade_avg_fee`. Additionally: `reversal_rate_pct` = reversal_exits / total_trades × 100.]

**Duration / sample-size minimum:**
[FILL: Walk-forward protocol (Q8): 14-day training window for sweep, 7-day out-of-sample
evaluation window. Minimum 30 trades in the out-of-sample window (Q1). If the out-of-sample
window produces fewer than 30 trades, verdict is `hold` — do not promote regardless of
metrics. Record the number of trades and flag the insufficiency in the gate object.]

**Exit / promote criteria (all must pass):**
[FILL: Produce a decision table:]

| Metric | Operator | Threshold | Source (Q#) | Fail action |
|--------|----------|-----------|-------------|-------------|
| `total_trades` (out-of-sample) | ≥ | 30 | Q1 | `hold` |
| `profit_factor` | ≥ | [FILL: from Q3 — Stage 1 threshold; suggest 1.2 as backtest bar, slightly lower than live because backtest is idealized] | Q3 | `reject` |
| `win_rate_net` | ≥ | [FILL: from Q4] | Q4 | `reject` |
| `fee_pct_of_gross` | ≤ | [FILL: from Q5] | Q5 | `reject` |
| `max_equity_drawdown_usd` | ≤ | [FILL: from Q6 — 10% of `PILOT_CAPITAL_USD`] | Q6 | `reject` |
| `reversal_rate_pct` | ≤ | [FILL: from Q7 — 25%] | Q7 | `reject` |
| Walk-forward: % of out-of-sample windows with PF > 1.0 | ≥ | [FILL: from Q8 — 2 out of 3 windows; express as 66%] | Q8 | `reject` |
| Out-of-sample non-overlap (L2/Q13) | enforced | windows must not overlap | Q13 | `reject` |

**Auto vs human gate:**
[FILL: Stage 1 is fully autonomous. An agent (agent/tuner or agent/reviewer, from prompt 22)
may run Stage 1 without human approval. The resulting `IF-PROMOTION-GATE` object is posted to
the telemetry pipeline (reference `IF-TELEMETRY-EVENT`). Paul is notified of the result but
does not need to approve Stage 1 → Stage 2 transitions.]

**Tools invoked:**
[FILL: Concretely name the Python entry points:]
- Sweep: `backtesting.sweep.ParameterSweep` with `SweepConfig`; ranked results by
  `net_pnl_usd` descending.
- Out-of-sample eval: `backtesting.engine.BacktestEngine` with the top-N configs from the
  sweep, run on the held-out window.
- Metrics: `backtesting.metrics.compute_metrics()` — `BacktestMetrics` fields feed the gate
  object directly.
- Walk-forward: same engine, iterated over `(training_start, training_end, eval_start, eval_end)`
  tuples generated by the walk-forward window spec (Q8).

---

#### Stage 2 — Testnet Soak

**Entry criteria:**
[FILL: A `promote` verdict from Stage 1 for this exact `(strategy_id, symbol, config_hash)` tuple.]
[FILL: A Hyperliquid testnet account is provisioned and keys are in Secret Manager
(reference `IF-SECRET-REF` from prompt 15) for the `testnet` env worker identity.]
[FILL: Telemetry is flowing to GCS/BQ (reference `IF-TELEMETRY-EVENT`). The testnet soak
is instrumented identically to production — all 7 BQ tables must receive events.]

**What is measured:**
[FILL: Same `BacktestMetrics`-equivalent fields, but computed from live testnet fills via
`trade_review/fill_pairer.py` + `backtesting/metrics.compute_metrics()`. Additionally:
`avg_slippage_pct` (actual fill price vs mid at signal time), `fill_latency_ms` (time from
signal to fill), `ws_reconnect_count` (connectivity health), `gate_deny_count` (from
`IF-GATE-DECISION` records — if gates are triggering frequently, something is misconfigured).]

**Duration / sample-size minimum:**
[FILL: Minimum 5 calendar days (Q2), minimum 30 trades (Q1). If 30 trades not reached within
5 days, extend to 7 days. If still < 30 trades after 7 days: hold and flag for threshold
review — the threshold may be too high for the current market regime, generating too few DC
events. This is a known failure mode at threshold > 2.5% on HYPE.]

**Exit / promote criteria (all must pass — testnet thresholds):**
[FILL: Decision table:]

| Metric | Operator | Threshold | Notes |
|--------|----------|-----------|-------|
| `total_trades` | ≥ | 30 | Q1 — binding floor |
| `profit_factor` | ≥ | [FILL: Q3 Stage 2 value: 1.3] | Testnet threshold |
| `win_rate_net` | ≥ | [FILL: Q4: 55%] | Net of fees |
| `fee_pct_of_gross` | ≤ | [FILL: Q5: 30%] | Fee ratio gate |
| `max_equity_drawdown_usd` | ≤ | [FILL: Q6: 10% of `PILOT_CAPITAL_USD`] | |
| `reversal_rate_pct` | ≤ | [FILL: Q7: 25%] | |
| Backtest→testnet parity: `win_rate_net` divergence | ≤ | [FILL: Q9: 20 percentage points] | Absolute difference vs Stage 1 out-of-sample value |
| Backtest→testnet parity: `profit_factor` divergence | ≤ | [FILL: Q9: 0.5] | Absolute difference |
| Backtest→testnet parity: `per_trade_avg_fee` divergence | ≤ | [FILL: Q14: 0.01% of notional] | Fee model parity check |
| Kill-switch test exercised | == | true | Gate G8 must have been tested (see §6.6 pre-live checklist) |
| Daily-loss gate (G5) exercised at least once | == | true | Confirms gate pipeline is live on testnet |

**Auto vs human gate:**
[FILL: Stage 2 can be started autonomously by agent/ops or agent/tuner. However, a Stage 2
`promote` verdict (advancement to Stage 3) requires Paul's explicit approval. Reason: Stage 3
begins touching the mainnet forward observer, which is one step from real capital. The agent
posts the gate object + a summary to Paul for review. Paul approves via the ops skill or a
manual acknowledgement command. No automated Stage 2→3 advancement.]

**Backtest→testnet parity check (detailed):**
[FILL: Define the parity check precisely:]
```
parity_check(stage1_metrics: BacktestMetrics, stage2_metrics: LiveMetrics) -> PaarityResult:
    wr_delta = abs(stage2_metrics.win_rate_net - stage1_metrics.win_rate_net)
    pf_delta = abs(stage2_metrics.profit_factor - stage1_metrics.profit_factor)
    fee_delta = abs(stage2_metrics.per_trade_avg_fee - stage1_metrics.per_trade_avg_fee)
    diverged = (
        wr_delta > WIN_RATE_DIVERGENCE_TOLERANCE_PP       # Q9: 20pp
        or pf_delta > PROFIT_FACTOR_DIVERGENCE_TOLERANCE  # Q9: 0.5
        or fee_delta > FEE_PARITY_TOLERANCE_PCT           # Q14: 0.0001
    )
    return PaarityResult(
        passed=not diverged,
        wr_delta=wr_delta,
        pf_delta=pf_delta,
        fee_delta=fee_delta,
    )
```
[FILL: If `parity_check.passed == False`, verdict is `hold` with `reason="backtest_live_divergence"`.
The gate object records all three delta values as evidence. Prompt 21 (tuning) receives this
and re-runs the fee model calibration before the config can re-enter Stage 1.]

---

#### Stage 3 — Forward-Observe (Shadow / Observation)

**Entry criteria:**
[FILL: A `promote` verdict from Stage 2 and Paul's explicit approval to proceed to Stage 3.]
[FILL: The `ForwardObserver` (`forward_observer/observer.py`) is instantiated with
`ObserverConfig` matching the candidate strategy's DC thresholds, SL/TP candidates, and
forward windows. It is seeded with historical candles (using `CandleFetcher`) and then
connected to the mainnet WebSocket feed for live ticks — no orders are placed.]
[FILL: The worker identity for this stage is `worker/<strategy>/<symbol>/shadow` (not `prod`)
to make it clear no real capital is at risk.]

**What is measured:**
[FILL: `ForwardObserver.score()` returns a list of `ConfigScore` objects from
`forward_observer/scorer.py`. Key metrics to extract: per-config expected value (net P&L),
win rate under each SL/TP candidate, forward path distributions (MFE/MAE across all DC entry
events). Additionally: DC event rate (events per day) vs the backtest assumption — a large
divergence here predicts a trade-count shortfall at Stage 4. Record `entry_count`,
`tick_count`, and effective days observed.]

**Duration / sample-size minimum:**
[FILL: Minimum 3 calendar days live observation (shorter than testnet soak because the
forward observer is zero-risk and can run indefinitely). Minimum 15 DC entry events across
all observed thresholds (not the same as 15 trades — an entry event is a DC lifecycle event
that would have triggered under the candidate config). If the event rate is too low, the
config may simply not fire enough in the current regime — flag this as a regime-rate concern
in the gate object.]

**Exit / promote criteria:**
[FILL: Decision table:]

| Metric | Operator | Threshold | Notes |
|--------|----------|-----------|-------|
| Forward observer entry event count | ≥ | 15 | Minimum DC lifecycle events for scoring |
| Top `ConfigScore` expected value | > | 0 | Net positive expected value under the best SL/TP candidate |
| DC event rate (events/day observed) | ≥ | [FILL: 50% of the Stage 1 assumed rate — if backtest assumed 4/day at 2% threshold, forward observer must see ≥ 2/day live. Below this, Stage 4 will starve for trades.] | Regime-rate check |
| Stage 1 config still in top-3 of `ConfigScore` ranking | == | true | Confirms the sweep winner generalizes to live DC lifecycle structure |

**Auto vs human gate:**
[FILL: Stage 3 runs autonomously. A Stage 3 `promote` verdict (advancement to Stage 4) is
human-gated — Paul reviews the forward observer score summary and the config ranking before
approving canary capital deployment. The agent posts the score table and waits for approval.]

---

#### Stage 4 — Canary Live (Limited Capital)

**Entry criteria:**
[FILL: A `promote` verdict from Stage 3 and Paul's explicit approval.]
[FILL: Pre-live checklist (§6.6) must be fully checked: keys provisioned (IF-SECRET-REF from
prompt 15), all runtime risk gates armed and tested on testnet (IF-GATE-DECISION from prompt
16, minimum G5, G8, CB1), telemetry flowing to GCS/BQ (IF-TELEMETRY-EVENT), kill switch
tested (IF-KILLSWITCH from prompt 16), reconciliation verified (reference prompt 14
reconciliation spec), capital allocated within `PILOT_CAPITAL_USD` envelope (context pack §4).]
[FILL: Canary capital: $50 or 5% of `PILOT_CAPITAL_USD`, whichever is smaller (Q10).]
[FILL: Worker identity: `worker/<strategy>/<symbol>/prod` with position size set to canary
capital. The worker starts in the live system but is capped at canary size by the gate pipeline
(IF-GATE-DECISION G2: per-worker position cap).]

**What is measured:**
[FILL: Live fills from `MAINNET_ACCOUNT_ADDRESS` (via `trade_review/fill_fetcher.py`). Same
metrics as Stage 2 plus: `avg_slippage_pct` vs testnet comparison, `fill_latency_ms` on
mainnet (higher latency expected), `cost_per_trade_usd` (absolute dollar cost at canary size),
`daily_loss_usd` vs gate limit, `gate_deny_count` by gate ID.]

**Duration / sample-size minimum:**
[FILL: Minimum 7 calendar days (Q11), minimum 20 trades (Q11). If 20 trades not reached within
7 days, extend to 14 days before making a promote/hold decision. If 14 days and still < 20
trades: hold, flag regime-rate concern, consider lowering threshold within the profitable range.]

**Exit / promote criteria (stricter than Stage 2 — real capital):**
[FILL: Decision table:]

| Metric | Operator | Threshold | Notes |
|--------|----------|-----------|-------|
| `total_trades` | ≥ | 20 | Q11 |
| `profit_factor` | ≥ | [FILL: Q3 Stage 4: 1.5] | Stricter live bar |
| `win_rate_net` | ≥ | [FILL: Q4: 55%] | |
| `fee_pct_of_gross` | ≤ | [FILL: Q5: 30%] | |
| `max_equity_drawdown_usd` | ≤ | [FILL: Q6 Stage 4/5: 5% of `PILOT_CAPITAL_USD`] | Tighter for live capital |
| `reversal_rate_pct` | ≤ | [FILL: Q7: 25%] | |
| Live canary net P&L | > | [FILL: breakeven + fees: net_pnl_usd > 0 after canary period] | Simple but necessary — a negative canary is a reject signal |
| Canary vs testnet parity: `win_rate_net` divergence | ≤ | [FILL: Q9: 20pp] | Canary live vs Stage 2 testnet |
| No auto-demotion triggered during canary period | == | true | See §6.7 — a demotion trigger during canary means the config fails promotion |

**Auto vs human gate:**
[FILL: Stage 4 → Stage 5 promotion is always human-gated, no exceptions (D2). Deploying full
pilot capital is a money-moving action outside the autonomy band. Paul reviews the canary
performance report and explicitly approves the scale-up. The agent prepares the approval
request with: the Stage 4 gate object, a summary table comparing all five stages, and a
recommendation (promote/hold/reject with rationale). Paul approves or rejects via the ops skill.]

---

#### Stage 5 — Full Pilot

**Entry criteria:**
[FILL: A `promote` verdict from Stage 4 and Paul's explicit approval to scale to full
`PILOT_CAPITAL_USD`. All Stage 4 entry criteria remain true (pre-live checklist must be
re-verified, not assumed).]

**What is measured:**
[FILL: Same as Stage 4 but at full capital. Ongoing monitoring — Stage 5 is not a one-time
gate but a continuous state. The `IF-PROMOTION-GATE` object at Stage 5 is re-evaluated on a
rolling 7-day window. If the rolling window verdict drops below the thresholds below, the
strategy is demoted (§6.7).]

**Ongoing (rolling 7-day) promotion thresholds:**
[FILL: Decision table:]

| Metric (rolling 7-day window) | Operator | Threshold | Notes |
|-------------------------------|----------|-----------|-------|
| `profit_factor` | ≥ | [FILL: Q3: 1.5; below this triggers hold, not reject] | Rolling window |
| `win_rate_net` | ≥ | [FILL: Q4: 55%; below this triggers hold] | |
| `fee_pct_of_gross` | ≤ | [FILL: Q5: 30%] | |
| `max_equity_drawdown_usd` (7d) | ≤ | [FILL: Q6: 5% of `PILOT_CAPITAL_USD`] | |
| `reversal_rate_pct` | ≤ | [FILL: Q7: 25%] | |
| Net P&L 7-day | > | [FILL: > −2× backtest max drawdown (Q12)] | Auto-demotion trigger |
| Profit factor last 30 trades | > | [FILL: > 1.0 (Q12)] | Auto-demotion trigger |

**Auto vs human gate:**
[FILL: Stage 5 is self-sustaining. Demotion from Stage 5 → Stage 3 (observe) is autonomous
on the auto-demotion triggers (§6.7). Demotion from Stage 5 → Stage 1 (full re-evaluation)
requires Paul's approval. Promotion from Stage 5 to increased capital (beyond `PILOT_CAPITAL_USD`)
is always human-gated and out of scope for the pilot — flag as `@paul` for future roadmap.]

---

### 6.3 `IF-PROMOTION-GATE` object — contract definition

> Owning prompt: 20. Consumers: 19 (CI/CD gates the release), 21 (param tuning re-run),
> 24 (evals scorecard). This is the primary output contract of this spec.

Every stage evaluation emits exactly one `IF-PROMOTION-GATE` object. Objects are immutable
after emission. They accumulate in the telemetry pipeline (reference `IF-TELEMETRY-EVENT` for
the wire format — this spec names the fields, not the transport).

[FILL: Complete this schema table:]

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `gate_id` | string (UUID v4) | yes | [FILL: unique identifier for this evaluation instance] |
| `stage` | enum: `backtest` \| `testnet_soak` \| `forward_observe` \| `canary_live` \| `full_pilot` | yes | [FILL: which of the five stages this gate covers] |
| `strategy_id` | string (`worker/<strategy>/<symbol>/<env>`) | yes | [FILL: full worker identity from context pack §5 naming] |
| `symbol` | string | yes | [FILL: trading pair, e.g. `HYPE`, `SOL`] |
| `config_hash` | string (SHA-256 of canonical config JSON) | yes | [FILL: content-addressable config fingerprint; ensures the evaluated config matches the deployed config exactly] |
| `eval_window_start` | ISO-8601 UTC | yes | [FILL: start of the data window used for this evaluation] |
| `eval_window_end` | ISO-8601 UTC | yes | [FILL: end of the data window used for this evaluation] |
| `opt_window_end` | ISO-8601 UTC | yes (Stage 1 only), null otherwise | [FILL: end of the optimization/sweep window; used to enforce out-of-sample non-overlap (L2/Q13)] |
| `metrics` | object | yes | [FILL: all measured metrics for this stage; see §6.4 for the metrics sub-schema] |
| `thresholds` | object | yes | [FILL: snapshot of all threshold values used in the evaluation (not current config — these may have changed); ensures gate verdicts are reproducible from the object alone] |
| `verdict` | enum: `promote` \| `hold` \| `reject` | yes | [FILL: define when each verdict is used: `promote` = all criteria pass; `hold` = insufficient data or borderline metric requiring more time/trades; `reject` = a hard threshold failure that invalidates the config] |
| `failing_criteria` | list of strings | yes if verdict != promote | [FILL: which specific criteria failed, using the metric names from §6.2; empty list if verdict is `promote`] |
| `parity_check` | object or null | yes for Stage 2 and Stage 4, null otherwise | [FILL: result of the backtest→live parity check; fields: `passed`, `wr_delta`, `pf_delta`, `fee_delta`] |
| `evidence_links` | list of objects | yes | [FILL: links to evidence: `{type: "bq_query" \| "gcs_path" \| "run_id", url: string, description: string}`; minimum one fill source link for Stages 2–5] |
| `auto_or_human` | enum: `auto` \| `human_approved` | yes | [FILL: whether this gate was cleared autonomously or required Paul's explicit approval] |
| `approved_by` | string or null | yes if auto_or_human == `human_approved` | [FILL: identifier for the approving human, e.g. `paul@owe` or email from context; null for auto] |
| `ts` | ISO-8601 UTC | yes | [FILL: timestamp when this gate object was emitted] |
| `promoted_at` | ISO-8601 UTC or null | yes | [FILL: timestamp when the config was actually promoted to the next stage; may be later than `ts` if human approval was pending] |
| `consumed_by_cicd` | bool | yes | [FILL: set to true once prompt 19's CI/CD pipeline has read and acted on this object; starts as false] |

[FILL: Define the `hold` vs `reject` distinction precisely:]
- `reject`: A metric was **below a hard floor** (e.g. profit_factor < 1.0, fee_pct_of_gross > 50%,
  out-of-sample window overlap detected). A rejected config must be re-tuned before re-entering
  Stage 1. Prompt 21 receives a `reject` as a re-tune trigger.
- `hold`: A metric was **borderline or data was insufficient** (e.g. trade count < 30,
  profit_factor in [1.0, 1.3) on testnet). A held config may be re-evaluated with more data
  (extend soak duration) without re-tuning. Prompt 21 receives a `hold` as a monitoring signal,
  not a re-tune trigger.
- `promote`: All criteria passed. Prompt 19 may proceed to the next deployment stage.

---

### 6.4 Metrics sub-schema (`IF-PROMOTION-GATE.metrics`)

[FILL: Define the metrics object that is embedded in every `IF-PROMOTION-GATE`. It has a
`stage_specific` sub-object because some metrics only exist for certain stages.]

[FILL: Complete the universal metrics (present at all stages that have trades):]

| Field | Type | Source module / method | Notes |
|-------|------|----------------------|-------|
| `net_pnl_usd` | float | `BacktestMetrics.net_pnl_usd` | Net P&L after fees |
| `gross_pnl_usd` | float | `BacktestMetrics.gross_pnl_usd` | Before fees |
| `total_fees_usd` | float | `BacktestMetrics.total_fees_usd` | |
| `fee_pct_of_gross` | float | `BacktestMetrics.fee_pct_of_gross` | Fees as % of gross P&L |
| `win_rate_net` | float (pct) | `BacktestMetrics.win_rate_net` | Net-of-fees win rate |
| `profit_factor` | float | `BacktestMetrics.profit_factor` | Sum wins / |sum losses| |
| `max_drawdown_usd` | float | `BacktestMetrics.max_drawdown_usd` | Realized exit-only drawdown |
| `max_equity_drawdown_usd` | float | `BacktestMetrics.max_equity_drawdown_usd` | Includes MAE intra-trade dips |
| `trade_count` | int | `BacktestMetrics.total_trades` | Must meet minimum per stage |
| `reversal_count` | int | `BacktestMetrics.reversal_exits` | DC direction-change exits |
| `reversal_rate_pct` | float | derived: `reversal_exits / total_trades × 100` | Key health signal |
| `reversal_cost_avg_usd` | float | derived: sum of reversal trade pnl / reversal_count | Mean cost per reversal |
| `sl_exit_count` | int | `BacktestMetrics.sl_exits` | |
| `tp_exit_count` | int | `BacktestMetrics.tp_exits` | |
| `avg_hold_seconds` | float | `BacktestMetrics.avg_hold_seconds` | |
| `net_pnl_per_day` | float | `BacktestMetrics.net_pnl_per_day` | |

[FILL: Stage-specific metrics (only present when the stage supports them):]

| Field | Present at stages | Source | Notes |
|-------|------------------|--------|-------|
| `avg_slippage_pct` | 2, 4, 5 | `trade_review` fill pairs | Actual fill vs mid at signal time |
| `fill_latency_ms` | 2, 4, 5 | telemetry fill events | Time from signal to fill |
| `ws_reconnect_count` | 2, 4, 5 | telemetry session events | WebSocket health |
| `gate_deny_count` | 2, 4, 5 | `IF-GATE-DECISION` records | Gate pipeline health |
| `dc_event_rate_per_day` | 3 | `ForwardObserver.entry_count / observed_days` | Predicted trade frequency |
| `forward_expected_value` | 3 | `ConfigScore.expected_net_pnl` from scorer | Shadow expected value |
| `walk_forward_win_pct` | 1 | computed across walk-forward folds | % of OOS folds with PF > 1.0 |

---

### 6.5 Acceptance thresholds table (pilot defaults)

> This is the single authoritative reference for all threshold values used by the five stages.
> These are defaults, not code constants. They must be stored in a named config (the consuming
> agent must specify where — suggest a BQ row keyed by `(strategy_id, stage)` or a YAML file
> under `trading-agent/bots/promotion_thresholds.yaml` versioned in the repo). Prompt 21 may
> propose changes; changes require Paul's approval and a new commit to this table.

[FILL: Complete this table. Include the rationale column — it is required for the spec to be
actionable. Every number must be derivable from the repo's empirical data and known failure
modes, not arbitrary.]

| Threshold name | Stage 1 (backtest) | Stage 2 (testnet) | Stage 3 (fwd-obs) | Stage 4 (canary) | Stage 5 (pilot) | Rationale |
|---------------|-------------------|------------------|------------------|-----------------|-----------------|-----------|
| `MIN_TRADE_COUNT` | 30 (OOS window) | 30 | 15 DC events | 20 | ongoing rolling 30 | Q1: binomial CI too wide below 30. Stage 3 uses DC events not trades. |
| `MIN_PROFIT_FACTOR` | [FILL: suggest 1.2] | 1.3 | n/a (expected value) | 1.5 | 1.5 | Q3: 1.2 in backtest accounts for live degradation; 1.5 is durable live target. Empirical: 2% HYPE achieved PF 3.40 in 7d backtest — bar is achievable. |
| `MIN_WIN_RATE_NET_PCT` | [FILL: suggest 52%] | 55% | n/a | 55% | 55% | Q4: 52% is backtest floor; 55% is the durable live target. Below 55% net, avg trade is negative at standard SL/TP ratios. |
| `MAX_FEE_RATIO_PCT` | 30% | 30% | n/a | 30% | 30% | Q5: At threshold=0.002, observed 275% fee ratio. 30% is generous but still filters the worst configs. Below 2% threshold, fee ratio escalates nonlinearly. |
| `MAX_EQUITY_DRAWDOWN_PCT` | 10% of `PILOT_CAPITAL_USD` | 10% | n/a | 5% | 5% | Q6: Tighter for real capital. At $100 pilot: $10 max testnet DD, $5 max canary DD. |
| `MAX_REVERSAL_RATE_PCT` | 25% | 25% | n/a | 25% | 25% | Q7: >25% reversal rate mechanically unprofitable. DC reversal loss ≈ threshold. At 2% threshold, each reversal costs ~$2 per $100 position. |
| `MAX_REVERSAL_COST_BOUND` | ≤ 2× threshold | ≤ 2× threshold | n/a | ≤ 2× threshold | ≤ 2× threshold | Q16: If avg reversal cost > 2× threshold, entry logic or position sizing is broken. |
| `MAX_WR_DIVERGENCE_PP` | n/a | 20pp | n/a | 20pp | 20pp | Q9: Expected live degradation ≤ 10–15pp; 20pp flags a model failure. |
| `MAX_PF_DIVERGENCE` | n/a | 0.5 | n/a | 0.5 | 0.5 | Q9 |
| `MAX_FEE_PARITY_DELTA_PCT` | n/a | 0.01% notional | n/a | 0.01% notional | 0.01% notional | Q14: Fee model should match within 1 basis point per trade. |
| `WALK_FORWARD_WIN_PCT` | 66% (2/3 folds) | n/a | n/a | n/a | n/a | Q8: Config must be profitable in at least 2 of 3 OOS windows. |
| `MIN_DC_EVENT_RATE_RATIO` | n/a | n/a | 50% of Stage 1 assumed rate | n/a | n/a | Q3 regime-rate check: if live DC events are <50% of backtest rate, Stage 4 will starve. |
| `AUTO_DEMOTION_LOSS_MULTIPLE` | n/a | n/a | n/a | n/a | 2× backtest max DD | Q12: Auto-demote if 7d loss > 2× what backtest showed as worst case. |
| `AUTO_DEMOTION_PF_FLOOR` | n/a | n/a | n/a | n/a | 1.0 over last 30 trades | Q12: Profit factor < 1.0 means expected-negative per trade — demote. |

[FILL: Add a note explaining that `PILOT_CAPITAL_USD` is read from the runtime config (context
pack §4), not hardcoded. Dollar-denominated thresholds scale with it.]

---

### 6.6 Pre-live checklist (required before Stage 4 entry)

[FILL: This is the gate that separates "strategy has passed paper/testnet" from "we are about
to put real money at risk". It must be explicitly checked — not assumed — before every Stage 4
entry, and re-verified on every Stage 5 re-entry after a demotion/rollback.]

The consuming agent must produce a concrete, machine-verifiable checklist. Each item must have
a verification command or query, not just a description. The agent running Stage 3 → Stage 4
transition must execute each check and record the result in the `IF-PROMOTION-GATE` evidence
links.

[FILL: Fill the checklist table. For each item, the "How to verify" column must name either
a CLI command, a skill (`/validate-dc`, `/account-status`), or a BQ query. General prose is
not acceptable.]

| # | Checklist item | Owning spec | How to verify | Fail action |
|---|---------------|-------------|---------------|-------------|
| C1 | API wallet key for `worker/<strategy>/<symbol>/prod` is provisioned in GCP Secret Manager under the correct name (`hlq-prod-apiwallet-<strategy>-<symbol>`) | 15 (`IF-SECRET-REF`) | [FILL: `gcloud secrets versions access latest --secret=hlq-prod-apiwallet-<strategy>-<symbol>` — must not error] | Block Stage 4; create secret first |
| C2 | Runtime risk gates (G1–G9) are armed and responsive on the target worker | 16 (`IF-GATE-DECISION`) | [FILL: submit a test signal to the gate pipeline in testnet and confirm a `deny` on an intentionally failing signal; reference `/validate-dc` skill] | Block Stage 4; debug gate pipeline |
| C3 | Kill switch tested: WORKER_HALT confirmed functional | 16 (`IF-KILLSWITCH`) | [FILL: trigger `WORKER_HALT` on the testnet worker, confirm the worker stops processing signals within the latency budget, confirm `IF-KILLSWITCH` message received; re-arm before proceeding] | Block Stage 4; fix kill switch |
| C4 | Kill switch tested: GLOBAL_FLATTEN confirmed functional | 16 (`IF-KILLSWITCH`) | [FILL: trigger `GLOBAL_FLATTEN` on testnet, confirm all workers halt and positions are closed; re-arm before proceeding] | Block Stage 4; fix kill switch |
| C5 | Telemetry flowing: all 7 BQ tables receiving events | 13/17 (`IF-TELEMETRY-EVENT`) | [FILL: `SELECT COUNT(*) FROM hlq_telemetry.ticks WHERE session_id = '<testnet_session_id>' AND _PARTITIONTIME >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)` — count must be > 0; repeat for dc_events, signals, trades, fills, sessions, account_snapshots] | Block Stage 4; fix telemetry pipeline |
| C6 | Reconciliation verified: HL position state matches strategy worker state | 14 (reconciliation spec) | [FILL: run reconciliation check (reference prompt 14 reconciliation command); confirm no drift; source of truth = HL `MAINNET_ACCOUNT_ADDRESS`] | Block Stage 4; resolve drift |
| C7 | Capital allocation: canary position size ≤ Q10 limit AND within `MAX_POSITION_USD_PER_STRATEGY` from spec 16 | 12 + 16 | [FILL: check worker config `position_size_usd` ≤ min(Q10 canary cap, `MAX_POSITION_USD_PER_STRATEGY`); check `PILOT_CAPITAL_USD` minus all existing deployed capital ≥ canary size] | Reduce position size or add capital |
| C8 | Daily-loss gate (G5) accumulator reset confirmed for today | 16 | [FILL: query gate state store for `gate:daily_loss:<today_UTC>` — value should be 0.0 at start of canary; if nonzero, confirm it reflects existing positions and is within limit] | Investigate before proceeding |
| C9 | `MAINNET_ACCOUNT_ADDRESS` env var confirmed present and resolves to correct account | context pack §7 | [FILL: `/account-status` skill confirms wallet address matches expected; fill queries must target this address, not the API wallet] | Fix env var; never trade with wrong wallet |
| C10 | Strategy config hash matches the config evaluated in Stage 1 and Stage 2 | this spec (L2) | [FILL: compute SHA-256 of canonical config JSON; compare against `config_hash` fields in Stage 1 and Stage 2 `IF-PROMOTION-GATE` objects; must be identical] | Reject if config has drifted; re-run Stage 1 |

[FILL: State who is responsible for executing this checklist: the consuming agent (agent/ops
per prompt 22) runs all automated checks; Paul must personally sign off on C3 (kill switch
WORKER_HALT test) and C4 (kill switch GLOBAL_FLATTEN test) before Stage 4 entry. These are
two items that an agent must not approve on Paul's behalf — they involve system-wide halts
and restarts.]

---

### 6.7 Demotion & rollback criteria

Demotion removes a live strategy from Stage 5 (Full Pilot) back to Stage 3 (Forward-Observe).
It is a safety mechanism, not a punishment: a demoted strategy retains its promotion history
and can re-qualify without restarting at Stage 1 if the metrics recover within the observation
window.

Rollback is more severe: it sends the strategy back to Stage 1 and triggers a full re-tune
via prompt 21. Rollback is triggered by structural failures, not just temporary underperformance.

[FILL: Define the demotion triggers precisely:]

#### Auto-demotion triggers (no human required — agent/ops executes)

[FILL: Decision table:]

| Trigger ID | Condition | Evaluation window | Scope | Action |
|-----------|-----------|------------------|-------|--------|
| DT1 | `net_pnl_usd` (rolling 7d) < −2 × `max_drawdown_usd` from Stage 1 backtest | 7 calendar days | Per `strategy_id` | Demote to Stage 3 (WORKER_HALT via IF-KILLSWITCH), alert Paul |
| DT2 | `profit_factor` over last 30 trades < 1.0 | Rolling last 30 completed trades | Per `strategy_id` | Demote to Stage 3, alert Paul |
| DT3 | `reversal_rate_pct` (7d rolling) > 40% | 7 calendar days | Per `strategy_id` | Demote to Stage 3, alert Paul — reversal regime shift detected |
| DT4 | `fee_pct_of_gross` (7d rolling) > 50% | 7 calendar days | Per `strategy_id` | Demote to Stage 3, alert Paul — fee erosion, possible threshold misconfig |
| DT5 | Runtime risk gate G5 trips (daily loss limit) | Single day | System-wide | GLOBAL_FLATTEN via IF-KILLSWITCH (prompt 16 owns this gate; demotion is a consequence, not a duplicate) |

[FILL: Define the demotion procedure:]
1. Emit a `IF-PROMOTION-GATE` object with `stage=full_pilot`, `verdict=hold`, and
   `failing_criteria` populated with the triggered demotion condition(s).
2. Issue `WORKER_HALT` via `IF-KILLSWITCH` for the demoted worker. Open positions are left
   open per Q15 — Paul decides whether to close or hold.
3. Start `ForwardObserver` for the demoted strategy (`worker/<strategy>/<symbol>/shadow`)
   to begin re-accumulating evidence.
4. Notify Paul via the observability layer (reference `IF-METRIC-NAME` from prompt 17 —
   name the metric `hlq/promotion/demotion_count` labelled by `strategy_id`, `trigger_id`).
5. Prompt 21 (param tuning) receives the demotion event as a "re-observe" trigger (not a
   full re-tune unless DT1 also produces a rollback trigger below).

[FILL: Define the rollback triggers (send to Stage 1, require full re-tune):]

| Trigger ID | Condition | Scope | Action |
|-----------|-----------|-------|--------|
| RT1 | DT1 fires AND Stage 3 re-observation (post-demotion) still shows `verdict=reject` after 14 days | Per `strategy_id` | Rollback to Stage 1; notify prompt 21 for full re-tune |
| RT2 | Backtest→live divergence detected post-demotion (parity_check.passed == false for the demoted config on fresh data) | Per `strategy_id` | Rollback to Stage 1; fee model or fill model requires re-calibration |
| RT3 | Structural config error found (e.g. threshold below profitable range — < 1% for HYPE, or sensor overshoots contaminating TP tracker) | Per `strategy_id` | Rollback to Stage 1; human investigation required before re-tune |

[FILL: State clearly: demotion from Stage 5 → Stage 3 can be done autonomously by agent/ops.
Rollback from Stage 5 → Stage 1 requires Paul's review and approval (money-moving context:
clearing an active pilot). Re-entry from Stage 3 → Stage 4 after demotion requires the same
pre-live checklist (§6.6) to be re-executed and Paul's approval for Stage 4 re-entry.]

---

### 6.8 Statistical rigor rules

[FILL: This section encodes the statistical hygiene that prevents overfitting and gives
promotion decisions meaning. These are rules, not guidelines — a spec that omits them will
produce overfit configs in production.]

#### Rule SR1 — Minimum sample size before trusting a metric

[FILL: For each metric, define the minimum N (trade count) below which the metric is
considered unreliable and gates report `hold` (insufficient data, not a pass):]

| Metric | Min trade count | Reason |
|--------|----------------|--------|
| `win_rate_net` | 30 | At 30 trades, 95% CI on WR is ±~18pp — barely usable but the minimum. At 50 it narrows to ±14pp. Prefer 50 for confidence. |
| `profit_factor` | 30 | PF is sensitive to outlier wins/losses; below 30 trades, a single trade can swing PF dramatically. |
| `max_drawdown_usd` | 20 | Max drawdown stabilizes faster than WR/PF. But below 20 trades, a single bad streak may not have occurred yet. |
| `reversal_rate_pct` | 20 | Reversal count follows a low-frequency event; below 20 trades, 0 reversals could mean "config is good" or "market hasn't reversed yet". |
| Rolling 7-day demotion metrics (Stage 5) | 10 | For demotion: 10 trades in 7 days is sufficient to trigger DT2 if PF < 1.0; with fewer trades, hold and extend the window. |

[FILL: State the general rule: if `trade_count < MIN_TRADE_COUNT` for the stage, the gate
must produce `verdict=hold`, never `verdict=promote` or `verdict=reject`, regardless of any
computed metric value. The `failing_criteria` field must include `"insufficient_trade_count"`.
An agent must extend the soak duration (up to the maximum per-stage limit) before reporting
a promote/reject decision.]

#### Rule SR2 — Out-of-sample enforcement

[FILL: The out-of-sample non-overlap rule (L2/Q13) must be enforced mechanically, not on
trust. Define the enforcement mechanism:]

```
function enforce_oos(gate_object: PromotionGate) -> bool:
    # Stage 1 only: optimization window must end before evaluation window starts
    if gate_object.stage == "backtest":
        if gate_object.opt_window_end >= gate_object.eval_window_start:
            gate_object.verdict = "reject"
            gate_object.failing_criteria.append("out_of_sample_window_overlap")
            return False
    return True
```

[FILL: State that `opt_window_end` is recorded in the gate object at Stage 1 and
propagated unchanged to all subsequent stage objects for the same `(strategy_id, config_hash)`
tuple. If `opt_window_end` is missing from the Stage 1 object, Stage 2 entry is blocked.]

#### Rule SR3 — Walk-forward validation

[FILL: Define the walk-forward protocol concretely:]

- Training window: 14 days
- Validation window: 7 days (immediately following training window)
- Step size: 7 days (each fold advances 7 days)
- Minimum folds: 3 (requires 14 + 7 + 7 + 7 = 35 days of data for 3 folds; use 42 days for safety margin)
- Default: use the most recent 42 days of available candle data

[FILL: Walk-forward pass condition (Q8):]
```
walk_forward_pass = (
    count(folds where out_of_sample PF > 1.0) / total_folds >= 0.66
)
```

[FILL: State: the config used in walk-forward must be the same across all folds (fixed
hyperparams). The sweep optimization runs only on the first fold's training window. Subsequent
folds evaluate the sweep winner without re-optimizing. This tests generalization, not
in-sample fit.]

[FILL: State: if only 2 folds of data are available (21–34 days), relax to 1/2 folds passing.
If only 1 fold is available (< 21 days), walk-forward is skipped and the gate object notes
`walk_forward_skipped: true` in `metrics`. This is acceptable for new symbols with limited
history but must be flagged as a risk in the promotion recommendation.]

#### Rule SR4 — Overfitting guard for sweep results

[FILL: The sweep evaluates up to 1,296 parameter combinations (`ParameterSweep` default grid
with 6 thresholds × 6 SL × 6 TP × 3 trail × 2 min-trail). With 1,296 combinations, the
probability of finding a good-looking config by chance is high if selection is purely by
in-sample rank. Define the guard:]

1. **Top-N selection**: take the top 10 configs by in-sample `net_pnl_usd` from the sweep.
2. **Out-of-sample re-rank**: evaluate all 10 on the held-out window. The config that ranks
   #1 in-sample but falls below the top 5 out-of-sample is an overfit — mark it `reject`.
3. **Consistency check**: the promotion candidate must be in the top 3 of both in-sample and
   out-of-sample rankings. If no config appears in the top 3 of both, the sweep has not found
   a stable config — verdict is `hold` for all candidates, and the sweep grid or data window
   should be expanded.
4. **Threshold filter first**: apply the `MIN_PROFIT_FACTOR` and `MAX_FEE_RATIO_PCT` filter
   *before* ranking, not after. A config with PF=5.0 on 3 trades is not a top config.

#### Rule SR5 — Live-vs-backtest divergence detection

[FILL: Define the ongoing divergence monitoring for Stage 5 (Full Pilot):]

```
function divergence_check(backtest_metrics: BacktestMetrics,
                          live_metrics: LiveMetrics,
                          window_days: int = 7) -> DivergenceResult:
    wr_delta = backtest_metrics.win_rate_net - live_metrics.win_rate_net
    pf_delta = backtest_metrics.profit_factor - live_metrics.profit_factor
    fee_delta = abs(live_metrics.fee_pct_of_gross - backtest_metrics.fee_pct_of_gross)

    diverged = (
        wr_delta > WIN_RATE_DIVERGENCE_TOLERANCE_PP   # 20pp
        or pf_delta > PROFIT_FACTOR_DIVERGENCE_TOLERANCE  # 0.5
        or fee_delta > 15.0  # fee ratio diverged by >15 percentage points
    )
    if diverged:
        # Trigger RT2 rollback assessment
        emit_demotion_candidate(trigger_id="RT2", ...)
    return DivergenceResult(diverged=diverged, wr_delta=wr_delta, pf_delta=pf_delta, fee_delta=fee_delta)
```

[FILL: State that divergence monitoring runs on every rolling 7-day window in Stage 5, using
the Stage 1 backtest metrics (from the Stage 1 `IF-PROMOTION-GATE` object) as the baseline.
The baseline is fixed at promotion time and not updated dynamically — if the strategy's
behavior drifts from its original backtest, that is the signal we want to detect.]

---

### 6.9 Integration points (what this spec hands off)

[FILL: Define precisely what each downstream consumer receives from this spec:]

**→ Prompt 19 (CI/CD):**
[FILL: Prompt 19's release pipeline checks the `IF-PROMOTION-GATE` object for the candidate
config before allowing a production deploy. The CI gate must: (a) find the most recent gate
object for the `(strategy_id, config_hash, stage=canary_live)` tuple in the telemetry store;
(b) check `verdict == "promote"` and `consumed_by_cicd == false`; (c) check
`auto_or_human == "human_approved"` (Stage 4 is always human-gated); (d) mark
`consumed_by_cicd = true` after processing. If no qualifying gate object exists or it is older
than 30 days, the deploy is blocked. Reference `IF-DEPLOY-ARTIFACT` (prompt 19) for the
artifact metadata that must carry the `gate_id` as a field.]

**→ Prompt 21 (param tuning):**
[FILL: Prompt 21 receives `IF-PROMOTION-GATE` objects with `verdict=reject` or `verdict=hold`
as re-tune triggers. For `reject`: full re-tune cycle starting with a new sweep on fresh data.
For `hold` due to insufficient trades: extend soak, no re-tune. For `hold` due to metrics
borderline: targeted single-parameter re-search. For rollback triggers RT1/RT2/RT3: deep
investigation before any re-tune. Prompt 21 must not mutate the `IF-PROMOTION-GATE` object —
it emits a new tuning-run record and then re-enters Stage 1.]

**→ Prompt 24 (evals):**
[FILL: Prompt 24 uses the full history of `IF-PROMOTION-GATE` objects for a given
`strategy_id` as the evidence record for strategy evaluation. The `IF-PROMOTION-GATE` is the
raw data; prompt 24 defines the `IF-EVAL-RESULT` scorecard on top of it. Key fields prompt 24
uses: `stage`, `verdict`, `metrics`, `parity_check`, `ts`, `auto_or_human`. The cascade from
backtest through pilot gives prompt 24 a longitudinal view of strategy quality across all
stages, making it possible to identify strategies that consistently require human re-arms or
that degrade predictably at particular stages.]

**→ Prompt 17 (observability):**
[FILL: List the metrics and events this spec requires to be observable, using context pack §5
metric naming convention. Do not wire them here — just name them for prompt 17 to build sinks:]
- `hlq/promotion/stage_transition_count` — labelled by `strategy_id`, `from_stage`, `to_stage`, `verdict`.
- `hlq/promotion/demotion_count` — labelled by `strategy_id`, `trigger_id`.
- `hlq/promotion/rollback_count` — labelled by `strategy_id`, `trigger_id`.
- `hlq/promotion/gate_object_emitted` — labelled by `strategy_id`, `stage`, `verdict`.
- `hlq/promotion/parity_check_failed` — labelled by `strategy_id`, `stage`, `delta_type`.
- `hlq/promotion/time_in_stage_hours` — labelled by `strategy_id`, `stage`.
- `hlq/promotion/trade_count_at_gate` — labelled by `strategy_id`, `stage`.

**→ Prompt 16 (runtime risk gates):**
[FILL: This spec does NOT define runtime gates. It references the following by name from
spec 16, and the consuming agent must ensure they are exercised during Stage 2/Stage 4:
G5 (daily-loss gate), G8 (kill-switch state gate), CB1 (consecutive-loss circuit breaker).
The pre-live checklist (§6.6 items C2–C4) exercises these gates explicitly before Stage 4.
No new gate logic is defined here.]

---

### 6.10 Testing requirements

[FILL: Define the minimum test coverage required before this spec is considered implemented.
Follow TDD per CLAUDE.md. Tests live in `trading-agent/tests/`. Reference existing patterns:
no `__init__.py` in tests directory, monkeypatch `load_dotenv` where needed.]

[FILL: The consuming agent must define test cases for each of the following. For each test,
specify: test file path, test function name, what it asserts.]

#### Unit tests

- [FILL: `test_promotion_gate_schema.py` — `test_gate_object_fields_complete()`: construct a
  `IF-PROMOTION-GATE` object with all required fields and assert no field is missing or None.
  Covers all five stages separately.]
- [FILL: `test_acceptance_thresholds.py` — one test per threshold row in §6.5: given metrics
  at exactly the threshold boundary (edge case), assert the correct verdict (promote at ≥,
  reject at <).]
- [FILL: `test_oos_enforcement.py` — `test_overlapping_windows_produces_reject()`: construct
  a gate object where `opt_window_end >= eval_window_start`; assert verdict is `reject`.]
- [FILL: `test_insufficient_trades_hold.py` — `test_hold_when_trade_count_below_minimum()`:
  all metrics pass thresholds but `total_trades = 15 < 30`; assert verdict is `hold` and
  `failing_criteria` contains `"insufficient_trade_count"`.]
- [FILL: `test_fee_ratio_reject.py` — `test_reject_when_fee_ratio_exceeds_30pct()`: simulate
  metrics with `fee_pct_of_gross = 35.0`; assert `verdict=reject`. This is the primary
  failure mode from live HYPE data (observed 275% fee ratio at 0.2% threshold).]
- [FILL: `test_reversal_rate_reject.py` — `test_reject_when_reversal_rate_exceeds_25pct()`:
  simulate 10 reversals out of 30 trades (33%); assert `verdict=reject`.]
- [FILL: `test_parity_check.py` — `test_backtest_live_divergence_blocks_promotion()`:
  construct Stage 2 metrics with win rate 20pp below Stage 1 win rate; assert
  `parity_check.passed=false` and `verdict=hold`.]
- [FILL: `test_walk_forward.py` — `test_walk_forward_requires_2_of_3_folds()`: simulate 3
  walk-forward folds where PF > 1.0 in 2/3; assert `walk_forward_win_pct = 0.67` → passes.
  Simulate 1/3 passing → `verdict=reject`.]

#### Integration tests

- [FILL: `test_stage1_backtest_integration.py` — `test_full_stage1_pipeline()`: run a complete
  Stage 1 evaluation using `BacktestEngine` on cached HYPE candle data (use `CandleFetcher`
  with local cache). Assert the emitted `IF-PROMOTION-GATE` object contains all required
  fields and that the verdict is either `promote`, `hold`, or `reject` (not an error or
  exception).]
- [FILL: `test_stage3_forward_observer_integration.py` — `test_forward_observer_scoring_feeds_gate()`:
  run `ForwardObserver` on synthetic tick data, call `score()`, assert the `ConfigScore`
  fields map correctly into the `IF-PROMOTION-GATE.metrics.forward_expected_value` field.]
- [FILL: `test_prechecklist_all_items_covered.py` — `test_pre_live_checklist_completeness()`:
  enumerate all checklist items in §6.6 and assert the pre-live check function returns a
  result object with exactly those 10 items and a pass/fail for each.]
- [FILL: `test_demotion_trigger_fires.py` — `test_dt1_auto_demotion_on_excess_loss()`:
  simulate 7 days of Stage 5 P&L where net_pnl < −2 × backtest max drawdown; assert DT1
  fires, `WORKER_HALT` is emitted (mock the `IF-KILLSWITCH` channel), and a new
  `IF-PROMOTION-GATE` with `verdict=hold` is emitted.]
- [FILL: `test_promotion_gate_consumed_by_cicd.py` — `test_cicd_gate_check_passes_only_once()`:
  emit a Stage 4 gate object with `verdict=promote`; simulate CI/CD consuming it; assert
  `consumed_by_cicd=true`; assert a second CI/CD check on the same object fails (object
  already consumed, preventing double-deploy).]

---

## 7. Interface contracts you own

The consuming agent MUST append the following row to the context pack §6 registry. It is
registered as **Status: Defined** once the spec is complete.

### `IF-PROMOTION-GATE`

- **Owner prompt:** 20
- **Consumers:** 19 (CI/CD — gates release to production), 21 (param tuning — triggers
  re-tune on reject/hold), 24 (evals — uses gate objects as strategy evidence records)
- **Summary:** Promotion verdict object emitted at the end of each of the five staged
  promotion gates (Backtest → Testnet Soak → Forward-Observe → Canary Live → Full Pilot).
  Fields: `gate_id` (UUID), `stage` (enum), `strategy_id` (worker identity), `symbol`,
  `config_hash` (SHA-256), `eval_window_start/end`, `opt_window_end`, `metrics` (full
  `BacktestMetrics`-equivalent plus stage-specific fields), `thresholds` (snapshot),
  `verdict` (promote/hold/reject), `failing_criteria`, `parity_check`, `evidence_links`,
  `auto_or_human`, `approved_by`, `ts`, `promoted_at`, `consumed_by_cicd`. Append-only —
  never mutated after emission. See spec 20 §6.3 for full field-level schema.

> **Registry update instruction:** After completing the spec, open
> `trading-agent/docs/production/01-shared-context-pack.md`, find the `IF-PROMOTION-GATE` row
> in §6, and change its `Status` from `TBD` to `Defined`. Fill the `Summary` column with the
> one-line description above. Do not edit any other row.

---

## 8. Acceptance criteria

Paul considers the spec complete when ALL of the following are satisfied:

- [ ] All five stages are fully specified: entry criteria, what is measured, duration/sample
      minimum, promote/hold/reject decision table, auto-vs-human gate rule.
- [ ] `IF-PROMOTION-GATE` schema has all fields specified with types, nullability, and the
      `hold` vs `reject` distinction defined precisely.
- [ ] Acceptance thresholds table (§6.5) is complete with numeric values and rationale for
      every row. Every number is traceable to a repo insight or empirical result.
- [ ] Pre-live checklist (§6.6) has exactly 10 items, each with a concrete verification
      command or skill reference, not just prose.
- [ ] Walk-forward protocol (SR3) specifies window sizes, fold count, minimum data requirement,
      and the pass condition as executable pseudocode.
- [ ] Overfitting guard (SR4) specifies the top-N selection, out-of-sample re-rank, and
      consistency check rules.
- [ ] Parity check (SR5) specifies the divergence formula and tolerance values as pseudocode.
- [ ] Demotion and rollback criteria (§6.7) have a decision table for all auto-demotion
      triggers (DT1–DT5) and rollback triggers (RT1–RT3) with evaluation windows and scope.
- [ ] Integration points for prompts 17, 19, 21, 24 are explicitly stated, including metric
      names following context pack §5 convention.
- [ ] Testing requirements enumerate at minimum all listed unit and integration tests.
- [ ] No `[FILL]` placeholders remain in the output spec.
- [ ] The `IF-PROMOTION-GATE` contract is appended/updated in context pack §6 with
      `Status: Defined`.
- [ ] No decisions outside this spec's ownership scope have been made (non-goals honored:
      runtime gate logic, CI/CD mechanics, tuning algorithms, agent roles, eval framework).
- [ ] Open cross-prompt conflicts (if any) are flagged `@paul` in §9.

---

## 9. Handoff

**Downstream prompts that consume this spec:**

| Prompt | What it needs from spec 20 |
|--------|---------------------------|
| 19 — CI/CD & release | `IF-PROMOTION-GATE` verdict schema; which stage/fields to check before allowing a prod deploy; `consumed_by_cicd` flag protocol. |
| 21 — Param tuning & strategy health | Demotion triggers DT1–DT5 and rollback triggers RT1–RT3 as re-tune inputs; `verdict=reject` vs `verdict=hold` distinction determines re-tune vs extend-soak. |
| 24 — Evaluations | Full `IF-PROMOTION-GATE` object as the strategy evidence record; longitudinal stage history for scorecard generation. |
| 17 — Observability | Seven metric names from §6.9 to build sinks for. |
| 22 — Agent roles | Which stages are auto (agent autonomy: 1, 3) vs human-gated (human approval required: 2→3, 3→4, 4→5). Demotion DT1–DT5 is autonomous; rollback RT1–RT3 is human-gated. |

**One-paragraph summary to pass to those agents:**

> Spec 20 owns the five-stage promotion pipeline (Backtest → Testnet Soak → Forward-Observe →
> Canary Live → Full Pilot) and the `IF-PROMOTION-GATE` verdict object consumed by prompts 19,
> 21, and 24. Key thresholds (grounded in HYPE empirical data): min 30 trades before trusting
> any metric; min profit factor 1.3 (testnet) / 1.5 (live); max fee ratio 30% of gross P&L
> (the primary failure mode — observed 275% at 0.002 threshold live); max reversal rate 25%;
> max equity drawdown 10% of pilot capital (testnet), 5% (live); win rate net ≥ 55%.
> Out-of-sample enforcement is mechanical: opt window must end ≥ 3 days before eval window.
> Walk-forward requires 2/3 folds profitable. Backtest→live divergence tolerance: ±20pp WR,
> ±0.5 PF. Stages 1 and 3 are fully autonomous (agent/ops or agent/tuner may run them).
> Stages 2→3, 3→4, and 4→5 transitions require Paul's explicit approval. Auto-demotion
> (Stage 5 → Stage 3) fires on 5 triggers (DT1–DT5) without human intervention; rollback
> (Stage 5 → Stage 1) requires Paul's review. Pre-live checklist has 10 items — C3 and C4
> (kill switch tests) require Paul's personal sign-off. The `IF-PROMOTION-GATE` object carries
> `config_hash` (SHA-256) to ensure the evaluated config is exactly the deployed config.
