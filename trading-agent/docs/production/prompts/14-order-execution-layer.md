# Prompt 14 — Order Execution Layer

> **You are a production spec author.** Your job is to fill the spec skeleton in §6 completely
> and write the result to `trading-agent/docs/production/specs/14-order-execution-layer.md`.
> Do NOT implement code. Do NOT make decisions owned by other prompts (see §4).
> When done, append the completed `IF-ORDER-REQUEST` row to the Interface Contract Registry
> in `01-shared-context-pack.md` §6 and report contracts registered + cross-prompt conflicts.

---

## 1. Role & mission

You are authoring the **Order Execution Layer spec** for a production Hyperliquid trading system.
This is Tier 2 of the system (runs alongside 11, 12, 13, 16 — see orchestration guide §2).

Your ONE output: a complete spec at `trading-agent/docs/production/specs/14-order-execution-layer.md`
that a future engineer can implement without asking clarifying questions about execution mechanics.

The execution layer sits between risk gates and the exchange. It:
- Translates strategy Signals (`IF-SIGNAL-SCHEMA`) into on-exchange orders after receiving a
  gate verdict (`IF-GATE-DECISION`) from prompt 16.
- Owns the Hyperliquid SDK interaction surface entirely.
- Owns idempotency, retry logic, and the reconciliation loop.
- Feeds fill events into the telemetry pipeline (`IF-TELEMETRY-EVENT`).
- Enforces the wallet/query conventions that prevent the ghost-close bug (see §3).

---

## 2. Required reading

Before filling the skeleton, read these IN FULL:

1. `trading-agent/docs/production/01-shared-context-pack.md` — locked decisions, naming
   conventions, risk envelope, interface contract registry.
2. `trading-agent/src/exchanges/hyperliquid/adapter.py` — existing HL SDK usage patterns:
   `exchange.order()`, `exchange.cancel()`, precision rounding helpers (`_round_size`,
   `_round_price`), the `make_info` / `make_exchange` factory pattern, and the
   `vault_address or account_address or wallet.address` query-resolution idiom.
3. `trading-agent/src/utils/sub_account_transfer.py` — sub-account transfer mechanics and
   how `MAINNET_ACCOUNT_ADDRESS` (main wallet) differs from the API wallet.

Skim for pattern awareness (do NOT re-derive from scratch):
- `trading-agent/src/strategies/dc_adaptive/adaptive_bridge.py` — how a live bridge
  currently wires signal → order → telemetry.

---

## 3. Locked decisions (non-negotiable)

These come from the context pack (§2) and project memory. Do not relitigate.

| ID | Decision |
|----|----------|
| D2 | Agents autonomous within risk envelope; money-moving actions outside limits are human-gated. |
| D8 | API wallets per strategy/sub-account via GCP Secret Manager; master key never touches runtime. |
| D11 | Execution venue: Hyperliquid mainnet; testnet for validation. |
| **E1** | **Ghost-close prevention (CRITICAL):** every query to Hyperliquid for positions, fills, or open orders MUST resolve the address as `vault_address or account_address or wallet.address`. `MAINNET_ACCOUNT_ADDRESS` (main wallet `0xFfe8...`) takes priority for fill/position queries. Querying the API wallet (`0x12DE...`) instead finds no position and silently closes sub-account trades. This rule is mandatory in all code paths — entry, exit, reconciliation, status-check. |
| **E2** | Round-trip taker fee ≈ 0.07% (0.035%/side). All sizing and TP/SL break-even calculations must bake in this fee. |
| **E3** | Hyperliquid is the **source of truth**. Local order/position state is a cache; reconciliation always wins. |
| **E4** | Order placement is **async with confirmation poll** (default). Synchronous mode is a config option for testnet debugging only. |
| **E5** | On kill switch (`IF-KILLSWITCH`): flatten all positions immediately using reduce-only IOC orders; cancel all open orders; do not accept new signals until explicitly unpaused. |
| **E6** | Size precision: perps allow 6 total significant decimal digits (`szDecimals` from `meta()`); round size ROUND_DOWN; round buy price ROUND_DOWN, sell price ROUND_UP. Use `hl_meta.make_info` / `make_exchange` factory to construct SDK objects (sanitizes malformed spotMeta). |

---

## 4. Scope & non-goals

**You OWN:** signal-to-order translation, Hyperliquid SDK interaction, idempotency, retry/backoff,
reconciliation loop, wallet delegation, position management, fill capture, slippage measurement,
and the `IF-ORDER-REQUEST` contract.

**You MUST NOT decide:**
- Strategy logic or signal generation — owned by prompt 12 (`IF-SIGNAL-SCHEMA`).
- Which risk limits apply or gate semantics — owned by prompt 16 (`IF-GATE-DECISION`,
  `IF-KILLSWITCH`). You ENFORCE gate verdicts; you do not define them.
- Secret storage, rotation, or IAM — owned by prompt 15 (`IF-SECRET-REF`). You consume
  the resolved secret reference; you never handle raw keys directly in business logic.
- Telemetry schema or BQ table layout — owned by prompt 13/17 (`IF-TELEMETRY-EVENT`).
  You emit events using the defined event types; you do not change the schema.
- Compute substrate, deployment, or container runtime — owned by prompts 10/11.
- Dashboard or metric definitions — owned by prompts 17/18. You EMIT the raw events that
  those prompts surface; naming follows context pack §5.

---

## 5. Open questions & defaults

For each question below, the default is what the spec should use **unless you have a strong
reason to deviate** (document any deviation inline). Flag `@paul` only for items that have
true business-level ambiguity not resolvable by technical judgment.

| # | Question | Default to use |
|---|----------|----------------|
| Q1 | Sync vs async order placement? | Async with confirmation poll (E4). Sync available as `HLQ_EXEC_SYNC_MODE=true` for testnet only. |
| Q2 | Reconciliation interval? | Every **30 seconds** + triggered on WebSocket reconnect + on any failed order. |
| Q3 | Order retry ceiling? | **3 attempts** with exponential backoff (0.5s, 1s, 2s). After 3 failures: log ERROR, emit `IF-TELEMETRY-EVENT` `ORDER_FAILED`, fail-closed (no order placed). |
| Q4 | Ambiguous timeout handling (did the order land)? | On timeout: query `info.query_order_by_oid` once. If status is `filled` or `open`, treat as success. If not found after 1 retry query, treat as failed and allow re-submission with a new idempotency key. |
| Q5 | Partial fill handling? | Track partial fill quantity. Re-submit remainder as a new order with fresh idempotency key. Emit fill event for each partial. If remainder < min lot size, drop it and log. |
| Q6 | Client order ID / idempotency key format? | `{worker_id}:{signal_id}:{attempt}` as a deterministic string. Worker ID follows context pack §5 naming: `worker/{strategy}/{symbol}/{env}`. Hashed to fit HL's cloid field (64-char hex). |
| Q7 | Position sizing method? | Notional USD target from `IF-SIGNAL-SCHEMA`; divide by mark price; round down to lot size; enforce min order size and `MAX_POSITION_USD_PER_STRATEGY` cap. |
| Q8 | Leverage setting? | Set once at worker startup (and after reconnect). Default 1x cross-margin for pilot (matches `MAX_LEVERAGE` from §4). Re-set if leverage drift detected in reconciliation. |
| Q9 | Market vs limit orders? | **IOC limit with ±1% slippage** for entries/exits (matches existing adapter). Post-only GTC limit for maker fills when strategy explicitly requests it (future). |
| Q10 | Reconciliation drift threshold before repair? | Position size mismatch > **0.5 × min_lot_size**: trigger repair. Stale open order > **60 seconds** past expected fill: cancel and re-evaluate. |
| Q11 | Kill switch flatten timeout? | Target all positions closed within **10 seconds**; if any remain after 15s, retry once; if still open after 30s, escalate via `IF-TELEMETRY-EVENT` `KILL_SWITCH_INCOMPLETE` and alert. `@paul` — confirm 30s escalation window is acceptable. |
| Q12 | Sub-account isolation model? | One strategy×symbol worker → one sub-account address. Worker reads its sub-account address from its resolved `IF-SECRET-REF`. Cross-worker position queries always scope to the worker's own sub-account. |

---

## 6. Spec skeleton to fill

> Fill EVERY section. Use "TBD — @paul" only where genuine business ambiguity remains after
> applying the defaults above. Do not leave structural sections blank.

---

### 6.1 Overview & responsibilities

_One paragraph: what this layer does, what it does not do, where it sits in the lifecycle
(data → strategy → gates → **execute** → reconcile). Reference the trading lifecycle diagram
from context pack §3._

---

### 6.2 Interface contracts consumed

| Contract | Owner | How this layer uses it |
|----------|-------|------------------------|
| `IF-SIGNAL-SCHEMA` | 12 | Fields consumed: ... |
| `IF-GATE-DECISION` | 16 | Fields consumed: verdict, reason, gate_id, worker_id; execution proceeds only on `verdict == PASS` |
| `IF-SECRET-REF` | 15 | Consumed to resolve: API wallet private key, sub-account address, per-strategy |
| `IF-KILLSWITCH` | 16 | Scope consumed: per-worker + global; response procedure |
| `IF-TELEMETRY-EVENT` | 13/17 | Events emitted: list all event types this layer emits |

---

### 6.3 IF-ORDER-REQUEST contract (owned here)

Define the complete schema for the order request and response objects that flow between the
risk gate (16), execution layer (14), and strategy runtime (12).

#### 6.3.1 OrderRequest fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `order_id` | string (uuid4) | yes | Globally unique request ID generated by the caller |
| `idempotency_key` | string (64-char hex) | yes | SHA-256 of `{worker_id}:{signal_id}:{attempt}` — used as HL cloid |
| `worker_id` | string | yes | `worker/{strategy}/{symbol}/{env}` per context pack §5 |
| `symbol` | string | yes | HL asset name (e.g. `HYPE`, `SOL`) |
| `side` | enum `BUY\|SELL` | yes | Direction |
| `size_usd` | float | yes | Notional USD target (pre-leverage) |
| `order_type` | enum `IOC_LIMIT\|GTC_LIMIT\|POST_ONLY` | yes | Execution style |
| `tif` | enum `Ioc\|Gtc\|Alo` | yes | Derived from order_type; passed to HL SDK |
| `reduce_only` | bool | yes | True for exit/flatten orders |
| `slippage_bps` | int | no | Override slippage tolerance in bps; default 100 (1%) |
| `price_hint` | float | no | Limit price hint; execution layer rounds per precision rules |
| `signal_id` | string | yes | ID from originating `IF-SIGNAL-SCHEMA` signal; for audit trail |
| `attempt` | int | yes | 1-indexed retry counter; increments on retry, resets on new signal |
| `requested_at_ms` | int | yes | Unix ms timestamp when request was created |
| `sub_account_address` | string | yes | Resolved from `IF-SECRET-REF`; the query address for fills |

_Fill in: any additional fields needed for partial-fill tracking, kill-switch context, etc._

#### 6.3.2 OrderResponse fields

| Field | Type | Description |
|-------|------|-------------|
| `order_id` | string | Echo of request order_id |
| `hl_oid` | int \| null | Hyperliquid exchange order ID (null if not yet placed) |
| `idempotency_key` | string | Echo of request idempotency_key |
| `status` | enum | `SUBMITTED \| FILLED \| PARTIAL \| CANCELLED \| FAILED \| TIMEOUT` |
| `filled_size` | float | Quantity filled so far (0.0 if not yet filled) |
| `filled_price_avg` | float \| null | Average fill price (null if not filled) |
| `remaining_size` | float | Unfilled quantity |
| `fee_paid_usd` | float | Estimated fee (filled_size × filled_price_avg × 0.00035 × 2) |
| `slippage_bps` | float \| null | Actual slippage vs mark price at submission (null until filled) |
| `responded_at_ms` | int | Unix ms when this response was recorded |
| `error_message` | string \| null | Present on FAILED status |

_Fill in: how partial responses are emitted over time (streaming vs final-only)._

#### 6.3.3 Idempotency guarantee

_Describe: what constitutes a "duplicate" request; how duplicates are detected (in-memory map
keyed on idempotency_key, TTL); what happens when a duplicate arrives (return cached response,
no re-submission); what happens after a crash (idempotency map is rebuilt from HL fills on
reconciliation startup)._

---

### 6.4 Signal → Order translation pipeline

_Define the exact sequence of steps from receiving a `IF-SIGNAL-SCHEMA` signal to a confirmed
or failed order. This is the critical path — every step must be named._

```
[SIGNAL received]
       │
       ▼
1. Gate check: call IF-GATE-DECISION. If verdict != PASS → log, emit SIGNAL_GATED telemetry, return.
       │
       ▼
2. Kill-switch check: is IF-KILLSWITCH active for this worker or globally? If yes → discard, return.
       │
       ▼
3. Duplicate check: is idempotency_key already in in-memory map? If yes → return cached OrderResponse.
       │
       ▼
4. Size calculation:
   a. Fetch mark price via info.all_mids(symbol)
   b. size_coins = floor(size_usd / mark_price, sz_decimals) using _round_size
   c. Check size_coins >= min_lot_size; if not → discard, log WARNING
   d. Check notional <= MAX_POSITION_USD_PER_STRATEGY; if not → clip or fail per policy (TBD @paul)
       │
       ▼
5. Price calculation:
   a. slippage_price = mark_price × (1 + slippage_bps/10000) for BUY, × (1 - ...) for SELL
   b. limit_price = _round_price(symbol, slippage_price, is_buy)
       │
       ▼
6. Build OrderRequest (fill all fields including idempotency_key, sub_account_address)
       │
       ▼
7. Place order: exchange.order(name, is_buy, sz, limit_px, order_type, reduce_only)
   — uses API wallet as signer; vault_address / account_address for fill attribution (E1)
       │
       ▼
8. Record in idempotency map: key → {hl_oid, status=SUBMITTED, requested_at_ms}
       │
       ▼
9. Async confirmation poll: query_order_by_oid after ~200ms; if still open, poll again at 1s
   — on FILLED: update map, emit FILL telemetry event
   — on TIMEOUT (Q4): apply ambiguous-timeout handler
   — on FAILED/REJECTED: apply retry logic (Q3)
       │
       ▼
10. Emit OrderResponse to strategy runtime (IF-ORDER-REQUEST response direction)
11. Emit IF-TELEMETRY-EVENT: TRADE_ENTRY or ORDER_FAILED
```

_Fill in: exact field mappings from IF-SIGNAL-SCHEMA to OrderRequest. What signal fields
map to which order fields? What is the minimum viable signal for an order to be placed?_

---

### 6.5 Hyperliquid SDK usage specification

_The spec must prescribe the exact SDK call patterns so the implementer never guesses._

#### 6.5.1 Object construction

- SDK objects constructed via `utils.hl_meta.make_info(base_url, skip_ws=True)` and
  `utils.hl_meta.make_exchange(wallet, base_url)`. These factories sanitize malformed
  spotMeta (bug documented 2026-05) and are the ONLY approved construction path.
- One `Info` object and one `Exchange` object per worker process.
- `Exchange` is initialized with the API wallet (private key from `IF-SECRET-REF`).
- Leverage set via `exchange.update_leverage(leverage, name, is_cross)` at startup.

#### 6.5.2 Order placement

_Prescribe: call signature for IOC market-equivalent, GTC limit, and reduce-only close.
Reference the existing adapter patterns. State exactly which `tif` strings map to which use
cases. State that reduce_only=True is mandatory for all exit orders._

#### 6.5.3 Address resolution (ghost-close prevention — E1)

_This section is MANDATORY and must be reproduced verbatim or by clear reference in any
code that queries positions, fills, or open orders._

The canonical address resolution for ALL queries:

```python
query_addr = (
    getattr(self.exchange, "vault_address", None)   # sub-account (highest priority)
    or getattr(self.exchange, "account_address", None)  # delegated main wallet
    or self.exchange.wallet.address                  # API wallet fallback (should rarely be used)
)
```

**Why this matters:** `MAINNET_ACCOUNT_ADDRESS` (`0xFfe8...`) is the main wallet where
fills and positions are recorded. The API wallet (`0x12DE...`) is only the transaction
signer. Querying the API wallet address for positions returns empty results, causing the
system to believe no position exists and ghost-close sub-account trades. This bug was
observed in production and is documented in project memory. All new code paths — entry
confirmation, reconciliation, fill fetching, kill-switch flatten — MUST use the canonical
resolution above.

_Fill in: describe how vault_address and account_address are set during worker startup
(loaded from IF-SECRET-REF); how to verify at startup that the resolved address has
the expected account value > 0 (sanity check to catch misconfiguration early)._

#### 6.5.4 Cancellation

_Prescribe: `exchange.cancel(name, oid)` call; how to look up asset name for a given oid
(query open_orders using canonical address); what to do if order not found (treat as
already cancelled, not an error)._

#### 6.5.5 Precision rules

_Summarize the rules from the existing adapter (do not re-implement, reference):_
- `sz_decimals` from `meta()` universe; 6 total significant figures for perps, 8 for spot.
- Size rounded ROUND_DOWN via `_round_size`.
- Price rounded ROUND_DOWN for buys, ROUND_UP for sells via `_round_price`.
- Non-integer prices capped at 5 significant figures.
- These rules are already implemented in `HyperliquidAdapter`; the production execution
  layer reuses or inherits this implementation.

#### 6.5.6 Fee accounting

_Every TP/SL break-even check must incorporate round-trip fee. Define:_
- `FEE_RATE_ONE_SIDE = 0.00035` (0.035%)
- `ROUND_TRIP_FEE_RATE = 0.00070` (0.07%)
- Break-even move = `ROUND_TRIP_FEE_RATE / (1 - ROUND_TRIP_FEE_RATE)` ≈ 0.070049%
- Warn (do not block) if a signal's TP target is less than 2× break-even (i.e., TP < 0.14%).
  At that level fees consume >50% of the expected gain — log a WARNING and emit telemetry.

---

### 6.6 Idempotency & retry specification

#### 6.6.1 Client order ID (cloid) scheme

_Define fully:_
- Input: `worker_id` (e.g. `worker/dc_adaptive/HYPE/prod`) + `signal_id` (uuid from strategy)
  + `attempt` (integer, starts at 1).
- Concatenate as `f"{worker_id}:{signal_id}:{attempt}"`, encode UTF-8, SHA-256 → hex string.
- Truncate or pad to 64 hex characters to fit HL's cloid field.
- On retry: increment `attempt`, produce a NEW cloid. This distinguishes retry attempts as
  separate orders so HL never deduplicate them unintentionally.
- On duplicate submission (same signal_id, same attempt): cloid matches → HL rejects as
  duplicate; local idempotency map returns the cached response immediately.

#### 6.6.2 In-memory idempotency map

_Define:_
- Structure: `dict[idempotency_key → OrderResponse]`
- TTL: entries expire after **300 seconds** (5 minutes) — long enough to cover any retry
  window, short enough to not grow unbounded.
- Thread safety: if worker is async (asyncio), the map is accessed only from the event loop.
  If multi-threaded, use a `threading.Lock`.
- Post-crash rebuild: on startup reconciliation, query last N fills from HL, reconstruct
  in-flight order states, backfill idempotency map entries with status=FILLED.

#### 6.6.3 Retry policy

_Define the finite state machine:_

```
PENDING → SUBMITTED → FILLED       (happy path)
                    → PARTIAL       (partial fill; remainder re-queued)
                    → CANCELLED     (cancelled by system or user)
                    → TIMEOUT       → [ambiguous-timeout handler]
SUBMITTED → FAILED  → [retry if attempt < 3, else TERMINAL_FAILED]
TERMINAL_FAILED     → emit ORDER_FAILED telemetry + log ERROR + do not retry
```

_State transitions: specify which HL API responses or exceptions trigger each transition.
Distinguish transient errors (HTTP 5xx, connection timeout, rate limit) from terminal errors
(insufficient margin, bad order size, unknown asset) — only transient errors are retried._

#### 6.6.4 Ambiguous timeout handler

_Define exactly:_
1. Call `info.query_order_by_oid(query_addr, oid)` once (with 2s timeout).
2. If result.status == `filled` or `open`: treat as success; update local state.
3. If result.status == `canceled` or `marginCanceled`: treat as failed, increment attempt.
4. If no result (404 / empty): treat as failed, safe to retry with new idempotency key.
5. If query itself times out: treat conservatively as UNKNOWN; do NOT re-submit; trigger
   reconciliation immediately; log ERROR; emit TELEMETRY ORDER_AMBIGUOUS event.

---

### 6.7 Reconciliation loop specification (source of truth = HL)

This is the most critical safety mechanism. It detects and repairs state drift between the
worker's local model and what is actually on the exchange.

#### 6.7.1 Trigger conditions

Reconciliation runs:
- On a timer: every **30 seconds** (Q2 default; configurable via `HLQ_RECON_INTERVAL_S`).
- On WebSocket reconnect event (always run immediately after reconnect).
- After any failed or ambiguous order (run within 1 second of detection).
- On worker startup (run before accepting new signals).

#### 6.7.2 Reconciliation procedure

_Define step by step:_

```
1. Fetch ground truth from HL:
   a. positions  = info.user_state(query_addr)["assetPositions"]  -- canonical address (E1)
   b. open_orders = info.open_orders(query_addr)
   c. recent_fills = info.user_fills_by_time(query_addr, since_ms)

2. Compare to local position model:
   For each symbol the worker tracks:
   a. actual_size  = HL position szi for this symbol (0 if not in assetPositions)
   b. expected_size = worker's local position cache
   c. If |actual_size - expected_size| > drift_threshold (Q10): trigger repair

3. Repair actions:
   a. Position larger than expected (double-buy bug): place reduce-only IOC to flatten excess.
   b. Position smaller than expected (partial fill or ghost-close): re-evaluate signal state;
      do NOT blindly re-enter — re-enter only if original signal is still active per strategy.
   c. Position in wrong direction (flip bug): flatten immediately, emit POSITION_FLIP_DETECTED.
   d. Stale open order (age > 60s, Q10): cancel via exchange.cancel(); log; re-evaluate.

4. Rebuild idempotency map from recent fills (backfill missing entries).

5. Detect leverage drift: if HL reports leverage != configured leverage, reset via update_leverage.

6. Emit IF-TELEMETRY-EVENT RECONCILIATION_RUN with: timestamp, symbols_checked,
   drifts_detected, repairs_attempted, repairs_succeeded.
```

#### 6.7.3 Post-crash state reconstruction

_On cold start after a crash:_
- Query `info.user_state(query_addr)` for open positions. Any open position not matching a
  known strategy signal is flagged as ORPHAN and triggers a human-gated decision (via
  `IF-AGENT-ACTION` once available; for now log CRITICAL and pause worker).
- Query last 1000 fills (or configurable lookback) to reconstruct recent trade history.
- Re-validate leverage and cross-margin settings.
- Start reconciliation loop before accepting signals.

#### 6.7.4 Ghost-close prevention checklist

_Embed this as a literal checklist in the spec; every code review must verify all items:_

- [ ] All `user_state()` calls use `vault_address or account_address or wallet.address`.
- [ ] All `open_orders()` calls use the same canonical address.
- [ ] All `user_fills_by_time()` calls use the same canonical address.
- [ ] `MAINNET_ACCOUNT_ADDRESS` is loaded from env at startup and set as `account_address`.
- [ ] Worker startup logs the resolved query address; CI test asserts it is NOT the API wallet.
- [ ] Reconciliation asserts `accountValue > 0` at the resolved address before trusting results.

---

### 6.8 Wallet delegation & sub-account isolation

#### 6.8.1 Wallet roles

| Role | Address (example) | Purpose |
|------|-------------------|---------|
| API wallet | `0x12DE...` | Delegated signer; holds no funds; private key in Secret Manager |
| Main wallet | `0xFfe8...` | Holds capital; delegation target; used as `account_address` |
| Sub-account | per-strategy | Isolated capital per worker; address from `IF-SECRET-REF` |

_Fill in: how delegation is established (Hyperliquid account delegation mechanism);
whether each worker uses a unique API wallet or shares one (see D8 — one per strategy,
from Secret Manager); how the private key is loaded at worker startup via `IF-SECRET-REF`._

#### 6.8.2 Sub-account isolation invariant

- Each `worker/{strategy}/{symbol}/{env}` worker operates exclusively on ONE sub-account.
- The sub-account address is resolved from `IF-SECRET-REF` at startup and treated as
  immutable for the worker's lifetime.
- Reconciliation queries are scoped to that sub-account (`vault_address`).
- A worker MUST NOT query or modify positions on any other sub-account.
- Cross-sub-account position aggregation (for global kill switch) is performed by a
  separate coordinator process, not by individual workers.

#### 6.8.3 Kill-switch flatten procedure

_Triggered by `IF-KILLSWITCH` (per-worker or global):_

```
Per-worker flatten:
1. Set internal flag: stop accepting new signals.
2. Cancel all open orders (exchange.cancel per open oid, canonical address).
3. Query all open positions for this sub-account.
4. For each non-zero position: place reduce-only IOC order (1% slippage).
5. Poll for fills every 1s; repeat for any unfilled remainder (up to Q11 timeout).
6. Emit KILL_SWITCH_ACTIVATED telemetry.
7. On timeout (Q11): emit KILL_SWITCH_INCOMPLETE telemetry + alert @paul.

Global flatten:
- Coordinator iterates all active workers and triggers per-worker flatten in parallel.
- Coordinator is defined in prompt 22 (agent roles); execution layer exposes a per-worker
  flatten() method for the coordinator to call.
```

---

### 6.9 Position management API (internal interface)

_Define the internal methods the execution layer exposes to the strategy runtime (prompt 12).
These are NOT public APIs — they are the seam between strategy and execution._

| Method | Signature | Description |
|--------|-----------|-------------|
| `submit_order` | `(signal: Signal, gate_decision: GateDecision) -> OrderResponse` | Main entry point; runs §6.4 pipeline |
| `cancel_order` | `(hl_oid: int, symbol: str) -> bool` | Cancel by HL order ID |
| `flatten_position` | `(symbol: str, reason: str) -> OrderResponse` | Reduce-only close of entire position |
| `flatten_all` | `(reason: str) -> list[OrderResponse]` | Kill-switch handler; closes all positions |
| `get_position` | `(symbol: str) -> PositionSnapshot` | Returns cached position (reconciliation-fresh) |
| `get_open_orders` | `(symbol: str) -> list[OrderSummary]` | Returns open orders for symbol |

_Fill in: async vs sync signatures; error handling contract for each method (does it raise or
return an error sentinel?); whether callers should retry or let the execution layer retry._

---

### 6.10 Fill capture & telemetry

_Every fill must be captured and emitted before the order is considered complete._

#### 6.10.1 Fill event emission

For each fill (full or partial), emit `IF-TELEMETRY-EVENT` with event type `FILL`:

| Field | Source |
|-------|--------|
| `event_type` | `FILL` |
| `session_id` | worker session UUID |
| `worker_id` | from OrderRequest |
| `symbol` | from fill |
| `side` | from fill |
| `filled_size` | from fill |
| `filled_price` | from fill |
| `hl_oid` | from fill |
| `signal_id` | from originating OrderRequest |
| `order_id` | from OrderRequest |
| `fee_paid_usd` | calculated: `filled_size × filled_price × FEE_RATE_ONE_SIDE` |
| `slippage_bps` | `(filled_price - mark_price_at_submit) / mark_price_at_submit × 10000` |
| `fill_timestamp_ms` | from HL fill event |

#### 6.10.2 Slippage measurement

_Define:_
- Capture `mark_price_at_submit` from `info.all_mids()` immediately before `exchange.order()`.
- After fill confirmation, compute: `slippage_bps = abs(filled_price - mark_price_at_submit) / mark_price_at_submit × 10000`.
- Emit as part of FILL event.
- If `slippage_bps > 50` (0.5%): log WARNING (expected max is 100bps / 1%).

#### 6.10.3 Post-trade P&L attribution

_The execution layer computes and emits realized P&L on position close:_
- `gross_pnl_usd = (exit_price - entry_price) × size × direction_sign`
- `net_pnl_usd = gross_pnl_usd - total_fees_paid_usd`
- Emit `IF-TELEMETRY-EVENT` `TRADE_EXIT` with `net_pnl_usd`, `gross_pnl_usd`,
  `max_favorable_excursion_pct` (MFE), `max_adverse_excursion_pct` (MAE),
  `trade_duration_s`, `trade_id` (links TRADE_ENTRY ↔ TRADE_EXIT in BQ).

_The MFE/MAE tracking (high/low water marks during position lifetime) is handled by the
existing `TrailingRiskManager` pattern; the execution layer reads those values at close._

---

### 6.11 Configuration reference

_All tunable parameters, their env var names (`HLQ_` prefix for new ones), and their defaults._

| Parameter | Env var | Default | Notes |
|-----------|---------|---------|-------|
| Reconciliation interval | `HLQ_RECON_INTERVAL_S` | 30 | Seconds between scheduled recon runs |
| Order retry ceiling | `HLQ_ORDER_MAX_RETRIES` | 3 | Max attempts before TERMINAL_FAILED |
| Retry backoff base | `HLQ_ORDER_RETRY_BACKOFF_S` | 0.5 | First retry wait; doubled each attempt |
| Idempotency TTL | `HLQ_IDEM_TTL_S` | 300 | Seconds before map entry expires |
| Slippage default bps | `HLQ_SLIPPAGE_DEFAULT_BPS` | 100 | 1%; override per order via OrderRequest |
| Stale order threshold | `HLQ_STALE_ORDER_AGE_S` | 60 | Seconds before open order is cancelled |
| Drift threshold | `HLQ_RECON_DRIFT_THRESHOLD` | 0.5 × min_lot | Min mismatch size to trigger repair |
| Kill-switch timeout | `HLQ_KILL_SWITCH_TIMEOUT_S` | 30 | Seconds before KILL_SWITCH_INCOMPLETE |
| Sync mode (testnet) | `HLQ_EXEC_SYNC_MODE` | false | Set true only for testnet debugging |
| Confirmation poll initial | `HLQ_CONFIRM_POLL_INITIAL_MS` | 200 | ms before first confirmation query |
| Confirmation poll retry | `HLQ_CONFIRM_POLL_RETRY_MS` | 1000 | ms before second confirmation query |
| Fee rate one side | `HLQ_FEE_RATE_ONE_SIDE` | 0.00035 | Update if HL fee tier changes |

---

### 6.12 Testing requirements

_The spec must specify what must be tested; the test plan is not implementation detail — it
is a spec requirement._

| Test category | Required coverage |
|---------------|-------------------|
| Unit: signal → order translation | All field mappings; fee break-even warning; size clipping |
| Unit: idempotency map | Duplicate detection; TTL expiry; post-crash rebuild from fills |
| Unit: retry FSM | All state transitions; transient vs terminal error classification |
| Unit: ambiguous timeout handler | All 5 branches (filled, open, cancelled, not-found, query-timeout) |
| Unit: reconciliation | Drift detection; all 4 repair branches; leverage drift |
| Unit: ghost-close prevention | Assert query_addr != API_wallet_address for every query path |
| Unit: precision rounding | Buy/sell price rounding; size round-down; min-lot enforcement |
| Unit: fee accounting | Break-even calc; warning threshold; FILL event fee field |
| Integration: HL testnet | Place → confirm → cancel round trip; partial fill handling |
| Integration: reconciliation on reconnect | Simulate WS drop; verify recon fires and state is correct |
| Integration: kill switch | Trigger per-worker flatten; verify all positions closed |
| E2E: crash recovery | Kill worker mid-trade; restart; verify orphan detection and pause |

_Test files should be placed in `trading-agent/tests/execution/`. Tests must NOT require
a live mainnet connection; use testnet or a mock `Info`/`Exchange` (pass mocks via DI)._

---

### 6.13 Observability hooks (summary — detail owned by prompt 17)

_This section lists what the execution layer EMITS; prompt 17 owns the metric definitions._

Cloud Monitoring metrics to emit (naming: `custom.googleapis.com/hlq/<domain>/<metric>`):
- `hlq/execution/orders_submitted_total` — counter, labels: worker_id, symbol, side
- `hlq/execution/orders_filled_total` — counter, labels: worker_id, symbol, side
- `hlq/execution/orders_failed_total` — counter, labels: worker_id, symbol, reason
- `hlq/execution/slippage_bps` — histogram, labels: worker_id, symbol, side
- `hlq/execution/fill_latency_ms` — histogram: time from submit to fill confirmation
- `hlq/execution/recon_drifts_detected` — counter, labels: worker_id, symbol, drift_type
- `hlq/execution/kill_switch_activations` — counter, labels: scope (per_worker/global)

Structured log fields on every order event (for Cloud Logging):
- `worker_id`, `symbol`, `order_id`, `hl_oid`, `signal_id`, `status`, `attempt`,
  `filled_size`, `filled_price`, `slippage_bps`, `fee_paid_usd`, `net_pnl_usd` (on close)

---

## 7. Interface contracts you own

When the consuming agent writes the spec, it MUST append the following row to
`01-shared-context-pack.md` §6 Interface Contract Registry. Do not edit any other row.

```
| `IF-ORDER-REQUEST` | 14 | 12, 16 | DEFINED | OrderRequest + OrderResponse schemas;
  idempotency key = SHA-256({worker_id}:{signal_id}:{attempt}); status FSM:
  PENDING→SUBMITTED→FILLED|PARTIAL|CANCELLED|FAILED|TIMEOUT|TERMINAL_FAILED;
  query address MUST be vault_address or account_address or wallet.address (ghost-close rule). |
```

Field summary for downstream consumers (12, 16):
- **Prompt 12 (strategy runtime):** call `submit_order(signal, gate_decision)` with a
  `Signal` object and the `GateDecision` returned by prompt 16's gate. Receive `OrderResponse`.
  Do not call any Hyperliquid SDK directly.
- **Prompt 16 (risk gates):** `GateDecision` is passed into `submit_order`. Execution layer
  checks `verdict == PASS` before placing any order. Execution layer does NOT implement gate
  logic — it enforces the verdict.

---

## 8. Acceptance criteria

The spec is complete (definition of done) when all of the following are true:

- [ ] §6.1 clearly states what execution owns and does not own.
- [ ] §6.3 defines all fields of OrderRequest and OrderResponse with types and constraints.
- [ ] §6.3.3 describes the idempotency guarantee end-to-end including post-crash rebuild.
- [ ] §6.4 names every step in the signal → order pipeline with no gaps.
- [ ] §6.5.3 is reproduced with the canonical `vault_address or account_address or wallet.address`
  pattern and a clear explanation of the ghost-close bug.
- [ ] §6.6 defines the complete retry FSM with transient vs terminal error distinction.
- [ ] §6.7 defines reconciliation triggers, procedure, and the post-crash reconstruction path.
- [ ] §6.7.4 ghost-close checklist has all 6 items with CI assertion noted.
- [ ] §6.8.3 defines the kill-switch flatten procedure step by step.
- [ ] §6.10 defines all fields of the FILL telemetry event and how slippage is measured.
- [ ] §6.11 lists all configurable parameters with env var names and defaults.
- [ ] §6.12 lists all required test categories; none say "TBD".
- [ ] `IF-ORDER-REQUEST` row appended to context pack §6.
- [ ] All cross-prompt conflicts documented in a "Cross-Prompt Conflicts" section with
  `@paul` flags for any that cannot be resolved by the spec author.

---

## 9. Handoff

### Downstream prompts that consume this spec

| Prompt | What they need from this spec |
|--------|-------------------------------|
| 16 (Risk gates) | `IF-ORDER-REQUEST` schema — specifically GateDecision passes as arg to `submit_order`; gate verdict field names |
| 12 (Strategy runtime) | `submit_order` / `flatten_position` / `get_position` method signatures; `IF-ORDER-REQUEST` request/response fields |
| 17 (Observability) | Full list of metrics, log fields, and telemetry events emitted by execution layer (§6.13) |
| 22 (Agent roles) | `flatten_all(reason)` method for global kill-switch coordinator; `KILL_SWITCH_INCOMPLETE` alert hook |

### One-paragraph summary for downstream agents

> The Order Execution Layer (prompt 14) owns everything between a gate-approved signal and a
> confirmed on-exchange fill. It translates `IF-SIGNAL-SCHEMA` signals into Hyperliquid SDK
> calls (`exchange.order`, `exchange.cancel`), enforces idempotency via a SHA-256-keyed in-memory
> map with 5-minute TTL, retries transient failures up to 3 times with exponential backoff, and
> runs a 30-second reconciliation loop that treats HL as ground truth and repairs drift. The
> critical safety rule — `vault_address or account_address or wallet.address` for all queries —
> prevents the ghost-close bug where querying the API wallet address finds no position and
> silently closes live sub-account trades. Fill events feed `IF-TELEMETRY-EVENT` with slippage
> and fee fields. Kill-switch flatten targets all positions closed within 10s, escalating at 30s.
> The owned contract is `IF-ORDER-REQUEST`; consumed contracts are `IF-SIGNAL-SCHEMA` (12),
> `IF-GATE-DECISION` (16), `IF-SECRET-REF` (15), `IF-KILLSWITCH` (16), `IF-TELEMETRY-EVENT` (13/17).
