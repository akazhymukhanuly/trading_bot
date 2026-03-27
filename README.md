# Adaptive Trading Bot v0.6.0

Operator-grade adaptive trading bot with paper simulation, semi-automatic live trading with Telegram approval, strong risk guardrails, and an offline ML research pipeline.

**Default mode is paper. No real money is ever touched without explicit operator action.**

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          MAIN LOOP (per symbol)                          │
│  Data → Regime → Strategy → [ML Gate] → Risk → [Approval] → Execution → DB │
└──────────────────────────────────────────────────────────────────────────┘

PublicMarketDataAdapter (ccxt, no auth required)
    └─→ RegimeDetector (TREND / RANGE / HIGH_VOL / NO_TRADE)
        └─→ StrategySelector (EMA crossover | Bollinger Bands)
            └─→ [Optional MLScorer — no-trade gate / confidence adjuster]
                └─→ RiskManager (13 checks with full explanation)
                    │
                    ├─→ paper mode       → PaperExecutionEngine (simulation)
                    ├─→ semi_auto_live   → Telegram approval → CcxtPrivateAdapter
                    └─→ live (blocked)   → requires explicit unlock key

Persistence: SQLite — 12 tables, full audit trail
Dashboard:   Streamlit — read-only operator monitoring UI (6 pages)
Controls:    Telegram bot — approve/reject, pause/resume, flatten, status

┌──────────────────────────────────────────────────────────────────────────┐
│                     OFFLINE RESEARCH PIPELINE (separate)                 │
│  ccxt OHLCV → Features → Train/Val/Test split → GBM classifier          │
│                          Walk-forward CV → Backtest → model.joblib       │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Operator Modes

### `paper` (default — always safe)
- Fully functional simulation with realistic fees and slippage
- No exchange credentials needed
- All metrics, charts, and audit trail work identically to live
- **Use for: strategy development, parameter tuning, baseline validation**

### `semi_auto_live` (human-in-the-loop live trading)
- Generates real trade candidates with full signal analysis
- Each candidate is sent to Telegram for **explicit operator approval**
- Bot waits up to `APPROVAL_TIMEOUT_SECONDS` for response
- Only after operator clicks **APPROVE** does the bot place a real order
- Rejected, expired, and unanswered candidates are logged and skipped
- All outcomes persisted to the audit trail in SQLite
- **Use for: controlled live trading with human oversight on every trade**

### `live` (autonomous — blocked by default)
- Requires `LIVE_MODE_UNLOCK=I_UNDERSTAND_THE_RISKS_OF_LIVE_TRADING`
- No approval gate — trades execute automatically
- **Not recommended. Use `semi_auto_live` instead.**

---

## Telegram Approval Workflow

When in `semi_auto_live` mode, every trade candidate triggers this flow:

```
Signal passes risk checks
    │
    ▼
Bot sends Telegram message with inline keyboard:
┌─────────────────────────────────────────┐
│  APPROVAL REQUEST                        │
│  Symbol:    BTC/USDT                    │
│  Side:      LONG                        │
│  Regime:    TREND (BULLISH)             │
│  Strategy:  TrendFollow                 │
│  Entry:     45,123.00                   │
│  Stop:      44,500.00 (-1.4%)           │
│  Target:    46,370.00 (+2.8%)           │
│  Size:      0.022 BTC ($990)            │
│  Risk:      1.0% of balance             │
│  R:R:       2.00                        │
│  Confidence: 85%                        │
│  Expires in 5 min | ID: abc123de        │
│  [APPROVE]  [REJECT]  [PAUSE BOT]       │
└─────────────────────────────────────────┘
    │
    ├─→ Operator clicks APPROVE  → real order placed on exchange
    ├─→ Operator clicks REJECT   → signal skipped, logged to DB
    ├─→ Operator clicks PAUSE    → bot paused, signal rejected
    └─→ Timeout expires          → auto-rejected, logged as EXPIRED
```

### Telegram operator commands

| Command | Effect |
|---------|--------|
| `/status` | Balance, P&L, drawdown, positions, kill switch state |
| `/positions` | List open positions |
| `/pending` | Show pending approvals |
| `/pause` | Pause all new trade entry |
| `/resume` | Resume trading |
| `/flatten` | Close all positions |

---

## Risk Guardrails

Every trade candidate passes through 13 checks before approval or execution:

| # | Check | Setting |
|---|-------|---------|
| 1 | Kill switch active | Auto (N exec errors) |
| 2 | Trading paused | Operator command |
| 3 | Signal actionable | Always enforced |
| 4 | Max drawdown | `MAX_DRAWDOWN_PCT` |
| 5 | Daily loss limit | `DAILY_LOSS_LIMIT_PCT` |
| 6 | Loss streak cooldown | `MAX_CONSECUTIVE_LOSSES` + `LOSS_STREAK_COOLDOWN_HOURS` |
| 7 | Max open positions | `MAX_OPEN_POSITIONS` |
| 8 | Stop-loss required | Always enforced |
| 9 | Stale signal | `SIGNAL_MAX_AGE_SECONDS` |
| 10 | Minimum confidence | `MIN_SIGNAL_CONFIDENCE` |
| 11 | Minimum R:R ratio | Hardcoded 1.5 minimum |
| 12 | Max symbol exposure | `MAX_SYMBOL_EXPOSURE_PCT` |
| 13 | Max portfolio exposure | `MAX_PORTFOLIO_EXPOSURE_PCT` |

Every rejection is persisted with the **exact check name and reason**.
Kill switch activates automatically after `KILL_SWITCH_ON_ERRORS` consecutive execution errors.

---

## Setup

```bash
git clone <repo>
cd adaptive-trading-bot
pip install -e ".[dev]"

cp .env.example .env
# Edit .env — review TRADING_MODE and Telegram settings

python -m app.main                 # one-shot paper run
streamlit run dashboard/app.py     # operator dashboard
```

---

## CLI Reference

```bash
python -m app.main                          # one-shot paper run
python -m app.main --loop                   # run forever
python -m app.main --loop --iterations 24   # 24 cycles then exit
python -m app.main --symbols BTC/USDT       # override symbols
python -m app.main --mode semi_auto_live    # override mode
python -m app.main --synthetic              # offline synthetic data
python -m app.main --backtest               # synthetic + print metrics
python -m app.main --status                 # print status and exit
python -m app.main --log-level DEBUG        # verbose logging
```

---

## Paper Mode Workflow

1. Set `TRADING_MODE=paper` (default)
2. Optionally set Telegram vars for alerts
3. `python -m app.main --loop`
4. `streamlit run dashboard/app.py`
5. Monitor regime, signals, P&L, drawdown, win rate
6. Target: ≥30 days, Sharpe > 0.5, drawdown < configured limit
7. Tune parameters, re-run, repeat

---

## Semi-Auto Live Workflow

**Prerequisites:** paper baseline with positive results, testnet API keys, Telegram configured.

```bash
# 1. Configure .env
TRADING_MODE=semi_auto_live
EXCHANGE_SANDBOX=true
API_KEY=<testnet_key>
API_SECRET=<testnet_secret>
TELEGRAM_BOT_TOKEN=<token>
TELEGRAM_CHAT_ID=<chat_id>

# 2. Run
python -m app.main --loop

# 3. Watch startup check output for any failures
# 4. Wait for first trade candidate → approve/reject via Telegram
# 5. After 10+ sandbox trades with correct fills:
#    - Switch to real API keys
#    - Optionally set EXCHANGE_SANDBOX=false
#    - Start with MAX_RISK_PER_TRADE=0.005
```

---

## Dashboard

```bash
streamlit run dashboard/app.py
# http://localhost:8501
```

| Page | Contents |
|------|----------|
| Status | Mode badge, 6 safety checks, pending approvals, open positions, heartbeat, errors |
| Signals & Approvals | Signal log, rejection reasons chart, approval outcome chart |
| Trades | Trade log, cumulative P&L curve |
| Performance | Sharpe, profit factor, drawdown curve, daily P&L bars, win rate, exposure |
| Market | Regime per symbol, regime confidence history |
| Config | Read-only config, live deployment checklist |

Dashboard is **read-only**. All control actions go through Telegram.

---

## Environment Variables Reference

| Variable | Default | Purpose |
|----------|---------|---------|
| `TRADING_MODE` | `paper` | `paper` \| `semi_auto_live` \| `live` |
| `LIVE_MODE_UNLOCK` | `` | Required to unlock autonomous live |
| `API_KEY` | `` | Exchange API key (live modes only) |
| `API_SECRET` | `` | Exchange API secret |
| `EXCHANGE_SANDBOX` | `true` | Use testnet/sandbox |
| `TELEGRAM_BOT_TOKEN` | `` | Bot token from @BotFather |
| `TELEGRAM_CHAT_ID` | `` | Your Telegram chat ID |
| `APPROVAL_TIMEOUT_SECONDS` | `300` | Approval expiry window |
| `MAX_RISK_PER_TRADE` | `0.01` | 1% risk per trade |
| `MAX_DRAWDOWN_PCT` | `0.10` | 10% drawdown halt |
| `DAILY_LOSS_LIMIT_PCT` | `0.03` | 3% daily loss pause |
| `MAX_OPEN_POSITIONS` | `3` | Max concurrent positions |
| `MAX_SYMBOL_EXPOSURE_PCT` | `0.20` | Max exposure per symbol |
| `MAX_PORTFOLIO_EXPOSURE_PCT` | `0.80` | Max total exposure |
| `MAX_CONSECUTIVE_LOSSES` | `3` | Loss streak before cooldown |
| `LOSS_STREAK_COOLDOWN_HOURS` | `4.0` | Hours to pause after streak |
| `MIN_SIGNAL_CONFIDENCE` | `0.5` | Minimum confidence to trade |
| `SIGNAL_MAX_AGE_SECONDS` | `300` | Stale signal rejection |
| `KILL_SWITCH_ON_ERRORS` | `3` | Execution errors before kill |

See `.env.example` for full annotated reference.

---

## Persistence / Audit Trail

SQLite database at `data/trading.db` with 12 tables:

| Table | Contents |
|-------|----------|
| `signals` | All signals including NONE |
| `regime_log` | Regime snapshots per symbol |
| `trades` | All positions (open + closed) |
| `fills` | Individual fill records |
| `bot_runs` | Per-symbol cycle snapshots |
| `approvals` | Approval requests and outcomes |
| `operator_actions` | Pause/resume/flatten/etc. |
| `mode_changes` | Mode transition history |
| `risk_rejections` | Detailed rejection log with check names |
| `errors` | Errors and kill-switch events |
| `session_summaries` | Per-iteration session summaries |

---

## Safety Model

The system is designed so that unsafe actions are **hard to do accidentally**:

1. `paper` is the default — no credentials needed
2. `semi_auto_live` requires Telegram approval for **every single trade**
3. `live` requires an explicit unlock phrase in addition to credentials
4. Startup checks validate all conditions and downgrade mode on failure
5. Kill switch halts the bot on repeated execution errors
6. Loss streak cooldown prevents revenge trading
7. Stale signal rejection prevents acting on outdated information
8. Symbol and portfolio exposure caps prevent over-concentration
9. Every rejection has a named check and reason in the audit trail
10. Dashboard is read-only — no accidental actions from the browser

---

## Remaining Blockers for Safe Unattended Real-Money Deployment

| Blocker | Impact |
|---------|--------|
| **Real-time exit monitoring** | Exits checked at candle close, not real-time — can miss intraday stops |
| **Partial fill handling** | Assumed 100% fill — partial fills may leave incorrect position state |
| **Position reconciliation on startup** | No sync with exchange — positions opened externally are not tracked |
| **Atomic bracket orders** | Stop and TP placed separately — gap risk if bot crashes mid-order |
| **Network reconnect loop** | Bot restart loses in-memory state; manual restart required |
| **Slippage limit for market orders** | No max-slippage guard — can fill far from signal price |

For low-frequency strategies with `semi_auto_live`, human oversight mitigates most of these. For fully unattended deployment, all items above need to be resolved.

---

## Historical-Data Research & ML Pipeline

The `research/` package provides an offline research path. It operates entirely
on historical data and is fully separate from the live/paper trading engine.
The live engine is never modified by the research pipeline.

### How it works

```
1. Collect   ccxt public OHLCV → Parquet files in data/research/ohlcv/
2. Features  OHLCV → 30+ indicators → feat_* columns + label_binary
3. Split     Time-aware 60/20/20 + embargo gap (no look-ahead leakage)
4. Train     GradientBoostingClassifier → predict P(signal profitable)
5. Validate  Walk-forward CV → realistic out-of-sample AUC estimate
6. Backtest  Replay test-set with fees (0.1%) + slippage (0.05%)
7. Deploy    model.joblib → ML_SCORER_ENABLED=true → live no-trade gate
```

### Quick start

```bash
# Install ML dependencies
pip install -e ".[research]"

# 1. Collect 365 days of hourly data for BTC
python -m research.run_research collect --symbol BTC/USDT --timeframe 1h --days 365

# 2. Train a signal-quality classifier with walk-forward validation
python -m research.run_research train --symbol BTC/USDT --timeframe 1h --walk-forward

# 3. Run an out-of-sample backtest (test split only, default)
python -m research.run_research backtest --symbol BTC/USDT --timeframe 1h

# 4. Run the same backtest with the ML filter applied
python -m research.run_research backtest --symbol BTC/USDT --timeframe 1h --ml-filter

# 5. Show all stored data and trained models
python -m research.run_research status
```

### Collect multiple symbols

```bash
python -m research.run_research collect \
    --symbols BTC/USDT,ETH/USDT,SOL/USDT \
    --timeframe 1h --days 180
```

### Enabling the ML gate in paper/live trading

Once you have a trained model and are satisfied with walk-forward AUC ≥ 0.55:

```ini
# .env
ML_SCORER_ENABLED=true
```

The model is loaded once per symbol at startup. It acts as a **confidence
adjuster / no-trade gate** — if `P(signal profitable) < threshold` (default 0.55),
the signal direction is set to NONE before reaching the risk manager.

**The ML gate never generates signals — it only suppresses weak ones.**
All 13 risk checks still run on passing signals.

### Feature groups (research/features.py)

| Group | Examples |
|-------|---------|
| Regime | ADX, ATR ratio, BB width, EMA gap % |
| Momentum | Returns at 1/3/5/10/20 bars, RSI, EMA slope |
| Volatility | Realised vol (5/10/20), ATR/price ratio, vol-of-vol |
| Mean-reversion | BB z-score, distance from MA20/MA50, Hurst proxy |
| Volume | Volume ratio vs 20-bar MA, OBV trend |

### Explicit ML limitations

- **No future-return guarantees.** Walk-forward AUC > 0.55 is a weak signal, not an edge.
- **Distribution shift.** Models trained on one market regime degrade when regimes change.
- **Overfitting.** GBM overfits on histories shorter than ~3,000 bars. Prefer walk-forward scores.
- **Not a trading system.** The ML component only adjusts confidence; position sizing, stops, and TP targets remain rule-based.
- **Backtest ≠ live.** Backtest results always look better than live due to hindsight bias in parameter selection.

---

## Paper Baseline Reset (2026-03-23)

The paper baseline was reset to a clean state with `INITIAL_BALANCE=500 USD`.

Prior 72-hour run (2026-03-20 → 2026-03-23) is safely archived at:

```
data/archives/baseline_2026-03-20_to_2026-03-23/
  trading.db      — full SQLite history (54 trades, 1300 signals)
  status.json     — final status
  bot.log.gz      — compressed log
  ARCHIVE_INFO.md — stats summary
```

See `data/BASELINE_RESET.md` for full reset documentation.

---

## Running Tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## File Structure

```
adaptive-trading-bot/
├── app/
│   ├── config.py           # Pydantic settings from env vars (+ ML_SCORER_ENABLED)
│   ├── types.py            # Core types: Signal, Position, ApprovalRequest…
│   ├── db.py               # SQLite persistence (12 tables)
│   ├── risk.py             # Risk manager (13 checks, kill switch, loss streak)
│   ├── exchange_adapter.py # Public market data + private execution layer
│   ├── approval.py         # Telegram approval workflow with inline keyboards
│   ├── execution.py        # Paper / SemiAutoLive / Live engines
│   ├── control.py          # Control: pause/resume/flatten/status
│   ├── startup.py          # Startup safety checks and mode validation
│   ├── main.py             # Orchestrator + CLI entry point
│   ├── market_regime.py    # Regime detector
│   ├── ml_scorer.py        # Optional ML signal gate (hybrid mode)
│   ├── strategies.py       # EMA crossover + BB strategies + ML hook
│   └── data.py             # OHLCV fetcher with synthetic fallback
├── research/               # Offline research & ML pipeline
│   ├── data_collector.py   # Fetch & store historical OHLCV (ccxt + Parquet)
│   ├── features.py         # Feature engineering (30+ indicators)
│   ├── splits.py           # Time-aware splits + walk-forward CV
│   ├── trainer.py          # GBM training pipeline + walk-forward validation
│   ├── backtester.py       # Historical backtest with fees/slippage
│   └── run_research.py     # CLI: collect / train / backtest / status
├── dashboard/
│   └── app.py              # Streamlit operator dashboard (6 pages)
├── tests/
│   ├── test_regime.py
│   ├── test_strategies.py
│   └── test_risk.py
├── data/                   # Auto-created at runtime
│   ├── trading.db          # Live trading DB (fresh baseline 2026-03-23)
│   ├── bot.log
│   ├── status.json
│   ├── BASELINE_RESET.md   # Documents the 2026-03-23 reset
│   ├── archives/           # Prior run snapshots (never deleted)
│   │   └── baseline_2026-03-20_to_2026-03-23/
│   └── research/           # Research pipeline outputs
│       ├── ohlcv/          # Historical OHLCV Parquet files
│       └── models/         # Trained .joblib models
├── .env.example            # Annotated config template
├── .streamlit/config.toml  # Dark theme
└── pyproject.toml
```
