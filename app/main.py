"""
app/main.py — Entry Point (v0.5.0)

Operator-grade trading bot with controlled real-money progression.

Modes:
  paper          — simulation, default, always safe
  semi_auto_live — real candidates, Telegram approval before any real order
  live           — autonomous (blocked unless explicitly unlocked)

Run:
  python -m app.main                         # one-shot, paper
  python -m app.main --loop                  # continuous loop
  python -m app.main --loop --iterations 24  # 24 cycles then exit
  python -m app.main --synthetic             # offline synthetic data
  python -m app.main --backtest              # synthetic data + metrics
  python -m app.main --status                # print status and exit
  python -m app.main --mode semi_auto_live   # override mode from CLI
  python -m app.main --log-level DEBUG       # verbose logging
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from app.config import get_config
from app.control import BotControl
from app.data import _generate_synthetic_candles, fetch_ohlcv_with_fallback
from app.db import Database
from app.execution import create_execution_engine
from app.market_regime import RegimeDetector
from app.options import run_independent_options_cycle, run_options_scan, OptionsTradeState
from app.risk import RiskCheckResult, RiskManager
from app.startup import run_startup_checks
from app.strategies import StrategySelector
from app.types import Candle, RiskRejection, TradingMode


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            RotatingFileHandler(
                log_file,
                maxBytes=10 * 1024 * 1024,
                backupCount=5,
                encoding="utf-8",
            )
        )
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )
    for noisy in ("urllib3", "asyncio", "ccxt", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TradingBot orchestrator
# ---------------------------------------------------------------------------

class TradingBot:
    """
    Orchestrates all components.

    Paper trading is always safe.
    Semi-auto live requires operator approval per trade.
    Autonomous live is blocked unless explicitly unlocked.
    """

    VERSION = "0.5.0"

    def __init__(self, mode_override: Optional[str] = None) -> None:
        self.config = get_config()

        # Apply mode override from CLI if provided
        if mode_override:
            try:
                self.config.trading_mode = TradingMode(mode_override)
                logger.info("Mode overridden via CLI: %s", mode_override)
            except ValueError:
                logger.error("Invalid mode '%s'. Using config default.", mode_override)

        # Startup safety checks
        startup = run_startup_checks(self.config)

        if not startup.safe_to_start:
            logger.critical(
                "STARTUP FAILED — critical checks failed. Aborting.\n%s",
                startup.summary(),
            )
            sys.exit(1)

        # Apply effective mode (may be downgraded to paper)
        if startup.effective_mode and startup.effective_mode != self.config.trading_mode:
            old_mode = self.config.trading_mode.value
            self.config.trading_mode = startup.effective_mode
            logger.warning(
                "Mode downgraded: %s → %s | Reason: %s",
                old_mode, self.config.trading_mode.value, startup.downgrade_reason,
            )

        # Core components
        self.db = Database(self.config.db_path)
        self.regime_detector = RegimeDetector(self.config)
        self.strategy_selector = StrategySelector(self.config)
        self.risk_manager = RiskManager(self.config)

        # Optional ML scorer (hybrid mode) — injected per-symbol on first use
        self._ml_scorers: dict[str, object] = {}  # symbol → MLScorer | NoOpScorer
        if self.config.ml_scorer_enabled:
            logger.info(
                "ML_SCORER_ENABLED=true — will load models for each symbol on first run. "
                "Train models with: python -m research.run_research train --symbol <SYM>"
            )

        # Approval and exchange adapter
        self.approval_manager = None
        self.exchange_adapter = None
        if self.config.is_semi_auto_live():
            self._setup_live_components()
        elif self.config.is_live() and self.config.has_exchange_credentials():
            self._setup_exchange_adapter()

        # Execution engine
        self.execution_engine = create_execution_engine(
            self.config,
            db=self.db,
            approval_manager=self.approval_manager,
            exchange_adapter=self.exchange_adapter,
        )

        # Control hub
        self.control = BotControl(
            config=self.config,
            db=self.db,
            risk_manager=self.risk_manager,
            engine=self.execution_engine,
        )

        # Wire control into approval manager
        if self.approval_manager:
            self.approval_manager.bot_control = self.control
            self.approval_manager.drain_old_updates()

        # Log mode change to DB
        self.db.insert_mode_change(
            from_mode="none",
            to_mode=self.config.trading_mode.value,
            reason=f"Bot startup v{self.VERSION}",
            triggered_by="startup",
        )

        self._last_regimes: dict[str, str] = {}
        self._session_trades_opened = 0
        self._session_trades_closed = 0
        self._session_errors = 0

        # Restore persistent state from DB (open positions + realized PnL)
        self._restore_state_from_db()

        logger.info("=" * 70)
        logger.info("Adaptive Trading Bot v%s", self.VERSION)
        logger.info(self.config.summary())
        tg_status = "enabled" if self.config.telegram_enabled else "disabled"
        data_src = "real (ccxt)" if self.config.use_real_data else "synthetic"
        logger.info("Symbols: %s", ", ".join(self.config.symbol_list))
        logger.info("Data: %s | Telegram: %s | DB: %s", data_src, tg_status, self.config.db_path)
        logger.info("Startup checks: %s", startup.summary().split("\n")[0])
        logger.info("=" * 70)

    def _setup_live_components(self) -> None:
        """Initialize Telegram approval manager and exchange adapter."""
        from app.approval import ApprovalManager

        self.approval_manager = ApprovalManager(self.config, db=self.db)

        if self.config.has_exchange_credentials():
            try:
                from app.exchange_adapter import create_private_adapter
                self.exchange_adapter = create_private_adapter(self.config)
                ok, msg = self.exchange_adapter.test_connectivity()
                if ok:
                    logger.info("[LiveSetup] Exchange adapter ready: %s", msg)
                else:
                    logger.warning("[LiveSetup] Exchange adapter unreachable: %s — paper fallback", msg)
                    self.exchange_adapter = None
            except Exception as exc:
                logger.error("[LiveSetup] Exchange adapter failed: %s — paper fallback", exc)
                self.exchange_adapter = None
        else:
            logger.warning(
                "[LiveSetup] No API credentials — approved trades will be PAPER simulated."
            )

        # Reconcile DB positions with exchange state (non-blocking)
        if self.exchange_adapter:
            try:
                open_pos = self.db.get_open_positions_as_objects()
                report = self.exchange_adapter.reconcile_positions(open_pos)
                if not report.get("ok") and report.get("discrepancies"):
                    for msg in report["discrepancies"]:
                        logger.warning("[LiveSetup] Reconciliation discrepancy: %s", msg)
            except Exception as exc:
                logger.warning("[LiveSetup] Reconciliation check failed: %s", exc)

    def _setup_exchange_adapter(self) -> None:
        """Initialize exchange adapter for live autonomous mode (no approval manager)."""
        try:
            from app.exchange_adapter import create_private_adapter
            self.exchange_adapter = create_private_adapter(self.config)
            ok, msg = self.exchange_adapter.test_connectivity()
            if ok:
                logger.info("[LiveSetup] Exchange adapter ready: %s", msg)
            else:
                logger.warning("[LiveSetup] Exchange adapter unreachable: %s — paper fallback", msg)
                self.exchange_adapter = None
        except Exception as exc:
            logger.error("[LiveSetup] Exchange adapter failed: %s — paper fallback", exc)
            self.exchange_adapter = None

    def _restore_state_from_db(self) -> None:
        """
        Restore in-memory state from persistent DB after a bot restart.
        Reloads open positions into the execution engine and recalculates
        RiskManager balance from realized PnL.
        """
        try:
            # Restore open positions
            open_positions = self.db.get_open_positions_as_objects()
            if open_positions:
                self.execution_engine.open_positions = open_positions
                logger.info(
                    "[Restore] Loaded %d open position(s) from DB", len(open_positions)
                )
                for pos in open_positions:
                    logger.info(
                        "[Restore]   %s %s @ %.4f | size=%.6f | stop=%.4f | mode=%s",
                        pos.direction.value.upper(), pos.symbol,
                        pos.entry_price, pos.size, pos.stop_loss, pos.mode,
                    )
            else:
                logger.info("[Restore] No open positions in DB — starting fresh")

            # Restore balance / PnL from closed trade history
            stats = self.db.get_realized_stats()
            if stats["closed_count"] > 0:
                self.risk_manager.restore_state(
                    realized_pnl=stats["total_pnl"],
                    closed_count=stats["closed_count"],
                )
            else:
                logger.info("[Restore] No closed trades in DB — balance unchanged")

        except Exception as exc:
            logger.warning("[Restore] State restoration failed: %s", exc)

    # ------------------------------------------------------------------
    # Per-symbol cycle
    # ------------------------------------------------------------------

    def _run_symbol(self, symbol: str, candles: list[Candle], data_source: str) -> dict:
        """Execute one full trading cycle for a single symbol."""
        result: dict = {
            "symbol": symbol,
            "signal": "none",
            "position": None,
            "regime": "unknown",
            "risk_approved": False,
            "balance": self.risk_manager.current_balance,
        }

        # Guard: skip if bot is killed
        if self.control.is_killed:
            logger.warning("[%s] Kill switch active — skipping cycle", symbol)
            return result

        # 1. Detect regime
        regime = self.regime_detector.detect(candles)
        logger.info(
            "[%s] Regime: %s (%s) conf=%.2f",
            symbol, regime.regime.value, regime.direction.value, regime.confidence,
        )

        # Notify regime change
        prev = self._last_regimes.get(symbol)
        if prev and prev != regime.regime.value:
            for hook in self.execution_engine.hooks:
                try:
                    hook.on_regime_change(prev, regime.regime.value)
                except Exception:
                    pass
        self._last_regimes[symbol] = regime.regime.value
        result["regime"] = regime.regime.value

        # Persist regime
        try:
            self.db.insert_regime(
                symbol=symbol,
                regime=regime.regime.value,
                direction=regime.direction.value,
                confidence=regime.confidence,
                adx=regime.adx,
                atr_ratio=regime.atr_ratio,
                bb_width=regime.bb_width,
                reason=regime.reason,
            )
        except Exception as exc:
            logger.warning("[%s] DB regime insert failed: %s", symbol, exc)

        # 2. Check exits for this symbol's open positions
        symbol_positions = [p for p in self.execution_engine.open_positions if p.symbol == symbol]
        if candles and symbol_positions:
            current_candle = candles[-1]
            all_positions = self.execution_engine.open_positions
            self.execution_engine.open_positions = symbol_positions
            closed = self.execution_engine.check_exits(current_candle)
            remaining_symbol = self.execution_engine.open_positions
            other_positions = [p for p in all_positions if p.symbol != symbol]
            self.execution_engine.open_positions = other_positions + remaining_symbol

            for pos in closed:
                self.risk_manager.record_closed_position(pos)
                self.control.record_trade_closed()
                self._session_trades_closed += 1
            result["closed_positions"] = len(closed)

        # 3. Inject ML scorer for this symbol (lazy load, once per symbol)
        if self.config.ml_scorer_enabled and symbol not in self._ml_scorers:
            from app.ml_scorer import build_scorer
            self._ml_scorers[symbol] = build_scorer(
                symbol, self.config.timeframe, enabled=True
            )
            self.strategy_selector.set_ml_scorer(self._ml_scorers[symbol])
        elif symbol in self._ml_scorers:
            self.strategy_selector.set_ml_scorer(self._ml_scorers[symbol])

        # 3. Generate signal
        signal = self.strategy_selector.generate_signal(candles, regime)
        signal.symbol = symbol
        result["signal"] = signal.direction.value

        logger.info(
            "[%s] Signal: %s via %s (conf=%.2f) — %s",
            symbol, signal.direction.value, signal.strategy_name,
            signal.confidence, signal.reason,
        )

        # Persist all actionable signals
        if signal.is_actionable():
            try:
                self.db.insert_signal(
                    symbol=symbol,
                    regime=regime.regime.value,
                    strategy_name=signal.strategy_name,
                    direction=signal.direction.value,
                    entry_price=signal.entry_price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    confidence=signal.confidence,
                    reason=signal.reason,
                )
            except Exception as exc:
                logger.warning("[%s] DB signal insert failed: %s", symbol, exc)

        # 4. Risk check
        current_price = candles[-1].close if candles else None
        risk_check = self.risk_manager.check(
            signal,
            self.execution_engine.open_positions,
            current_price=current_price,
        )
        logger.info("[%s] Risk: %s", symbol, risk_check)
        result["risk_approved"] = risk_check.approved

        # Persist risk rejections
        if not risk_check.approved and signal.is_actionable():
            try:
                rejection = RiskRejection(
                    symbol=symbol,
                    direction=signal.direction.value,
                    strategy=signal.strategy_name,
                    entry_price=signal.entry_price,
                    reason=risk_check.rejection_reason,
                    check_name=risk_check.check_name,
                )
                self.db.insert_risk_rejection(rejection)
            except Exception as exc:
                logger.warning("[%s] DB risk rejection failed: %s", symbol, exc)

        # 5. Submit order (only if approved and not paused/killed)
        # Duplicate guard: block same symbol+direction if already open
        if risk_check.approved and signal.is_actionable():
            same_symbol_same_dir = [
                p for p in self.execution_engine.open_positions
                if p.symbol == symbol and p.direction.lower() == signal.direction.value.lower()
            ]
            if same_symbol_same_dir:
                logger.info(
                    "[%s] Duplicate guard: already have %d open %s position(s) — skipping",
                    symbol, len(same_symbol_same_dir), signal.direction.value,
                )
                risk_check = RiskCheckResult(
                    approved=False,
                    rejection_reason=f"Duplicate guard: already open {signal.direction.value} for {symbol}",
                    check_name="duplicate_position",
                )

        if risk_check.approved and not self.control.is_paused:
            try:
                # Attach regime info for semi_auto_live approval message
                signal._regime = regime.regime.value

                position = self.execution_engine.submit_order(signal, risk_check, symbol)
                result["position"] = position

                if position:
                    self.control.record_trade_opened()
                    self._session_trades_opened += 1
                    # Reset error count on successful execution
                    self.risk_manager.reset_error_count()

            except Exception as exc:
                logger.error("[%s] Execution error: %s", symbol, exc)
                self._session_errors += 1
                self.control.record_error()

                # Record execution error for kill-switch tracking
                killed = self.risk_manager.record_execution_error()
                if killed:
                    self.control.kill(f"Kill switch: {self.risk_manager.consecutive_errors} consecutive errors")

                # Persist error
                try:
                    self.db.insert_error_raw(
                        source=symbol,
                        message=str(exc),
                        level="error",
                        traceback_str=traceback.format_exc(),
                    )
                except Exception:
                    pass

                # Notify via hooks
                for hook in self.execution_engine.hooks:
                    try:
                        hook.on_error(f"[{symbol}] {exc}")
                    except Exception:
                        pass

        # 5b. Options scan — если сигнал направленный, ищем опцион
        if signal.is_actionable() and self.config.options_enabled:
            try:
                underlying = symbol.split("/")[0]  # "BTC/USDT" → "BTC"
                opt_result = run_options_scan(
                    config=self.config,
                    underlying=underlying,
                    direction=signal.direction.value,
                    spot_price=signal.entry_price,
                    telegram_hook=self.execution_engine.hooks,
                )
                if opt_result.found:
                    if opt_result.order:
                        logger.info(
                            "[%s] Options: куплен %s | order_id=%s",
                            symbol, opt_result.contract.symbol if opt_result.contract else "?",
                            opt_result.order.get("id"),
                        )
                    elif opt_result.skipped_reason:
                        logger.info("[%s] Options: пропущено — %s", symbol, opt_result.skipped_reason)
                elif opt_result.error:
                    logger.warning("[%s] Options error: %s", symbol, opt_result.error)
            except Exception as exc:
                logger.warning("[%s] Options scan failed: %s", symbol, exc)

        # 6. Persist bot run snapshot
        try:
            self.db.insert_run(
                symbol=symbol,
                regime=regime.regime.value,
                direction=regime.direction.value,
                regime_confidence=regime.confidence,
                signal_direction=signal.direction.value,
                risk_approved=risk_check.approved,
                balance=self.risk_manager.current_balance,
                open_positions=len(self.execution_engine.open_positions),
                notes=risk_check.rejection_reason if not risk_check.approved else "",
            )
        except Exception as exc:
            logger.warning("[%s] DB run insert failed: %s", symbol, exc)

        result["balance"] = self.risk_manager.current_balance
        logger.info("[%s] Stats: %s", symbol, self.risk_manager.stats_summary())
        return result

    # ------------------------------------------------------------------
    # Data fetching
    # ------------------------------------------------------------------

    def _fetch_candles(self, symbol: str) -> tuple[list[Candle], str]:
        if self.config.use_real_data:
            candles, is_real = fetch_ohlcv_with_fallback(
                exchange_id=self.config.exchange,
                symbol=symbol,
                timeframe=self.config.timeframe,
                limit=self.config.candle_limit,
            )
            src = f"{self.config.exchange} (real)" if is_real else "synthetic (fallback)"
        else:
            candles = _generate_synthetic_candles(self.config.candle_limit, symbol)
            src = "synthetic (offline)"
        return candles, src

    # ------------------------------------------------------------------
    # Session summary
    # ------------------------------------------------------------------

    def _build_summary(self, elapsed_sec: float, results: list[dict]) -> str:
        rm = self.risk_manager
        n_closed = len(rm.closed_positions)
        wins = sum(1 for p in rm.closed_positions if p.pnl > 0)
        win_rate = (wins / n_closed * 100) if n_closed else 0.0
        total_pnl = rm.current_balance - rm.initial_balance
        total_fees = sum(p.fee_entry + p.fee_exit for p in rm.closed_positions)
        mode_str = self.config.trading_mode.value.upper()
        symbols_str = ", ".join(r["symbol"] for r in results)
        regimes_str = " | ".join(
            f"{r['symbol'].split('/')[0]}:{r['regime']}" for r in results
        )
        safety = rm.safety_status()
        # Per-strategy breakdown из БД (все сделки, не только текущей сессии)
        strategy_stats: dict[str, dict] = {}
        try:
            df = self.db.get_trades(status="CLOSED", limit=1000)
            if not df.empty and "strategy_name" in df.columns:
                for _, row in df.iterrows():
                    s = str(row.get("strategy_name") or "unknown")
                    pnl = float(row.get("pnl") or 0.0)
                    if s not in strategy_stats:
                        strategy_stats[s] = {"trades": 0, "wins": 0, "pnl": 0.0}
                    strategy_stats[s]["trades"] += 1
                    strategy_stats[s]["wins"] += 1 if pnl > 0 else 0
                    strategy_stats[s]["pnl"] += pnl
        except Exception:
            pass

        strategy_lines = []
        for name, st in sorted(strategy_stats.items(), key=lambda x: -x[1]["pnl"]):
            wr = st["wins"] / st["trades"] * 100 if st["trades"] else 0
            strategy_lines.append(
                f"  {name}: {st['trades']} trades | WR={wr:.0f}% | PnL={st['pnl']:+.4f} USDT"
            )

        lines = [
            f"Mode: {mode_str}",
            f"Symbols: {symbols_str}",
            f"Timeframe: {self.config.timeframe}",
            f"Regimes: {regimes_str}",
            f"Balance: ${rm.current_balance:,.2f}  (start ${rm.initial_balance:,.0f})",
            f"Total PnL: {total_pnl:+.2f} USDT ({rm.total_pnl_pct*100:+.2f}%)",
            f"Total Fees: {total_fees:.4f} USDT",
            f"Drawdown: {rm.current_drawdown_pct*100:.2f}% / limit {self.config.max_drawdown_pct*100:.0f}%",
            f"Trades closed: {n_closed}  |  Win rate: {win_rate:.0f}%",
        ]
        if strategy_lines:
            lines.append("Strategies:")
            lines.extend(strategy_lines)
        lines += [
            f"Open positions: {len(self.execution_engine.open_positions)}",
            f"Session errors: {self._session_errors}",
            f"Paused: {'yes' if rm.is_paused else 'no'} | Kill switch: {'ACTIVE' if rm.is_killed else 'off'}",
            f"Elapsed: {elapsed_sec:.1f}s",
        ]
        return "\n".join(lines)

    def _write_status_json(self, results: list[dict]) -> None:
        status = self.control.get_status()
        status["version"] = self.VERSION
        status["symbols"] = self.config.symbol_list
        status["last_update"] = datetime.utcnow().isoformat()

        path = Path("data/status.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        logger.debug("Status written to %s", path)

    # ------------------------------------------------------------------
    # Run modes
    # ------------------------------------------------------------------

    def run(self) -> list[dict]:
        """One-shot cycle across all configured symbols."""
        t0 = time.monotonic()
        results = []
        balance_start = self.risk_manager.current_balance

        for symbol in self.config.symbol_list:
            try:
                candles, data_source = self._fetch_candles(symbol)
                if len(candles) < 30:
                    logger.error("[%s] Too few candles (%d). Skipping.", symbol, len(candles))
                    continue
                logger.info(
                    "[%s] Running cycle on %d candles [%s]", symbol, len(candles), data_source
                )
                result = self._run_symbol(symbol, candles, data_source)
                results.append(result)
            except Exception as exc:
                logger.error("[%s] Cycle error: %s", symbol, exc)
                self._session_errors += 1
                self.control.record_error()
                try:
                    self.db.insert_error_raw(
                        source=symbol, message=str(exc), level="error",
                        traceback_str=traceback.format_exc(),
                    )
                except Exception:
                    pass
                for hook in self.execution_engine.hooks:
                    try:
                        hook.on_error(f"[{symbol}] {exc}")
                    except Exception:
                        pass

        # Independent options cycle (runs after spot cycle)
        if self.config.options_enabled:
            try:
                opt_results = run_independent_options_cycle(self.config)
                for r in opt_results:
                    state = r.trade_state
                    if state == OptionsTradeState.ORDER_ACCEPTED:
                        logger.warning(
                            "[Options] ORDER ACCEPTED | %s | order_id=%s",
                            r.contract.symbol if r.contract else "?",
                            r.order.get("id") if r.order else "?",
                        )
                    elif state == OptionsTradeState.ORDER_ERROR:
                        logger.error(
                            "[Options] ORDER FAILED | %s | reason=%s",
                            r.contract.symbol if r.contract else "?",
                            r.exchange_rejection_reason or r.error,
                        )
                    elif state == OptionsTradeState.ORDER_REJECTED:
                        logger.error(
                            "[Options] ORDER REJECTED | %s | reason=%s",
                            r.contract.symbol if r.contract else "?",
                            r.exchange_rejection_reason,
                        )
                    elif state == OptionsTradeState.BALANCE_TOO_LOW:
                        logger.warning("[Options] BALANCE TOO LOW | %s", r.skipped_reason)
                    elif state == OptionsTradeState.PAPER_MODE:
                        logger.info(
                            "[Options] Signal found [PAPER - no execution] | %s | %s",
                            r.signal.underlying if r.signal else "?",
                            r.signal.option_type.upper() if r.signal else "?",
                        )
                    elif state == OptionsTradeState.NO_CONTRACT:
                        logger.warning("[Options] No contract: %s", r.skipped_reason)
                    elif r.error:
                        logger.warning("[Options] Error: %s", r.error)
                    elif r.skipped_reason:
                        logger.debug("[Options] Skipped: %s", r.skipped_reason)
            except Exception as exc:
                logger.warning("[Options] Cycle failed: %s", exc)

        elapsed = time.monotonic() - t0
        self.control.record_iteration()

        if results:
            summary_text = self._build_summary(elapsed, results)
            logger.info("\n=== SESSION SUMMARY ===\n%s\n=======================", summary_text)
            self.execution_engine.notify_summary(summary_text)

            try:
                balance_end = self.risk_manager.current_balance
                self.db.insert_session_summary(
                    mode=self.config.trading_mode.value,
                    symbols=",".join(self.config.symbol_list),
                    duration_sec=elapsed,
                    balance_start=balance_start,
                    balance_end=balance_end,
                    trades_opened=self._session_trades_opened,
                    trades_closed=self._session_trades_closed,
                    net_pnl=balance_end - balance_start,
                    errors_count=self._session_errors,
                    summary_text=summary_text,
                )
            except Exception as exc:
                logger.warning("Session summary DB write failed: %s", exc)

            try:
                self._write_status_json(results)
            except Exception as exc:
                logger.warning("Status JSON write failed: %s", exc)

        return results

    def run_loop(self, max_iterations: int = 0) -> None:
        """Continuous loop: fetch → run all symbols → sleep → repeat."""
        iteration = 0
        while True:
            iteration += 1
            logger.info(
                "\n--- Loop iteration %d | %s | mode=%s ---",
                iteration,
                datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
                self.config.trading_mode.value,
            )

            if self.control.is_killed:
                logger.critical("Kill switch active — stopping loop")
                break

            try:
                self.run()
            except KeyboardInterrupt:
                logger.info("Interrupted by user.")
                break
            except Exception as exc:
                logger.error("Loop-level error: %s", exc)
                try:
                    self.db.insert_error_raw(
                        source="main_loop", message=str(exc), level="error",
                        traceback_str=traceback.format_exc(),
                    )
                except Exception:
                    pass

            if max_iterations and iteration >= max_iterations:
                logger.info("Reached max iterations (%d). Stopping.", max_iterations)
                break

            # Skip sleep in synthetic/offline mode so --loop --iterations N finishes promptly
            if self.config.use_real_data:
                logger.info("Sleeping %ds until next cycle…", self.config.loop_interval_seconds)
                try:
                    time.sleep(self.config.loop_interval_seconds)
                except KeyboardInterrupt:
                    logger.info("Interrupted by user.")
                    break
            else:
                logger.info("Synthetic mode — skipping inter-cycle sleep.")

        logger.info("Bot loop finished after %d iteration(s).", iteration)

    def print_status(self) -> None:
        """Print current bot status to stdout."""
        status = self.control.get_status()
        checks = self.control.mode_safety_checks()
        print(f"\n=== BOT STATUS v{self.VERSION} ===")
        print(f"Mode:        {status['mode'].upper()}")
        print(f"Balance:     ${status['balance']:,.2f}")
        print(f"PnL:         {status['pnl_pct']:+.2f}%")
        print(f"Drawdown:    {status['drawdown_pct']:.1f}%")
        print(f"Open pos:    {status['open_positions']}")
        print(f"Paused:      {status['is_paused']}")
        print(f"Kill switch: {status['is_killed']}")
        print(f"Uptime:      {status['uptime_str']}")
        print("\n--- Safety Checks ---")
        for c in checks:
            icon = "✓" if c["passed"] else ("✗" if c["severity"] == "critical" else "!")
            print(f"  [{icon}] {c['name']}: {c['message']}")
        print("========================\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="trading-bot",
        description=f"Adaptive Trading Bot v0.5.0 — paper trading by default",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m app.main                          # one-shot paper run
  python -m app.main --loop                   # run forever
  python -m app.main --loop --iterations 10   # 10 cycles then exit
  python -m app.main --symbols BTC/USDT       # override symbols
  python -m app.main --synthetic              # offline synthetic data
  python -m app.main --backtest               # synthetic + metrics
  python -m app.main --status                 # print status and exit
  python -m app.main --mode semi_auto_live    # override mode
  python -m app.main --log-level DEBUG        # verbose logging
        """,
    )
    parser.add_argument("--loop", action="store_true",
                        help="Run continuously (loop mode). Default: single-shot.")
    parser.add_argument("--iterations", type=int, default=0, metavar="N",
                        help="Max loop iterations (0=unlimited). Requires --loop.")
    parser.add_argument("--symbols", type=str, default=None, metavar="SYMS",
                        help="Comma-separated symbols, e.g. BTC/USDT,ETH/USDT.")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic offline data.")
    parser.add_argument("--log-level", type=str, default=None, metavar="LEVEL",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--backtest", action="store_true",
                        help="Synthetic data + print portfolio metrics.")
    parser.add_argument("--status", action="store_true",
                        help="Print current bot status and exit.")
    parser.add_argument("--mode", type=str, default=None, metavar="MODE",
                        choices=["paper", "semi_auto_live", "live"],
                        help="Override TRADING_MODE from env (paper|semi_auto_live|live).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = get_config()

    # CLI overrides (before logging setup)
    if args.symbols:
        config.symbols = args.symbols
    if args.synthetic or args.backtest:
        config.use_real_data = False

    log_level = args.log_level or config.log_level
    setup_logging(log_level, str(config.log_file))

    bot = TradingBot(mode_override=args.mode)

    if args.status:
        bot.print_status()
        return

    if args.backtest:
        logger.info("=== BACKTEST MODE (synthetic data) ===")
        bot.run()
        metrics = bot.db.get_portfolio_metrics(initial_balance=config.initial_balance)
        print("\n=== BACKTEST METRICS ===")
        total_trades = metrics.get("total_closed_trades", 0)
        if total_trades == 0:
            print("  NOTE: No closed trades in this run.")
            print("  Possible reasons: no signal fired, risk check rejected, or position still open.")
            print("  Check the session summary above for regime/signal details.")
            print()
        for k, v in metrics.items():
            if v is None:
                print(f"  {k}: N/A (requires at least one closed trade)")
            elif isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")
        print("========================\n")
        return

    if args.loop:
        bot.run_loop(max_iterations=args.iterations)
    else:
        bot.run()


if __name__ == "__main__":
    main()
