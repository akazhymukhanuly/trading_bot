"""
app/startup.py — Startup Safety Checks (v0.5.0)

Validates all critical systems before the bot begins trading.

Checks:
  1. Config integrity (required fields, range validation)
  2. Mode consistency (live requirements, unlock key)
  3. Database availability (writable, schema OK)
  4. Exchange public connectivity (for market data)
  5. Exchange private connectivity (for live/semi_auto modes)
  6. Telegram connectivity (for semi_auto_live approvals)
  7. Credentials presence (when mode requires them)
  8. Dangerous settings detection

Outcome:
  - SAFE: all critical checks pass, proceed with configured mode
  - DEGRADED: non-critical failures, downgrade mode and proceed
  - UNSAFE: critical failures, refuse to start or force paper mode
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from app.config import Config
from app.types import TradingMode

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Check result type
# ---------------------------------------------------------------------------

@dataclass
class StartupCheck:
    name: str
    passed: bool
    message: str
    severity: str = "critical"   # critical | warning | info
    remediation: str = ""

    @property
    def is_blocking(self) -> bool:
        """Critical failed checks block live/semi_auto modes."""
        return not self.passed and self.severity == "critical"


@dataclass
class StartupResult:
    checks: list[StartupCheck] = field(default_factory=list)
    safe_to_start: bool = True
    effective_mode: Optional[TradingMode] = None
    downgraded: bool = False
    downgrade_reason: str = ""
    startup_time: datetime = field(default_factory=datetime.utcnow)

    def add(self, check: StartupCheck) -> None:
        self.checks.append(check)
        if not check.passed and check.severity == "critical":
            self.safe_to_start = False

    def summary(self) -> str:
        passed = sum(1 for c in self.checks if c.passed)
        total = len(self.checks)
        mode = self.effective_mode.value if self.effective_mode else "?"
        status = "OK" if self.safe_to_start else "FAILED"
        lines = [
            f"Startup checks: {passed}/{total} passed | Status: {status} | Mode: {mode.upper()}",
        ]
        if self.downgraded:
            lines.append(f"  ⚠ Mode downgraded to PAPER: {self.downgrade_reason}")
        for c in self.checks:
            icon = "✓" if c.passed else ("✗" if c.severity == "critical" else "!")
            lines.append(f"  [{icon}] {c.name}: {c.message}")
        return "\n".join(lines)

    def blocking_failures(self) -> list[StartupCheck]:
        return [c for c in self.checks if c.is_blocking]


# ---------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------

class StartupSafetyChecker:
    """
    Runs all startup checks and determines effective trading mode.
    """

    def run(self, config: Config) -> StartupResult:
        """
        Run all checks. Returns StartupResult.
        If critical checks fail for the configured mode, mode is downgraded to PAPER.
        Paper mode is never downgraded — it's always safe.
        """
        result = StartupResult(effective_mode=config.trading_mode)

        # Always run these
        result.add(self._check_config_integrity(config))
        result.add(self._check_dangerous_settings(config))
        result.add(self._check_db_availability(config))
        result.add(self._check_public_exchange(config))

        # Mode-dependent checks
        if config.is_semi_auto_live() or config.is_live():
            result.add(self._check_credentials_presence(config))
            result.add(self._check_private_exchange(config))

        if config.is_semi_auto_live():
            result.add(self._check_telegram(config))
            result.add(self._check_approval_config(config))

        if config.is_live():
            result.add(self._check_live_unlock(config))

        # Log all checks
        logger.info("=== STARTUP CHECKS ===")
        for check in result.checks:
            icon = "✓" if check.passed else ("✗" if check.severity == "critical" else "!")
            logger.info("[%s] %s: %s", icon, check.name, check.message)

        # Decide effective mode
        if config.is_paper():
            result.safe_to_start = True
            result.effective_mode = TradingMode.PAPER
        else:
            blocking = result.blocking_failures()
            if blocking:
                # Downgrade to paper
                failed_names = ", ".join(c.name for c in blocking)
                result.downgraded = True
                result.downgrade_reason = f"Critical checks failed: {failed_names}"
                result.effective_mode = TradingMode.PAPER
                result.safe_to_start = True
                logger.error(
                    "⚠ STARTUP DOWNGRADE: Configured mode=%s but critical checks failed. "
                    "Falling back to PAPER. Failed: %s",
                    config.trading_mode.value, failed_names,
                )
            else:
                result.safe_to_start = True
                result.effective_mode = config.trading_mode

        return result

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_config_integrity(self, config: Config) -> StartupCheck:
        """Validate config fields are sane."""
        issues = []
        if config.max_risk_per_trade > 0.03:
            issues.append(f"max_risk_per_trade={config.max_risk_per_trade*100:.1f}% is high (>3%)")
        if config.max_drawdown_pct > 0.30:
            issues.append(f"max_drawdown_pct={config.max_drawdown_pct*100:.0f}% is very high (>30%)")
        if not config.symbol_list:
            issues.append("No symbols configured")
        if config.candle_limit < 50:
            issues.append(f"candle_limit={config.candle_limit} is very low (min 50)")

        if issues:
            return StartupCheck(
                name="Config integrity",
                passed=False,
                message="; ".join(issues),
                severity="warning",
                remediation="Review and adjust .env settings",
            )
        return StartupCheck(
            name="Config integrity",
            passed=True,
            message=f"OK | symbols={len(config.symbol_list)} | mode={config.trading_mode.value}",
            severity="info",
        )

    def _check_dangerous_settings(self, config: Config) -> StartupCheck:
        """Flag settings that could cause outsized losses."""
        dangers = []
        if config.max_risk_per_trade >= 0.05:
            dangers.append(f"max_risk_per_trade={config.max_risk_per_trade*100:.0f}% >= 5%")
        if config.max_open_positions > 10:
            dangers.append(f"max_open_positions={config.max_open_positions} > 10")
        if config.max_portfolio_exposure_pct > 0.95:
            dangers.append(f"max_portfolio_exposure={config.max_portfolio_exposure_pct*100:.0f}% > 95%")

        if dangers:
            return StartupCheck(
                name="Dangerous settings",
                passed=False,
                message="Potentially risky settings detected: " + "; ".join(dangers),
                severity="warning",
                remediation="Consider reducing risk parameters",
            )
        return StartupCheck(
            name="Dangerous settings",
            passed=True,
            message="Risk parameters within safe bounds",
            severity="info",
        )

    def _check_db_availability(self, config: Config) -> StartupCheck:
        """Verify SQLite DB is accessible."""
        try:
            from app.db import Database
            db = Database(config.db_path)
            ok = db.health_check()
            if ok:
                return StartupCheck(
                    name="Database",
                    passed=True,
                    message=f"SQLite OK: {config.db_path}",
                    severity="info",
                )
            return StartupCheck(
                name="Database",
                passed=False,
                message=f"DB health check failed: {config.db_path}",
                severity="critical",
                remediation="Check file permissions and disk space",
            )
        except Exception as exc:
            return StartupCheck(
                name="Database",
                passed=False,
                message=f"DB unavailable: {exc}",
                severity="critical",
                remediation="Ensure data/ directory is writable",
            )

    def _check_public_exchange(self, config: Config) -> StartupCheck:
        """Check if public market data is reachable."""
        if not config.use_real_data:
            return StartupCheck(
                name="Exchange (public)",
                passed=True,
                message="Synthetic data mode — exchange not needed",
                severity="info",
            )
        try:
            from app.exchange_adapter import PublicMarketDataAdapter
            adapter = PublicMarketDataAdapter(config)
            ok, msg = adapter.test_connectivity()
            return StartupCheck(
                name="Exchange (public)",
                passed=ok,
                message=msg,
                severity="warning" if not ok else "info",
                remediation="Check network connectivity. Bot will use synthetic data as fallback.",
            )
        except Exception as exc:
            return StartupCheck(
                name="Exchange (public)",
                passed=False,
                message=f"Public connectivity check failed: {exc}",
                severity="warning",
                remediation="Network issue — synthetic fallback will be used",
            )

    def _check_credentials_presence(self, config: Config) -> StartupCheck:
        """Check that API credentials are set for live modes."""
        if config.has_exchange_credentials():
            return StartupCheck(
                name="Exchange credentials",
                passed=True,
                message=f"API_KEY and API_SECRET set (key starts: {config.api_key[:4]}***)",
                severity="info",
            )
        return StartupCheck(
            name="Exchange credentials",
            passed=False,
            message="API_KEY or API_SECRET missing",
            severity="critical",
            remediation=(
                "Set API_KEY and API_SECRET in .env. "
                "For sandbox testing, use your testnet API keys."
            ),
        )

    def _check_private_exchange(self, config: Config) -> StartupCheck:
        """Check private exchange connectivity (requires credentials)."""
        if not config.has_exchange_credentials():
            return StartupCheck(
                name="Exchange (private)",
                passed=False,
                message="Skipped — no credentials",
                severity="critical",
            )
        try:
            from app.exchange_adapter import CcxtPrivateAdapter
            adapter = CcxtPrivateAdapter(config)
            ok, msg = adapter.test_connectivity()
            sandbox_label = " [SANDBOX]" if config.exchange_sandbox else " [LIVE]"
            return StartupCheck(
                name=f"Exchange (private){sandbox_label}",
                passed=ok,
                message=msg,
                severity="critical" if not ok else "info",
                remediation="Check API credentials and IP whitelist on exchange",
            )
        except Exception as exc:
            return StartupCheck(
                name="Exchange (private)",
                passed=False,
                message=f"Private connectivity failed: {exc}",
                severity="critical",
                remediation="Verify API_KEY, API_SECRET, and exchange permissions",
            )

    def _check_telegram(self, config: Config) -> StartupCheck:
        """Check Telegram bot connectivity."""
        if not config.has_telegram():
            return StartupCheck(
                name="Telegram",
                passed=False,
                message="TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set",
                severity="critical",
                remediation=(
                    "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID. "
                    "Telegram is required for semi_auto_live approvals."
                ),
            )
        try:
            from app.approval import ApprovalManager
            mgr = ApprovalManager(config)
            ok, msg = mgr.test_connectivity()
            return StartupCheck(
                name="Telegram",
                passed=ok,
                message=msg,
                severity="critical" if not ok else "info",
                remediation="Check TELEGRAM_BOT_TOKEN validity",
            )
        except Exception as exc:
            return StartupCheck(
                name="Telegram",
                passed=False,
                message=f"Telegram check failed: {exc}",
                severity="critical",
            )

    def _check_approval_config(self, config: Config) -> StartupCheck:
        """Validate approval workflow settings."""
        issues = []
        if config.approval_timeout_seconds < 60:
            issues.append(f"approval_timeout={config.approval_timeout_seconds:.0f}s is very short")
        if config.signal_max_age_seconds > config.approval_timeout_seconds:
            issues.append(
                f"signal_max_age ({config.signal_max_age_seconds:.0f}s) > "
                f"approval_timeout ({config.approval_timeout_seconds:.0f}s) — "
                "signals may expire before approval window closes"
            )
        if issues:
            return StartupCheck(
                name="Approval config",
                passed=False,
                message="; ".join(issues),
                severity="warning",
            )
        return StartupCheck(
            name="Approval config",
            passed=True,
            message=(
                f"Timeout={config.approval_timeout_seconds:.0f}s | "
                f"Signal max age={config.signal_max_age_seconds:.0f}s"
            ),
            severity="info",
        )

    def _check_live_unlock(self, config: Config) -> StartupCheck:
        """Verify live mode unlock key is set correctly."""
        if config.is_live_unlocked():
            return StartupCheck(
                name="Live mode unlock",
                passed=True,
                message="LIVE_MODE_UNLOCK confirmed — autonomous execution ENABLED",
                severity="info",
            )
        return StartupCheck(
            name="Live mode unlock",
            passed=False,
            message=(
                "LIVE_MODE_UNLOCK not set or incorrect. "
                "Autonomous real-money trading is blocked."
            ),
            severity="critical",
            remediation=(
                "Set LIVE_MODE_UNLOCK=I_UNDERSTAND_THE_RISKS_OF_LIVE_TRADING. "
                "Consider using semi_auto_live instead — it requires human approval per trade."
            ),
        )


def run_startup_checks(config: Config) -> StartupResult:
    """
    Convenience function: run all startup checks and return result.
    Logs a summary regardless of outcome.
    """
    checker = StartupSafetyChecker()
    result = checker.run(config)

    logger.info("=== STARTUP RESULT ===")
    logger.info(result.summary())

    if not result.safe_to_start:
        logger.critical("STARTUP ABORTED — critical safety checks failed")
    elif result.downgraded:
        logger.warning(
            "STARTUP: mode downgraded to PAPER. Reason: %s", result.downgrade_reason
        )
    else:
        logger.info("STARTUP OK | effective_mode=%s", result.effective_mode.value if result.effective_mode else "?")

    return result
