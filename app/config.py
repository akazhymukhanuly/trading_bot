"""
app/config.py — System Configuration (v0.5.0)

All parameters read from environment variables or .env file.

Quick start:
    cp .env.example .env
    # Edit .env to your needs
    python -m app.main
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.types import TradingMode


class Config(BaseSettings):
    """
    Main application config.
    All fields can be overridden via environment variables.
    TRADING_MODE=paper is the safe default — change with care.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Operator mode
    # ------------------------------------------------------------------
    trading_mode: TradingMode = Field(
        default=TradingMode.PAPER,
        description=(
            "paper = simulation (safe default) | "
            "semi_auto_live = real candidates, human approval required | "
            "live = autonomous real-money (blocked by default)"
        ),
    )

    # Required env var to unlock LIVE autonomous execution.
    # This must be set intentionally — not something that happens by accident.
    live_mode_unlock: str = Field(
        default="",
        description=(
            "Set to 'I_UNDERSTAND_THE_RISKS_OF_LIVE_TRADING' to allow autonomous "
            "live execution. Leave empty to block live mode."
        ),
    )

    # ------------------------------------------------------------------
    # Market
    # ------------------------------------------------------------------
    symbols: str = Field(
        default="BTC/USDT,ETH/USDT,SOL/USDT",
        description="Comma-separated trading symbols",
    )
    timeframe: str = Field(default="1h", description="Candle timeframe (1m, 5m, 1h, 1d...)")
    exchange: str = Field(default="binance", description="Exchange id (ccxt)")

    # ------------------------------------------------------------------
    # Exchange API credentials (live / semi_auto_live only)
    # NEVER hardcode these. Read from env vars only.
    # ------------------------------------------------------------------
    api_key: str = Field(default="", description="Exchange API key (leave empty for paper)")
    api_secret: str = Field(default="", description="Exchange API secret")
    api_passphrase: str = Field(
        default="",
        description="API passphrase (required by some exchanges like OKX, Kucoin)",
    )
    exchange_sandbox: bool = Field(
        default=True,
        description=(
            "Use exchange sandbox/testnet when available. "
            "Strongly recommended for semi_auto_live testing before real money."
        ),
    )

    # ------------------------------------------------------------------
    # Risk management
    # ------------------------------------------------------------------
    initial_balance: float = Field(default=10_000.0, description="Starting balance (USDT)")
    max_risk_per_trade: float = Field(
        default=0.01,
        ge=0.001,
        le=1.0,
        description="Max risk per trade as fraction of balance (0.01 = 1%)",
    )
    max_drawdown_pct: float = Field(
        default=0.10,
        ge=0.01,
        le=0.50,
        description="Max drawdown — halt trading if exceeded (0.10 = 10%)",
    )
    daily_loss_limit_pct: float = Field(
        default=0.03,
        ge=0.005,
        le=0.20,
        description="Daily loss limit (0.03 = 3%)",
    )
    max_open_positions: int = Field(default=3, ge=1, le=20)

    # Enhanced risk guardrails (v0.5.0)
    max_symbol_exposure_pct: float = Field(
        default=0.50,
        ge=0.01,
        le=500.0,
        description="Max notional exposure per symbol as fraction of balance (0.50 = 50%). "
                    "Note: on leveraged exchanges (Bybit etc.) ATR-sized positions have notional "
                    "2-5x balance — set to 3.0+ to allow normal operation with small balances.",
    )
    max_portfolio_exposure_pct: float = Field(
        default=0.80,
        ge=0.05,
        le=500.0,
        description="Max total notional exposure across all positions as fraction of balance (0.80 = 80%)",
    )
    max_consecutive_losses: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Trigger loss-streak cooldown after this many consecutive losses",
    )
    loss_streak_cooldown_hours: float = Field(
        default=4.0,
        ge=0.0,
        le=72.0,
        description="Hours to pause trading after max_consecutive_losses",
    )
    min_signal_confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum signal confidence to consider for trading (0.5 = 50%)",
    )
    signal_max_age_seconds: float = Field(
        default=300.0,
        ge=10.0,
        description="Reject signals older than this many seconds (stale signal guard)",
    )
    kill_switch_on_errors: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Trigger kill switch after this many consecutive execution errors",
    )

    # ------------------------------------------------------------------
    # Futures / leverage
    # ------------------------------------------------------------------
    leverage: int = Field(
        default=1,
        ge=1,
        le=20,
        description="Leverage for futures trading (1 = no leverage / spot)",
    )

    # ------------------------------------------------------------------
    # Regime detection
    # ------------------------------------------------------------------
    adx_trend_threshold: float = Field(default=25.0, description="ADX threshold for trend")
    atr_volatility_multiplier: float = Field(
        default=2.5, description="ATR expansion ratio for HIGH_VOL regime"
    )
    regime_lookback: int = Field(default=50, description="Min candles for regime detection")
    bb_width_threshold: float = Field(
        default=0.05, description="BB Width below this triggers RANGE regime"
    )
    atr_period: int = Field(default=14, ge=2, le=100, description="ATR/ADX period")

    # ------------------------------------------------------------------
    # Strategy parameters
    # ------------------------------------------------------------------
    ema_fast_period: int = Field(default=9)
    ema_slow_period: int = Field(default=21)
    bb_period: int = Field(default=20)
    bb_std: float = Field(default=2.0)

    # ------------------------------------------------------------------
    # Paper mode: fees & slippage
    # ------------------------------------------------------------------
    paper_fee_pct: float = Field(
        default=0.001, ge=0.0, le=0.02,
        description="Taker commission per side in paper mode (0.001 = 0.1%)",
    )
    paper_slippage_pct: float = Field(
        default=0.0005, ge=0.0, le=0.01,
        description="Entry slippage in paper mode (0.0005 = 0.05%)",
    )
    paper_exit_slippage_pct: float = Field(
        default=0.0002, ge=0.0, le=0.01,
        description="Exit slippage — stop/TP fills slightly worse (0.0002 = 0.02%)",
    )

    # ------------------------------------------------------------------
    # Approval workflow (semi_auto_live mode)
    # ------------------------------------------------------------------
    approval_timeout_seconds: float = Field(
        default=300.0,
        ge=30.0,
        le=3600.0,
        description="Seconds to wait for operator approval before auto-rejecting",
    )
    approval_poll_interval_seconds: float = Field(
        default=5.0,
        ge=1.0,
        le=60.0,
        description="How often to poll Telegram for approval callbacks",
    )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    db_path: str = Field(default="data/trading.db", description="SQLite database path")

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------
    use_real_data: bool = Field(
        default=True,
        description="Fetch real OHLCV via ccxt public endpoint. False = synthetic offline.",
    )
    candle_limit: int = Field(default=200, ge=50, le=1000, description="Candles per fetch")
    loop_interval_seconds: int = Field(
        default=3600, ge=60, description="Seconds between bot iterations in loop mode"
    )

    # ------------------------------------------------------------------
    # Options trading (Bybit USDC Options)
    # ------------------------------------------------------------------
    options_enabled: bool = Field(
        default=False,
        description="Enable crypto options trading on Bybit",
    )
    options_underlying: str = Field(
        default="BTC,ETH",
        description="Comma-separated underlyings to trade options on",
    )
    options_min_dte: int = Field(
        default=1, ge=0, le=60,
        description="Min days to expiry for option contracts (0 = same-day allowed)",
    )
    options_max_dte: int = Field(
        default=7, ge=1, le=180,
        description="Max days to expiry for option contracts",
    )
    options_otm_pct: float = Field(
        default=0.02, ge=0.0, le=0.20,
        description="OTM percentage for strike selection (0.02 = 2% OTM)",
    )
    options_sizes: str = Field(
        default="BTC:0.01,ETH:0.1",
        description="Option contract sizes per underlying (asset:size)",
    )
    options_max_positions: int = Field(
        default=2, ge=1, le=10,
        description="Max simultaneous open option positions",
    )
    options_cooldown_hours: float = Field(
        default=4.0, ge=0.0, le=72.0,
        description="Hours between option trades per underlying",
    )
    options_min_usdc: float = Field(
        default=1.0, ge=0.1,
        description="Minimum USDC balance required to buy an option",
    )
    options_max_premium_pct: float = Field(
        default=0.05,
        ge=0.001,
        le=0.50,
        description=(
            "Max fraction of USDC balance to spend on a single option premium. "
            "0.05 = 5% of balance. Conservative for small accounts. "
            "If balance × max_premium_pct < Bybit minimum ($5), options are blocked "
            "and a clear balance-too-low alert is sent instead of a misleading filled alert."
        ),
    )
    options_signal_timeframe: str = Field(
        default="1h",
        description="Candle timeframe for options signal detection (e.g. 5m, 15m, 1h). "
                    "Shorter = more frequent signals but noisier.",
    )
    options_signal_limit: int = Field(
        default=100, ge=30, le=500,
        description="Number of candles to fetch for options signal detection.",
    )

    @property
    def options_size(self) -> dict[str, float]:
        result = {}
        for item in self.options_sizes.split(","):
            parts = item.strip().split(":")
            if len(parts) == 2:
                result[parts[0].strip().upper()] = float(parts[1].strip())
        return result

    # ------------------------------------------------------------------
    # ML scorer (hybrid mode — optional)
    # ------------------------------------------------------------------
    ml_scorer_enabled: bool = Field(
        default=False,
        description=(
            "Enable ML signal filter (hybrid mode). "
            "Requires a trained model in data/research/models/<symbol>_<tf>.joblib. "
            "Train with: python -m research.run_research train --symbol BTC/USDT --timeframe 1h"
        ),
    )

    # ------------------------------------------------------------------
    # Telegram
    # ------------------------------------------------------------------
    telegram_enabled: bool = Field(
        default=False,
        description=(
            "Enable Telegram integration. "
            "Auto-enabled when TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set."
        ),
    )
    telegram_bot_token: str = Field(default="", description="Telegram bot token from @BotFather")
    telegram_chat_id: str = Field(default="", description="Telegram chat/channel ID")

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    log_file: Path = Field(default=Path("data/bot.log"))

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @field_validator("trading_mode", mode="before")
    @classmethod
    def parse_trading_mode(cls, v: str | TradingMode) -> TradingMode:
        if isinstance(v, TradingMode):
            return v
        try:
            return TradingMode(str(v).lower())
        except ValueError:
            valid = [m.value for m in TradingMode]
            raise ValueError(f"Invalid trading_mode '{v}'. Must be one of: {valid}")

    @model_validator(mode="after")
    def _auto_enable_telegram(self) -> "Config":
        """Auto-enable Telegram when token + chat_id are provided."""
        if self.telegram_bot_token and self.telegram_chat_id:
            self.telegram_enabled = True
        return self

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def symbol_list(self) -> list[str]:
        return [s.strip() for s in self.symbols.split(",") if s.strip()]

    def is_paper(self) -> bool:
        return self.trading_mode == TradingMode.PAPER

    def is_semi_auto_live(self) -> bool:
        return self.trading_mode == TradingMode.SEMI_AUTO_LIVE

    def is_live(self) -> bool:
        return self.trading_mode == TradingMode.LIVE

    def is_live_unlocked(self) -> bool:
        """Returns True only if the operator has explicitly unlocked live mode."""
        return (
            self.trading_mode == TradingMode.LIVE
            and self.live_mode_unlock == "I_UNDERSTAND_THE_RISKS_OF_LIVE_TRADING"
        )

    def requires_exchange_credentials(self) -> bool:
        """True for any mode that may place real orders."""
        return self.trading_mode in (TradingMode.SEMI_AUTO_LIVE, TradingMode.LIVE)

    def has_exchange_credentials(self) -> bool:
        return bool(self.api_key and self.api_secret)

    def has_telegram(self) -> bool:
        return bool(self.telegram_enabled and self.telegram_bot_token and self.telegram_chat_id)

    def validate_live_config(self) -> list[str]:
        """
        Validate configuration for live/semi_auto_live mode.
        Returns list of error strings (empty = OK).
        """
        errors: list[str] = []
        if self.requires_exchange_credentials():
            if not self.api_key:
                errors.append("API_KEY is required for live/semi_auto_live mode")
            if not self.api_secret:
                errors.append("API_SECRET is required for live/semi_auto_live mode")
        if self.is_semi_auto_live() and not self.has_telegram():
            errors.append(
                "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are required for semi_auto_live mode "
                "(approvals are sent via Telegram)"
            )
        if self.is_live() and not self.is_live_unlocked():
            errors.append(
                "LIVE mode requires LIVE_MODE_UNLOCK='I_UNDERSTAND_THE_RISKS_OF_LIVE_TRADING'. "
                "This mode places autonomous real orders. Use semi_auto_live instead."
            )
        return errors

    def summary(self) -> str:
        mode_labels = {
            TradingMode.PAPER: "PAPER (simulation)",
            TradingMode.SEMI_AUTO_LIVE: "SEMI_AUTO_LIVE (approval required)",
            TradingMode.LIVE: "LIVE (autonomous — REAL MONEY)",
        }
        mode_str = mode_labels.get(self.trading_mode, self.trading_mode.value)
        symbols_str = ", ".join(self.symbol_list)
        sandbox_str = " [SANDBOX]" if self.exchange_sandbox else ""
        return (
            f"Config | Mode: {mode_str} | Symbols: {symbols_str} | "
            f"TF: {self.timeframe} | Exchange: {self.exchange}{sandbox_str} | "
            f"Balance: ${self.initial_balance:,.0f} | "
            f"Risk/trade: {self.max_risk_per_trade*100:.1f}% | "
            f"Max DD: {self.max_drawdown_pct*100:.0f}% | "
            f"Max positions: {self.max_open_positions}"
        )


# Global singleton
_config: Optional[Config] = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config


def reset_config() -> None:
    """Reset global config (for testing)."""
    global _config
    _config = None
