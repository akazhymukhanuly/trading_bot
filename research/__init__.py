"""
research/ — Offline historical-data research & ML pipeline

Modules:
    data_collector  — Fetch and store historical OHLCV data via ccxt
    features        — Feature engineering (regime, momentum, volatility, mean-reversion)
    splits          — Time-aware train/val/test splits + walk-forward CV
    trainer         — Offline ML training (GradientBoosting classifier)
    backtester      — Backtest rule-based + ML-filtered strategies with fees/slippage
    run_research    — CLI entry point

Limitations (explicit):
    - ML model predicts *relative* signal quality from historical patterns.
      It does NOT have edge-of-prediction or future-return guarantees.
    - Walk-forward validation reduces look-ahead bias but does not eliminate it.
    - Backtest results overfit to historical regimes; live performance will differ.
    - Model is a soft gate / confidence adjuster — final risk checks still apply.
    - ccxt public OHLCV data is used; quality and availability vary by exchange.
"""
