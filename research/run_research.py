"""
research/run_research.py — CLI entry point for the research pipeline

Commands:
    collect     — Fetch and store historical OHLCV data
    features    — Build feature DataFrame from stored OHLCV
    train       — Train ML signal-quality classifier
    backtest    — Run historical backtest (rule-based or ML-filtered)
    status      — Show available datasets and trained models

Usage examples:
    # Collect 365 days of hourly BTC data
    python -m research.run_research collect --symbol BTC/USDT --timeframe 1h --days 365

    # Collect multiple symbols
    python -m research.run_research collect --symbols BTC/USDT,ETH/USDT,SOL/USDT --timeframe 1h --days 180

    # Build features and run backtest
    python -m research.run_research backtest --symbol BTC/USDT --timeframe 1h

    # Train ML model with walk-forward validation
    python -m research.run_research train --symbol BTC/USDT --timeframe 1h --walk-forward

    # Run ML-filtered backtest (requires trained model)
    python -m research.run_research backtest --symbol BTC/USDT --timeframe 1h --ml-filter

    # Show all stored data and models
    python -m research.run_research status
"""

from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for noisy in ("urllib3", "ccxt", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_collect(args: argparse.Namespace) -> None:
    from research.data_collector import collect_ohlcv

    symbols = []
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    elif args.symbol:
        symbols = [args.symbol]
    else:
        symbols = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]

    exchange = getattr(args, "exchange", "bybit")
    timeframe = args.timeframe
    days = args.days

    for sym in symbols:
        print(f"\n{'━'*60}")
        print(f"Collecting {sym} {timeframe} ({days} days) from {exchange}")
        print(f"{'━'*60}")
        try:
            df = collect_ohlcv(sym, timeframe=timeframe, days=days, exchange_id=exchange)
            print(f"  ✓ {len(df)} bars stored")
            if len(df) > 0:
                print(f"  Date range: {df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')}")
        except Exception as exc:
            print(f"  ✗ Error: {exc}")
            logger.exception("collect failed for %s", sym)


def cmd_features(args: argparse.Namespace) -> None:
    from research.data_collector import load_ohlcv
    from research.features import build_features, get_feature_names

    symbol = args.symbol
    timeframe = args.timeframe
    exchange = getattr(args, "exchange", "bybit")

    print(f"\nBuilding features for {symbol} {timeframe}")
    df = load_ohlcv(symbol, timeframe=timeframe, exchange_id=exchange)
    if df is None:
        print(f"No data found. Run: python -m research.run_research collect --symbol {symbol} --timeframe {timeframe}")
        sys.exit(1)

    feat_df = build_features(df)
    feat_names = get_feature_names(feat_df)
    print(f"  Bars after feature engineering: {len(feat_df)}")
    print(f"  Features computed: {len(feat_names)}")
    print(f"  Feature names: {feat_names[:10]}{'...' if len(feat_names) > 10 else ''}")
    print(f"  Label positive rate: {feat_df['label_binary'].mean():.2f}")
    print(f"\n  Missing values per feature:")
    for col in feat_names[:5]:
        na = feat_df[col].isna().sum()
        if na > 0:
            print(f"    {col}: {na} NaN")


def cmd_train(args: argparse.Namespace) -> None:
    from research.data_collector import load_ohlcv
    from research.features import build_features
    from research.trainer import train

    symbol = args.symbol
    timeframe = args.timeframe
    exchange = getattr(args, "exchange", "bybit")
    horizon = getattr(args, "horizon", 5)
    walk_forward = getattr(args, "walk_forward", False)

    print(f"\n{'━'*60}")
    print(f"Training ML model: {symbol} {timeframe}")
    print(f"{'━'*60}")

    df = load_ohlcv(symbol, timeframe=timeframe, exchange_id=exchange)
    if df is None:
        print(f"No data. Run collect first.")
        sys.exit(1)

    print(f"  Loaded {len(df)} bars ({df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')})")
    feat_df = build_features(df, label_horizon=horizon)
    print(f"  Features built: {len(feat_df)} rows, {len([c for c in feat_df.columns if c.startswith('feat_')])} features")

    try:
        result = train(
            feat_df,
            symbol=symbol,
            timeframe=timeframe,
            label_horizon=horizon,
            run_walk_forward=walk_forward,
        )
        print(f"\n{result.summary()}")
    except ImportError as e:
        print(f"\n✗ {e}")
        print("Install ML dependencies: pip install scikit-learn")
        sys.exit(1)
    except ValueError as e:
        print(f"\n✗ Training failed: {e}")
        sys.exit(1)


def cmd_backtest(args: argparse.Namespace) -> None:
    from research.data_collector import load_ohlcv
    from research.features import build_features
    from research.backtester import run_backtest
    from research.splits import train_val_test_split

    symbol = args.symbol
    timeframe = args.timeframe
    exchange = getattr(args, "exchange", "bybit")
    ml_filter = getattr(args, "ml_filter", False)
    out_of_sample = getattr(args, "out_of_sample", True)
    initial_balance = getattr(args, "balance", 500.0)

    print(f"\n{'━'*60}")
    print(f"Backtest: {symbol} {timeframe}" + (" [ML-filtered]" if ml_filter else " [rule-based]"))
    print(f"{'━'*60}")

    df = load_ohlcv(symbol, timeframe=timeframe, exchange_id=exchange)
    if df is None:
        print(f"No data. Run: python -m research.run_research collect --symbol {symbol}")
        sys.exit(1)

    feat_df = build_features(df)
    print(f"  Feature rows: {len(feat_df)}")

    # Use test split for honest out-of-sample evaluation
    if out_of_sample and len(feat_df) >= 300:
        split = train_val_test_split(feat_df, embargo_bars=10)
        eval_df = split.test
        print(f"  Evaluating on TEST split only: {len(eval_df)} bars "
              f"({split.test_from} → {split.test_to})")
        print(f"  ⚠ For full-data backtest pass --in-sample")
    else:
        eval_df = feat_df
        print(f"  Evaluating on full dataset (in-sample — optimistic!)")

    ml_model = None
    if ml_filter:
        from research.trainer import load_model
        ml_model = load_model(symbol, timeframe)
        if ml_model is None:
            print(f"  No trained model found for {symbol} {timeframe}. Train first.")
            print(f"  Run: python -m research.run_research train --symbol {symbol} --timeframe {timeframe}")
            sys.exit(1)
        print(f"  ML model loaded: threshold={ml_model[2]:.2f}")

    result = run_backtest(
        eval_df,
        symbol=symbol,
        timeframe=timeframe,
        initial_balance=initial_balance,
        ml_model=ml_model,
    )
    print(f"\n{result.summary()}")

    if result.trades:
        print(f"\n  Last 5 trades:")
        for t in result.trades[-5:]:
            pnl_str = f"+${t.pnl:.4f}" if t.pnl > 0 else f"-${abs(t.pnl):.4f}"
            print(f"    {t.entry_ts[:10]} {t.direction:5} → {t.exit_ts[:10]}  {pnl_str}  [{t.close_reason}]")


def cmd_status(args: argparse.Namespace) -> None:
    from research.data_collector import available_datasets
    from research.trainer import list_models

    datasets = available_datasets()
    models = list_models()

    print(f"\n{'━'*60}")
    print("Research Pipeline Status")
    print(f"{'━'*60}")

    print(f"\nStored OHLCV datasets ({len(datasets)}):")
    if datasets:
        for d in datasets:
            print(f"  {d['exchange']:10} {d['symbol']:15} {d['timeframe']:5} "
                  f"{d['rows']:>6} bars  {d['from']} → {d['to']}")
    else:
        print("  (none — run 'collect' first)")

    print(f"\nTrained ML models ({len(models)}):")
    if models:
        for m in models:
            sym = m.get("symbol", "?")
            tf = m.get("timeframe", "?")
            auc = m.get("val_roc_auc", "?")
            wf = m.get("walk_forward_mean_auc")
            wf_str = f" | WF-AUC={wf:.3f}" if wf else ""
            print(f"  {sym:15} {tf:5}  val_ROC-AUC={auc}{wf_str}")
    else:
        print("  (none — run 'train' first)")

    print(f"\n{'━'*60}")
    print("Workflow:")
    print("  1. python -m research.run_research collect --symbol BTC/USDT --timeframe 1h --days 365")
    print("  2. python -m research.run_research train   --symbol BTC/USDT --timeframe 1h --walk-forward")
    print("  3. python -m research.run_research backtest --symbol BTC/USDT --timeframe 1h --ml-filter")
    print("  4. Copy model to data/research/models/ and enable ML_SCORER_ENABLED=true in .env")
    print(f"{'━'*60}")


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m research.run_research",
        description="Adaptive Trading Bot — Research & ML Pipeline",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logging")
    sub = parser.add_subparsers(dest="command")

    # collect
    p_collect = sub.add_parser("collect", help="Fetch historical OHLCV data")
    p_collect.add_argument("--symbol", default=None, help="Single symbol, e.g. BTC/USDT")
    p_collect.add_argument("--symbols", default=None, help="Comma-separated symbols")
    p_collect.add_argument("--timeframe", default="1h", help="Candle timeframe (default: 1h)")
    p_collect.add_argument("--days", type=int, default=365, help="Days of history (default: 365)")
    p_collect.add_argument("--exchange", default="bybit", help="ccxt exchange id (default: bybit)")

    # features
    p_feat = sub.add_parser("features", help="Inspect feature engineering output")
    p_feat.add_argument("--symbol", required=True)
    p_feat.add_argument("--timeframe", default="1h")
    p_feat.add_argument("--exchange", default="bybit")

    # train
    p_train = sub.add_parser("train", help="Train ML signal-quality classifier")
    p_train.add_argument("--symbol", required=True)
    p_train.add_argument("--timeframe", default="1h")
    p_train.add_argument("--exchange", default="bybit")
    p_train.add_argument("--horizon", type=int, default=5, help="Label horizon in bars (default: 5)")
    p_train.add_argument("--walk-forward", action="store_true", help="Run walk-forward CV")

    # backtest
    p_bt = sub.add_parser("backtest", help="Run historical backtest")
    p_bt.add_argument("--symbol", required=True)
    p_bt.add_argument("--timeframe", default="1h")
    p_bt.add_argument("--exchange", default="bybit")
    p_bt.add_argument("--ml-filter", action="store_true", help="Apply ML gate to signals")
    p_bt.add_argument("--in-sample", action="store_true",
                      help="Use full dataset (default: test split only)")
    p_bt.add_argument("--balance", type=float, default=500.0, help="Initial balance (default: 500)")

    # status
    sub.add_parser("status", help="Show stored data and trained models")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _setup_logging(getattr(args, "verbose", False))

    if args.command == "collect":
        cmd_collect(args)
    elif args.command == "features":
        cmd_features(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "backtest":
        # map --in-sample flag to out_of_sample=False
        args.out_of_sample = not getattr(args, "in_sample", False)
        cmd_backtest(args)
    elif args.command == "status":
        cmd_status(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
