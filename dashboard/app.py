"""
dashboard/app.py — Operator Dashboard (v0.5.0)

Dark, practical monitoring UI for the adaptive trading bot.
Read-only — all operator actions go through Telegram.

Pages:
  Status    — mode, safety checks, pending approvals, open positions, events
  Signals   — signal log, risk rejections, approval history
  Trades    — trade history, fills, P&L
  Performance — P&L curve, drawdown, win rate, exposure by symbol
  Market    — regime map per symbol, indicator history
  Config    — read-only config and safety parameters

Run:
  streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Trading Bot Operator Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

DB_PATH = Path("data/trading.db")
STATUS_PATH = Path("data/status.json")

REGIME_COLORS = {
    "trend": "#00cc88",
    "range": "#4488ff",
    "high_vol": "#ff4455",
    "no_trade": "#888888",
}

MODE_COLORS = {
    "paper": "#4488ff",
    "semi_auto_live": "#ffaa00",
    "live": "#ff4444",
}


def get_conn():
    if not DB_PATH.exists():
        return None
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def query(sql: str, params=None) -> pd.DataFrame:
    conn = get_conn()
    if conn is None:
        return pd.DataFrame()
    try:
        return pd.read_sql_query(sql, conn, params=params or [])
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


def load_status() -> dict:
    if STATUS_PATH.exists():
        try:
            return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def time_ago(ts_str) -> str:
    if not ts_str:
        return "never"
    try:
        dt = datetime.fromisoformat(str(ts_str).replace("Z", ""))
        delta = (datetime.utcnow() - dt).total_seconds()
        if delta < 60:
            return f"{delta:.0f}s ago"
        if delta < 3600:
            return f"{delta/60:.0f}m ago"
        return f"{delta/3600:.1f}h ago"
    except Exception:
        return str(ts_str)


def safe_metric(label: str, value, delta=None, **kwargs):
    """Wrapper to avoid NaN/None metric crashes."""
    try:
        if value is None or (isinstance(value, float) and str(value) == "nan"):
            st.metric(label, "N/A", **kwargs)
        elif delta is not None:
            st.metric(label, value, delta=delta, **kwargs)
        else:
            st.metric(label, value, **kwargs)
    except Exception:
        st.metric(label, "?")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("🤖 Trading Bot")

status = load_status()
mode = status.get("mode", "paper")
mode_color = MODE_COLORS.get(mode, "#888")
mode_label = {
    "paper": "PAPER",
    "semi_auto_live": "SEMI-AUTO LIVE",
    "live": "⚠ LIVE",
}.get(mode, mode.upper())

st.sidebar.markdown(
    f"<div style='background:{mode_color};color:white;padding:8px 12px;"
    f"border-radius:6px;font-weight:bold;text-align:center;font-size:16px'>"
    f"{mode_label}</div>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("")

last_update = status.get("last_update") or status.get("timestamp")
st.sidebar.caption(f"Last update: {time_ago(last_update)}")

balance = float(status.get("balance", 0) or 0)
pnl_pct = float(status.get("pnl_pct", 0) or 0)
pnl_sign = "+" if pnl_pct >= 0 else ""

st.sidebar.metric("Balance", f"${balance:,.2f}", f"{pnl_sign}{pnl_pct:.2f}%")
st.sidebar.metric("Open positions", int(status.get("open_positions", 0) or 0))
st.sidebar.metric("Drawdown", f"{float(status.get('drawdown_pct', 0) or 0):.1f}%")

safety = status.get("safety", {})
if safety.get("kill_switch_active"):
    st.sidebar.error("⛔ KILL SWITCH ACTIVE")
if safety.get("is_paused"):
    st.sidebar.warning("⏸ TRADING PAUSED")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["Status", "Signals & Approvals", "Trades", "Performance", "Market", "Config"],
)

auto_refresh = st.sidebar.checkbox("Auto-refresh (60s)", value=False)
if st.sidebar.button("Refresh now"):
    st.rerun()

st.sidebar.divider()
st.sidebar.caption("Read-only. Use Telegram for operator actions.")
st.sidebar.caption("v0.5.0")


# ===========================================================================
# Page: Status
# ===========================================================================

if page == "Status":
    st.title("📊 Bot Status")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Mode", mode_label)
    with col2:
        st.metric("Balance", f"${balance:,.2f}", f"{pnl_sign}{pnl_pct:.2f}%")
    with col3:
        st.metric("Open Positions", int(status.get("open_positions", 0) or 0))
    with col4:
        dd = float(status.get("drawdown_pct", 0) or 0)
        st.metric("Drawdown", f"{dd:.1f}%")

    st.divider()

    # Safety panel
    st.subheader("🔒 Safety Status")
    dd_limit = safety.get("drawdown_limit_pct", 10)
    dl_limit = safety.get("daily_loss_limit_pct", 3)
    ks_thresh = safety.get("kill_switch_threshold", 3)

    checks_display = [
        ("Kill switch", not safety.get("kill_switch_active", False),
         safety.get("kill_switch_reason", "Not active") if safety.get("kill_switch_active") else "Not active"),
        ("Trading active", not safety.get("is_paused", False),
         safety.get("pause_reason", "Active") if safety.get("is_paused") else "Active"),
        ("Drawdown OK", safety.get("drawdown_ok", True),
         f"{safety.get('drawdown_pct', 0):.1f}% / {dd_limit:.0f}% limit"),
        ("Daily loss OK", safety.get("daily_loss_ok", True),
         f"{safety.get('daily_loss_pct', 0):.1f}% / {dl_limit:.0f}% limit"),
        ("Loss streak", not safety.get("in_loss_streak_cooldown", False),
         f"{safety.get('consecutive_losses', 0)} / {safety.get('max_consecutive_losses', 3)} losses"),
        ("Exec errors", int(safety.get("consecutive_errors", 0)) < int(ks_thresh),
         f"{safety.get('consecutive_errors', 0)} / {ks_thresh} threshold"),
    ]

    cols = st.columns(3)
    for i, (name, ok, msg) in enumerate(checks_display):
        with cols[i % 3]:
            color = "#22cc66" if ok else "#ff4444"
            icon = "✅" if ok else "❌"
            st.markdown(
                f"<div style='border:1px solid {color};border-radius:6px;"
                f"padding:8px 10px;margin:4px 0'>"
                f"<b>{icon} {name}</b><br><small style='color:#aaa'>{msg}</small></div>",
                unsafe_allow_html=True,
            )

    st.divider()

    # Pending approvals
    st.subheader("⏳ Pending Approvals")
    pending_df = query(
        "SELECT * FROM approvals WHERE status='pending' ORDER BY created_at DESC LIMIT 20"
    )
    if pending_df.empty:
        st.info("No pending approvals — use Telegram to approve/reject trade candidates")
    else:
        st.warning(f"⚡ {len(pending_df)} approval(s) awaiting operator action via Telegram")
        show_cols = [c for c in ["symbol", "direction", "entry_price", "stop_loss",
                                  "take_profit", "size", "risk_pct", "rr_ratio",
                                  "confidence", "created_at"] if c in pending_df.columns]
        st.dataframe(pending_df[show_cols], use_container_width=True)

    st.divider()

    # Open positions
    st.subheader("📋 Open Positions")
    open_df = query("SELECT * FROM trades WHERE status='OPEN' ORDER BY opened_at DESC")
    if open_df.empty:
        st.info("No open positions")
    else:
        show = [c for c in ["symbol", "direction", "entry_price", "stop_loss", "take_profit",
                             "size", "strategy_name", "mode", "opened_at"] if c in open_df.columns]
        st.dataframe(open_df[show], use_container_width=True)

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("💓 Bot Heartbeat")
        if status:
            rows = [
                ("Version", status.get("version", "?")),
                ("Mode", mode),
                ("Startup", status.get("startup_time", "?")),
                ("Last run", time_ago(status.get("last_run_time"))),
                ("Iterations", status.get("total_iterations", 0)),
                ("Uptime", status.get("uptime_str", "?")),
                ("Symbols", ", ".join(status.get("symbols", []))),
            ]
            for k, v in rows:
                st.markdown(f"**{k}:** `{v}`")
        else:
            st.warning("No status.json found — is the bot running?")

    with col_b:
        st.subheader("⚡ Recent Events / Errors")
        events_df = query(
            "SELECT ts, level, source, message FROM errors ORDER BY ts DESC LIMIT 15"
        )
        if events_df.empty:
            st.success("No errors logged — all clear")
        else:
            for _, row in events_df.iterrows():
                lvl = str(row.get("level", "error"))
                icon = "🔴" if lvl in ("error", "kill_switch") else "🟡"
                msg = str(row.get("message", ""))[:120]
                st.markdown(
                    f"{icon} `{str(row.get('ts',''))[:19]}` **[{lvl.upper()}]** "
                    f"`{row.get('source','')}`: {msg}"
                )

    st.divider()
    st.subheader("🔄 Recent Bot Runs")
    runs_df = query(
        "SELECT ts, symbol, regime, direction, signal_direction, risk_approved, "
        "balance, open_positions FROM bot_runs ORDER BY ts DESC LIMIT 24"
    )
    if not runs_df.empty:
        if "risk_approved" in runs_df.columns:
            runs_df["risk_approved"] = runs_df["risk_approved"].map({1: "✓", 0: "✗", "1": "✓", "0": "✗"})
        st.dataframe(runs_df, use_container_width=True)
    else:
        st.info("No bot runs yet")


# ===========================================================================
# Page: Signals & Approvals
# ===========================================================================

elif page == "Signals & Approvals":
    st.title("📡 Signals & Approvals")

    tab1, tab2, tab3 = st.tabs(["Recent Signals", "Risk Rejections", "Approval History"])

    with tab1:
        sig_df = query("SELECT * FROM signals ORDER BY ts DESC LIMIT 100")
        if sig_df.empty:
            st.info("No signals recorded yet")
        else:
            if "direction" in sig_df.columns:
                dirs = ["all"] + list(sig_df["direction"].unique())
                sel_d = st.selectbox("Direction", dirs)
                if sel_d != "all":
                    sig_df = sig_df[sig_df["direction"] == sel_d]
            st.dataframe(sig_df, use_container_width=True)

    with tab2:
        rej_df = query("SELECT * FROM risk_rejections ORDER BY ts DESC LIMIT 200")
        if rej_df.empty:
            st.info("No risk rejections yet")
        else:
            if "check_name" in rej_df.columns:
                cc = rej_df["check_name"].value_counts().reset_index()
                cc.columns = ["check", "count"]
                fig = px.bar(cc, x="check", y="count", title="Rejection Reasons",
                             color_discrete_sequence=["#ff4455"])
                fig.update_layout(plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                                  font_color="white", xaxis_title="")
                st.plotly_chart(fig, use_container_width=True)
            st.dataframe(rej_df, use_container_width=True)

    with tab3:
        appr_df = query("SELECT * FROM approvals ORDER BY created_at DESC LIMIT 100")
        if appr_df.empty:
            st.info("No approvals recorded yet")
        else:
            if "status" in appr_df.columns:
                sc = appr_df["status"].value_counts().reset_index()
                sc.columns = ["status", "count"]
                fig = px.pie(sc, values="count", names="status", title="Approval Outcomes",
                             color="status",
                             color_discrete_map={"approved": "#00cc88", "rejected": "#ff4455",
                                                 "expired": "#ffaa00", "pending": "#4488ff"})
                fig.update_layout(paper_bgcolor="#16213e", font_color="white")
                st.plotly_chart(fig, use_container_width=True)
            st.dataframe(appr_df, use_container_width=True)


# ===========================================================================
# Page: Trades
# ===========================================================================

elif page == "Trades":
    st.title("💼 Trade History")

    col1, col2, col3 = st.columns(3)
    with col1:
        sym_df = query("SELECT DISTINCT symbol FROM trades ORDER BY symbol")
        sym_opts = ["All"] + (list(sym_df["symbol"]) if not sym_df.empty else [])
        sel_sym = st.selectbox("Symbol", sym_opts)
    with col2:
        sel_status = st.selectbox("Status", ["All", "CLOSED", "OPEN"])
    with col3:
        trade_lim = st.number_input("Show last N", min_value=10, max_value=1000, value=100)

    where_parts, params = [], []
    if sel_sym != "All":
        where_parts.append("symbol = ?")
        params.append(sel_sym)
    if sel_status != "All":
        where_parts.append("status = ?")
        params.append(sel_status)
    where = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
    params.append(int(trade_lim))

    trades_df = query(f"SELECT * FROM trades {where} ORDER BY opened_at DESC LIMIT ?", params)

    if not trades_df.empty:
        closed = trades_df[trades_df.get("status", pd.Series()) == "CLOSED"] if "status" in trades_df.columns else pd.DataFrame()
        total_pnl = float(closed["pnl"].sum()) if not closed.empty and "pnl" in closed.columns else 0.0
        wins = int((closed["pnl"] > 0).sum()) if not closed.empty and "pnl" in closed.columns else 0
        n_closed = len(closed)
        win_rate = wins / n_closed * 100 if n_closed > 0 else 0.0
        total_fees = float((closed["fee_entry"] + closed["fee_exit"]).sum()) if not closed.empty and "fee_entry" in closed.columns else 0.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Closed Trades", n_closed)
        c2.metric("Total PnL", f"${total_pnl:+.2f}")
        c3.metric("Win Rate", f"{win_rate:.1f}%")
        c4.metric("Total Fees", f"${total_fees:.2f}")
        c5.metric("Open Trades", int((trades_df["status"] == "OPEN").sum()) if "status" in trades_df.columns else 0)

        if not closed.empty and "closed_at" in closed.columns and "pnl" in closed.columns:
            cs = closed.dropna(subset=["closed_at"]).sort_values("closed_at")
            cs["cum_pnl"] = cs["pnl"].cumsum()
            fig = go.Figure()
            c = "#00cc88" if total_pnl >= 0 else "#ff4444"
            fig.add_trace(go.Scatter(
                x=cs["closed_at"], y=cs["cum_pnl"],
                mode="lines+markers", name="Cum P&L",
                line={"color": c, "width": 2},
                fill="tozeroy", fillcolor=c.replace(")", ",0.12)").replace("rgb", "rgba") if "rgb" in c else f"rgba(0,204,136,0.12)" if c == "#00cc88" else "rgba(255,68,68,0.12)",
            ))
            fig.add_hline(y=0, line_dash="dash", line_color="#555")
            fig.update_layout(
                title="Cumulative P&L",
                plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                font_color="white", xaxis_title="", yaxis_title="P&L (USDT)",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(trades_df, use_container_width=True)
    else:
        st.info("No trades recorded yet. Run the bot in paper mode to start.")


# ===========================================================================
# Page: Performance
# ===========================================================================

elif page == "Performance":
    st.title("📈 Performance Analytics")

    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from app.db import Database
        from app.config import get_config
        cfg = get_config()
        db = Database(cfg.db_path)
        metrics = db.get_portfolio_metrics(cfg.initial_balance)
        init_bal = cfg.initial_balance
    except Exception:
        metrics = {}
        init_bal = float(status.get("initial_balance", 10000) or 10000)

    col1, col2, col3, col4 = st.columns(4)
    sharpe = metrics.get("sharpe_ratio")
    pf = metrics.get("profit_factor")
    max_dd = metrics.get("max_drawdown_pct", 0) or 0
    calmar = metrics.get("calmar_ratio")
    with col1:
        st.metric("Sharpe Ratio", f"{sharpe:.2f}" if sharpe else "N/A")
    with col2:
        st.metric("Profit Factor", f"{pf:.2f}" if pf else "N/A")
    with col3:
        st.metric("Max Drawdown", f"{max_dd*100:.2f}%")
    with col4:
        st.metric("Calmar Ratio", f"{calmar:.2f}" if calmar else "N/A")

    col5, col6, col7, col8 = st.columns(4)
    wr = metrics.get("win_rate", 0) or 0
    avg_dur = metrics.get("avg_trade_duration_hours")
    with col5:
        st.metric("Win Rate", f"{wr*100:.1f}%")
    with col6:
        st.metric("Avg Duration", f"{avg_dur:.1f}h" if avg_dur else "N/A")
    with col7:
        st.metric("Closed Trades", metrics.get("total_closed_trades", 0))
    with col8:
        st.metric("Max DD ($)", f"${metrics.get('max_drawdown_usd', 0):.2f}")

    st.divider()

    # Drawdown curve
    runs_df = query("SELECT ts, balance FROM bot_runs ORDER BY ts ASC LIMIT 1000")
    if not runs_df.empty and "balance" in runs_df.columns:
        runs_df["peak"] = runs_df["balance"].cummax()
        runs_df["drawdown_pct"] = (runs_df["peak"] - runs_df["balance"]) / runs_df["peak"].replace(0, 1) * 100
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(
            x=runs_df["ts"], y=-runs_df["drawdown_pct"],
            mode="lines", name="Drawdown %",
            line={"color": "#ff4455", "width": 2},
            fill="tozeroy", fillcolor="rgba(255,68,85,0.15)",
        ))
        fig_dd.update_layout(
            title="Drawdown Over Time",
            plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
            font_color="white", xaxis_title="", yaxis_title="Drawdown %",
        )
        st.plotly_chart(fig_dd, use_container_width=True)

    # Exposure by symbol
    st.subheader("📊 Open Exposure by Symbol")
    exp_df = query("""
        SELECT symbol, COUNT(*) as positions, SUM(entry_price*size) as notional,
               SUM(fee_entry) as fees_paid
        FROM trades WHERE status='OPEN' GROUP BY symbol ORDER BY notional DESC
    """)
    if not exp_df.empty:
        fig_exp = px.bar(exp_df, x="symbol", y="notional",
                         title="Open Exposure (USDT)", color_discrete_sequence=["#4488ff"])
        fig_exp.update_layout(plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                              font_color="white", xaxis_title="", yaxis_title="Notional (USDT)")
        st.plotly_chart(fig_exp, use_container_width=True)
    else:
        st.info("No open positions")

    # Daily P&L
    st.subheader("📅 Daily P&L")
    daily_df = query("""
        SELECT DATE(closed_at) AS trade_date, SUM(pnl) AS daily_pnl, COUNT(*) AS trades
        FROM trades WHERE status='CLOSED' AND closed_at IS NOT NULL
        GROUP BY DATE(closed_at) ORDER BY trade_date ASC LIMIT 60
    """)
    if not daily_df.empty:
        colors = ["#00cc88" if v >= 0 else "#ff4455" for v in daily_df["daily_pnl"]]
        fig_d = go.Figure(go.Bar(x=daily_df["trade_date"], y=daily_df["daily_pnl"],
                                  marker_color=colors, name="Daily P&L"))
        fig_d.update_layout(title="Daily P&L", plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                            font_color="white", xaxis_title="", yaxis_title="P&L (USDT)")
        st.plotly_chart(fig_d, use_container_width=True)
    else:
        st.info("No closed trades yet")

    # Win/loss + fees
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Win / Loss Split")
        wl = query("SELECT SUM(CASE WHEN pnl>0 THEN 1 ELSE 0 END) AS wins, "
                   "SUM(CASE WHEN pnl<=0 THEN 1 ELSE 0 END) AS losses "
                   "FROM trades WHERE status='CLOSED'")
        if not wl.empty:
            w, l = int(wl["wins"].iloc[0] or 0), int(wl["losses"].iloc[0] or 0)
            if w + l > 0:
                fig_wl = go.Figure(go.Pie(
                    labels=["Wins", "Losses"], values=[w, l],
                    marker_colors=["#00cc88", "#ff4455"], hole=0.4,
                ))
                fig_wl.update_layout(paper_bgcolor="#16213e", font_color="white")
                st.plotly_chart(fig_wl, use_container_width=True)
            else:
                st.info("No closed trades")

    with col_b:
        st.subheader("Fee & Slippage Impact")
        fee_df = query("SELECT SUM(pnl) AS net_pnl, SUM(fee_entry+fee_exit) AS fees, "
                       "SUM(slippage) AS slippage FROM trades WHERE status='CLOSED'")
        if not fee_df.empty:
            net = float(fee_df["net_pnl"].iloc[0] or 0)
            fees = float(fee_df["fees"].iloc[0] or 0)
            slip = float(fee_df["slippage"].iloc[0] or 0)
            gross = net + fees + slip
            st.metric("Gross P&L", f"${gross:+.2f}")
            st.metric("- Fees", f"-${fees:.2f}")
            st.metric("- Slippage", f"-${slip:.2f}")
            st.metric("= Net P&L", f"${net:+.2f}")


# ===========================================================================
# Page: Market
# ===========================================================================

elif page == "Market":
    st.title("🌐 Market Analysis")

    latest_df = query("""
        SELECT r.* FROM regime_log r
        INNER JOIN (SELECT symbol, MAX(ts) AS max_ts FROM regime_log GROUP BY symbol)
            latest ON r.symbol=latest.symbol AND r.ts=latest.max_ts
    """)

    if not latest_df.empty:
        st.subheader("Current Regime per Symbol")
        n_cols = min(4, len(latest_df))
        rcols = st.columns(n_cols)
        for i, (_, row) in enumerate(latest_df.iterrows()):
            regime = str(row.get("regime", "unknown"))
            color = REGIME_COLORS.get(regime, "#888")
            with rcols[i % n_cols]:
                st.markdown(
                    f"<div style='border:2px solid {color};border-radius:8px;"
                    f"padding:12px;margin:4px'>"
                    f"<b>{row.get('symbol','?')}</b><br>"
                    f"<span style='color:{color};font-size:15px'>{regime.upper()}</span><br>"
                    f"<small>Dir: {row.get('direction','?')} | "
                    f"Conf: {float(row.get('confidence',0) or 0):.0%}</small><br>"
                    f"<small>ADX: {float(row.get('adx',0) or 0):.1f} | "
                    f"BBW: {float(row.get('bb_width',0) or 0):.4f}</small>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
    st.divider()

    st.subheader("Regime History")
    sym_df = query("SELECT DISTINCT symbol FROM regime_log ORDER BY symbol")
    if not sym_df.empty:
        syms = list(sym_df["symbol"])
        sel_sym = st.selectbox("Symbol", syms)
        hist_df = query("SELECT * FROM regime_log WHERE symbol=? ORDER BY ts DESC LIMIT 300", [sel_sym])
        if not hist_df.empty and "ts" in hist_df.columns:
            fig = go.Figure()
            for regime_val, color in REGIME_COLORS.items():
                sub = hist_df[hist_df["regime"] == regime_val]
                if not sub.empty:
                    fig.add_trace(go.Scatter(
                        x=sub["ts"],
                        y=sub["confidence"] if "confidence" in sub.columns else [0.5]*len(sub),
                        mode="markers", name=regime_val.upper(),
                        marker={"color": color, "size": 8},
                    ))
            fig.update_layout(
                title=f"Regime Confidence — {sel_sym}",
                plot_bgcolor="#1a1a2e", paper_bgcolor="#16213e",
                font_color="white", xaxis_title="", yaxis_title="Confidence",
                yaxis={"range": [0, 1]},
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No regime data yet — run the bot first")


# ===========================================================================
# Page: Config
# ===========================================================================

elif page == "Config":
    st.title("⚙️ Configuration (Read-Only)")

    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from app.config import get_config
        cfg = get_config()

        mode_val = cfg.trading_mode.value
        color_map = {"paper": "#4488ff", "semi_auto_live": "#ffaa00", "live": "#ff4444"}
        mcolor = color_map.get(mode_val, "#888")
        st.markdown(
            f"<div style='background:{mcolor};color:white;padding:10px;border-radius:6px;"
            f"font-size:18px;font-weight:bold'>TRADING_MODE = {mode_val.upper()}</div>",
            unsafe_allow_html=True,
        )
        if cfg.is_semi_auto_live():
            st.info("SEMI_AUTO_LIVE: Trade candidates sent to Telegram for approval. No real order without human confirmation.")
        elif cfg.is_live():
            st.error("LIVE: Autonomous real-money execution.")
        else:
            st.success("PAPER: All trades simulated. No real money at risk.")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Risk & Safety")
            for k, v in {
                "Symbols": ", ".join(cfg.symbol_list),
                "Timeframe": cfg.timeframe,
                "Exchange": cfg.exchange,
                "Sandbox": str(cfg.exchange_sandbox),
                "Initial Balance": f"${cfg.initial_balance:,.0f}",
                "Max Risk/Trade": f"{cfg.max_risk_per_trade*100:.1f}%",
                "Max Drawdown": f"{cfg.max_drawdown_pct*100:.0f}%",
                "Daily Loss Limit": f"{cfg.daily_loss_limit_pct*100:.1f}%",
                "Max Open Positions": str(cfg.max_open_positions),
                "Max Symbol Exposure": f"{cfg.max_symbol_exposure_pct*100:.0f}%",
                "Max Portfolio Exposure": f"{cfg.max_portfolio_exposure_pct*100:.0f}%",
                "Max Consecutive Losses": str(cfg.max_consecutive_losses),
                "Loss Streak Cooldown": f"{cfg.loss_streak_cooldown_hours:.0f}h",
                "Min Signal Confidence": f"{cfg.min_signal_confidence*100:.0f}%",
                "Signal Max Age": f"{cfg.signal_max_age_seconds:.0f}s",
                "Kill Switch Errors": str(cfg.kill_switch_on_errors),
            }.items():
                st.markdown(f"**{k}:** `{v}`")

        with col2:
            st.subheader("Strategy & Execution")
            for k, v in {
                "EMA Fast / Slow": f"{cfg.ema_fast_period} / {cfg.ema_slow_period}",
                "BB Period / Std": f"{cfg.bb_period} / {cfg.bb_std}",
                "ADX Trend Threshold": str(cfg.adx_trend_threshold),
                "ATR Vol Multiplier": str(cfg.atr_volatility_multiplier),
                "BB Width Threshold": str(cfg.bb_width_threshold),
                "Paper Fee": f"{cfg.paper_fee_pct*100:.2f}%",
                "Paper Slippage": f"{cfg.paper_slippage_pct*100:.3f}%",
                "Paper Exit Slip": f"{cfg.paper_exit_slippage_pct*100:.3f}%",
                "Approval Timeout": f"{cfg.approval_timeout_seconds:.0f}s",
                "Telegram": "enabled" if cfg.has_telegram() else "disabled",
                "API Key": "set (****)" if cfg.api_key else "not set",
                "Loop Interval": f"{cfg.loop_interval_seconds}s",
                "DB Path": cfg.db_path,
            }.items():
                st.markdown(f"**{k}:** `{v}`")

        st.divider()
        st.subheader("Remaining Blockers for Real-Money Deployment")
        st.markdown("""
        Before using `semi_auto_live` with real money:

        1. **Set API credentials** — `API_KEY` and `API_SECRET` (no withdrawal permissions)
        2. **Test in sandbox** — `EXCHANGE_SANDBOX=true` until fills look correct
        3. **Verify Telegram approval flow** — approve a test signal end-to-end
        4. **Paper baseline** — ≥30 days positive paper results with Sharpe > 0.5
        5. **Tune risk params** — start with `MAX_RISK_PER_TRADE=0.005` (0.5%)
        6. **WebSocket exits** — exits currently checked at candle close, not real-time
        7. **Partial fills** — not handled; assumes 100% fill
        8. **Reconciliation** — no live position reconciliation vs exchange yet
        9. **Emergency runbook** — document your manual override procedure
        10. **Liquidity** — verify symbols have sufficient liquidity for your position sizes
        """)

    except Exception as exc:
        st.error(f"Could not load config: {exc}")
        st.info("Run the bot first: `python -m app.main`")


# ---------------------------------------------------------------------------
# Auto-refresh
# ---------------------------------------------------------------------------

if auto_refresh:
    import time as _t
    _t.sleep(60)
    st.rerun()
