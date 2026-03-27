"""
app/approval.py — Telegram Approval Workflow (v0.5.0)

When in semi_auto_live mode, trade candidates require explicit operator approval
before any real order is placed. This module handles:

  1. Sending approval requests to Telegram with inline keyboard buttons
  2. Polling Telegram getUpdates for operator responses
  3. Auto-expiry of stale approvals
  4. Operator commands: /status, /pause, /resume, /flatten, /positions, /pending
  5. Persisting all approval outcomes to DB

Flow:
    signal passes risk checks
    → request_approval() sends Telegram message + stores in DB
    → wait_for_approval() polls for callback within timeout
    → approved → execute order
    → rejected/expired → log + skip

Uses only stdlib (urllib) — no additional telegram library required.
Inline keyboard callbacks use format: "approve:{id}", "reject:{id}", "pause:{id}"
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from typing import Optional

from app.config import Config
from app.types import (
    ApprovalRequest,
    ApprovalStatus,
    OperatorAction,
    OperatorActionType,
    Signal,
    SignalDirection,
)

logger = logging.getLogger(__name__)

# Operators can send these commands in any Telegram message:
OPERATOR_COMMANDS = {
    "/pause": OperatorActionType.PAUSE,
    "/resume": OperatorActionType.RESUME,
    "/flatten": OperatorActionType.FLATTEN_ALL,
    "/status": OperatorActionType.STATUS_REQUEST,
    "/positions": OperatorActionType.STATUS_REQUEST,
    "/pending": OperatorActionType.STATUS_REQUEST,
}


class ApprovalManager:
    """
    Manages Telegram-based approval workflow for semi_auto_live mode.

    One instance per bot process. Tracks Telegram update offset so
    messages are never re-processed.
    """

    def __init__(self, config: Config, db=None, bot_control=None) -> None:
        self.config = config
        self.db = db
        self.bot_control = bot_control
        self._update_offset: int = 0
        self._pending: dict[str, ApprovalRequest] = {}  # approval_id → request

        if not config.has_telegram():
            logger.warning(
                "[Approval] Telegram not configured — approvals will auto-expire. "
                "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID for the approval workflow."
            )

    # ------------------------------------------------------------------
    # Main: request and wait for approval
    # ------------------------------------------------------------------

    def request_approval(
        self,
        signal: Signal,
        position_size: float,
        regime: str,
        risk_pct: float,
        balance: float,
    ) -> ApprovalRequest:
        """
        Create and send an approval request to the operator.
        Returns the ApprovalRequest (status=PENDING initially).
        """
        from datetime import datetime, timedelta

        timeout = self.config.approval_timeout_seconds
        req = ApprovalRequest(
            symbol=signal.symbol,
            direction=signal.direction,
            entry_price=signal.entry_price,
            stop_loss=signal.stop_loss,
            take_profit=signal.take_profit,
            size=position_size,
            regime=regime,
            strategy_name=signal.strategy_name,
            confidence=signal.confidence,
            risk_pct=risk_pct,
            rr_ratio=signal.rr_ratio,
            reason=signal.reason,
            created_at=datetime.utcnow(),
            expires_at=datetime.utcnow() + timedelta(seconds=timeout),
        )

        self._pending[req.approval_id] = req

        # Persist to DB
        if self.db:
            try:
                self.db.insert_approval(req)
            except Exception as exc:
                logger.warning("[Approval] DB insert failed: %s", exc)

        # Send Telegram message
        if self.config.has_telegram():
            try:
                msg_id = self._send_approval_message(req, balance)
                req.telegram_msg_id = msg_id
            except Exception as exc:
                logger.warning("[Approval] Telegram send failed: %s", exc)
        else:
            logger.warning(
                "[Approval] No Telegram configured — request %s will auto-expire in %ds",
                req.approval_id[:8], timeout,
            )

        logger.info(
            "[Approval] Request created: %s | %s %s @ %.4f | expires in %.0fs",
            req.approval_id[:8],
            req.direction.value.upper(),
            req.symbol,
            req.entry_price,
            timeout,
        )
        return req

    def wait_for_approval(self, req: ApprovalRequest) -> ApprovalStatus:
        """
        Poll Telegram for operator response until timeout or decision.
        This blocks the calling thread — appropriate for semi_auto mode.

        Returns the final ApprovalStatus.
        """
        if not self.config.has_telegram():
            # No Telegram — auto-expire
            req.status = ApprovalStatus.EXPIRED
            self._finalize(req, "No Telegram configured")
            return req.status

        poll_interval = self.config.approval_poll_interval_seconds
        timeout = self.config.approval_timeout_seconds
        deadline = time.time() + timeout
        remaining_label_sent = False

        logger.info(
            "[Approval] Waiting for approval of %s (timeout %.0fs)…",
            req.approval_id[:8], timeout,
        )

        while time.time() < deadline:
            # Check expiry
            if req.check_expiry():
                break

            # Poll Telegram updates
            try:
                updates = self._get_updates(timeout=int(min(poll_interval, deadline - time.time())))
                for update in updates:
                    result = self._process_update(update, req)
                    if result is not None:
                        self._finalize(req, f"Operator action: {result.value}")
                        return req.status
            except Exception as exc:
                logger.warning("[Approval] Telegram poll error: %s", exc)

            # Print countdown occasionally
            remaining = deadline - time.time()
            if remaining < 60 and not remaining_label_sent:
                remaining_label_sent = True
                logger.info("[Approval] %s: %.0fs remaining", req.approval_id[:8], remaining)

            time.sleep(min(poll_interval, max(1, deadline - time.time())))

        # Expired
        if req.status == ApprovalStatus.PENDING:
            req.status = ApprovalStatus.EXPIRED
            self._finalize(req, "Timeout expired")

        return req.status

    # ------------------------------------------------------------------
    # Telegram API helpers
    # ------------------------------------------------------------------

    def _send_approval_message(self, req: ApprovalRequest, balance: float) -> int:
        """
        Send approval request via Telegram with inline keyboard.
        Returns the telegram message_id.
        """
        timeout_min = self.config.approval_timeout_seconds / 60
        side = req.direction.value.upper()
        entry = req.entry_price
        stop = req.stop_loss
        tp = req.take_profit

        risk_dist_pct = abs(entry - stop) / entry * 100 if entry > 0 else 0
        tp_dist_pct = abs(tp - entry) / entry * 100 if tp and entry > 0 else 0
        notional = req.size * entry

        stop_str = f"{stop:.4f} (-{risk_dist_pct:.2f}%)" if side == "LONG" else f"{stop:.4f} (+{risk_dist_pct:.2f}%)"
        tp_str = f"{tp:.4f} (+{tp_dist_pct:.2f}%)" if tp and side == "LONG" else (
            f"{tp:.4f} (-{tp_dist_pct:.2f}%)" if tp else "N/A"
        )
        rr_str = f"{req.rr_ratio:.2f}" if req.rr_ratio else "N/A"

        text = (
            f"🔔 <b>APPROVAL REQUEST</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Symbol:     <b>{req.symbol}</b>\n"
            f"Side:       <b>{side}</b>\n"
            f"Regime:     {req.regime.upper()}\n"
            f"Strategy:   {req.strategy_name}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Entry:      <code>{entry:.4f}</code>\n"
            f"Stop:       <code>{stop_str}</code>\n"
            f"Target:     <code>{tp_str}</code>\n"
            f"Size:       {req.size:.6f} ({notional:.0f} USDT)\n"
            f"Risk:       {req.risk_pct*100:.2f}% of balance\n"
            f"R:R Ratio:  {rr_str}\n"
            f"Confidence: {req.confidence*100:.0f}%\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📋 {req.reason}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⏳ Expires in <b>{timeout_min:.0f} min</b>\n"
            f"<code>ID: {req.approval_id}</code>"
        )

        keyboard = {
            "inline_keyboard": [[
                {"text": "✅ APPROVE", "callback_data": f"approve:{req.approval_id}"},
                {"text": "❌ REJECT", "callback_data": f"reject:{req.approval_id}"},
                {"text": "⏸ PAUSE BOT", "callback_data": f"pause:{req.approval_id}"},
            ]]
        }

        response = self._api_call("sendMessage", {
            "chat_id": self.config.telegram_chat_id,
            "text": text,
            "parse_mode": "HTML",
            "reply_markup": json.dumps(keyboard),
        })

        return response.get("result", {}).get("message_id", 0)

    def send_message(self, text: str, parse_mode: str = "HTML") -> None:
        """Send a plain text message to the configured Telegram chat."""
        if not self.config.has_telegram():
            return
        try:
            self._api_call("sendMessage", {
                "chat_id": self.config.telegram_chat_id,
                "text": text,
                "parse_mode": parse_mode,
            })
        except Exception as exc:
            logger.warning("[Approval] Message send failed: %s", exc)

    def send_status(self, status_text: str) -> None:
        """Send a status update message."""
        self.send_message(f"📊 <b>Bot Status</b>\n\n{status_text}")

    def send_outcome(self, req: ApprovalRequest) -> None:
        """Notify operator of approval outcome."""
        icons = {
            ApprovalStatus.APPROVED: "✅",
            ApprovalStatus.REJECTED: "❌",
            ApprovalStatus.EXPIRED: "⏰",
            ApprovalStatus.CANCELLED: "🚫",
        }
        icon = icons.get(req.status, "•")
        text = (
            f"{icon} <b>Trade {req.status.value.upper()}</b>\n"
            f"{req.symbol} {req.direction.value.upper()} @ {req.entry_price:.4f}"
        )
        if req.operator_note:
            text += f"\nNote: {req.operator_note}"
        self.send_message(text)

    def _get_updates(self, timeout: int = 5) -> list[dict]:
        """Poll Telegram getUpdates. Returns list of update dicts."""
        params: dict = {
            "offset": self._update_offset,
            "timeout": max(1, timeout),
            "allowed_updates": ["message", "callback_query"],
        }
        response = self._api_call("getUpdates", params)
        updates = response.get("result", [])
        if updates:
            self._update_offset = updates[-1]["update_id"] + 1
        return updates

    def _process_update(
        self, update: dict, req: ApprovalRequest
    ) -> Optional[ApprovalStatus]:
        """
        Process a single Telegram update.
        Returns ApprovalStatus if a decision was made for req, else None.
        Also handles operator text commands.
        """
        # Inline keyboard callback
        if "callback_query" in update:
            cb = update["callback_query"]
            data = cb.get("data", "")
            cb_id = cb.get("id")

            # Acknowledge callback (prevents Telegram spinner)
            try:
                self._api_call("answerCallbackQuery", {"callback_query_id": cb_id})
            except Exception:
                pass

            parts = data.split(":", 1)
            if len(parts) != 2:
                return None

            action, approval_id = parts
            if approval_id != req.approval_id:
                # Belongs to a different request — handle generically
                self._handle_orphan_callback(action, approval_id)
                return None

            if action == "approve":
                req.status = ApprovalStatus.APPROVED
                self._log_operator_action(OperatorActionType.APPROVE_TRADE, f"Approved {req.approval_id[:8]}")
                return ApprovalStatus.APPROVED
            elif action == "reject":
                req.status = ApprovalStatus.REJECTED
                self._log_operator_action(OperatorActionType.REJECT_TRADE, f"Rejected {req.approval_id[:8]}")
                return ApprovalStatus.REJECTED
            elif action == "pause":
                req.status = ApprovalStatus.REJECTED
                if self.bot_control:
                    self.bot_control.pause("Operator paused via Telegram approval button")
                self._log_operator_action(OperatorActionType.PAUSE, f"Paused during approval {req.approval_id[:8]}")
                self.send_message("⏸ <b>Bot PAUSED</b> by operator. Send /resume to resume.")
                return ApprovalStatus.REJECTED

        # Text message — check for operator commands
        if "message" in update:
            msg = update["message"]
            text = msg.get("text", "").strip()
            chat_id = str(msg.get("chat", {}).get("id", ""))

            # Only accept from configured chat
            if chat_id != str(self.config.telegram_chat_id):
                return None

            self._handle_command(text)

        return None

    def _handle_command(self, text: str) -> None:
        """Handle /command style messages from operator."""
        cmd = text.split()[0].lower() if text else ""
        action_type = OPERATOR_COMMANDS.get(cmd)
        if action_type is None:
            return

        logger.info("[Approval] Operator command received: %s", text)

        if action_type == OperatorActionType.PAUSE and self.bot_control:
            self.bot_control.pause("Operator /pause command")
            self.send_message("⏸ <b>Bot PAUSED.</b> Send /resume to continue.")

        elif action_type == OperatorActionType.RESUME and self.bot_control:
            self.bot_control.resume()
            self.send_message("▶️ <b>Bot RESUMED.</b>")

        elif action_type == OperatorActionType.FLATTEN_ALL and self.bot_control:
            self.bot_control.flatten_all()
            self.send_message("🔴 <b>All positions flattened.</b>")

        elif action_type == OperatorActionType.STATUS_REQUEST:
            if self.bot_control:
                status = self.bot_control.get_status()
                self.send_status(self._format_status(status))

        self._log_operator_action(action_type, text)

    def _handle_orphan_callback(self, action: str, approval_id: str) -> None:
        """Handle callbacks for approvals not currently being waited on."""
        logger.info(
            "[Approval] Orphan callback '%s' for approval %s (already resolved)",
            action, approval_id[:8],
        )
        # Update DB if possible
        if self.db and action in ("approve", "reject"):
            status = (
                ApprovalStatus.APPROVED if action == "approve"
                else ApprovalStatus.REJECTED
            )
            try:
                self.db.update_approval_status(approval_id, status, "Late operator response")
            except Exception:
                pass

    def _finalize(self, req: ApprovalRequest, note: str = "") -> None:
        """Persist final approval status to DB and notify operator."""
        req.operator_note = note
        if self.db:
            try:
                self.db.update_approval_status(req.approval_id, req.status, note)
            except Exception as exc:
                logger.warning("[Approval] DB update failed: %s", exc)

        # Remove from pending
        self._pending.pop(req.approval_id, None)

        logger.info(
            "[Approval] Finalized: %s → %s | %s",
            req.approval_id[:8], req.status.value, note,
        )

        # Notify operator
        try:
            self.send_outcome(req)
        except Exception:
            pass

    def _log_operator_action(self, action_type: OperatorActionType, detail: str = "") -> None:
        action = OperatorAction(action_type=action_type, detail=detail, operator="telegram")
        if self.db:
            try:
                self.db.insert_operator_action(action)
            except Exception as exc:
                logger.warning("[Approval] DB operator action failed: %s", exc)

    def _format_status(self, status: dict) -> str:
        """Format bot status for Telegram message."""
        lines = [
            f"Mode: <b>{status.get('mode', '?').upper()}</b>",
            f"Balance: ${status.get('balance', 0):,.2f}",
            f"PnL: {status.get('pnl_pct', 0):+.1f}%",
            f"Open positions: {status.get('open_positions', 0)}",
            f"Drawdown: {status.get('drawdown_pct', 0):.1f}%",
            f"Paused: {'yes' if status.get('is_paused') else 'no'}",
            f"Kill switch: {'ACTIVE ⚠️' if status.get('is_killed') else 'off'}",
            f"Pending approvals: {status.get('pending_approvals', 0)}",
            f"Uptime: {status.get('uptime_str', '?')}",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Low-level Telegram API
    # ------------------------------------------------------------------

    def _api_call(self, method: str, params: dict) -> dict:
        """Make a Telegram Bot API call. Returns parsed JSON response."""
        url = f"https://api.telegram.org/bot{self.config.telegram_bot_token}/{method}"
        payload = json.dumps(params).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Telegram API {method} HTTP {exc.code}: {body}") from exc
        except Exception as exc:
            raise RuntimeError(f"Telegram API {method} failed: {exc}") from exc

    def test_connectivity(self) -> tuple[bool, str]:
        """Verify Telegram bot credentials are valid."""
        if not self.config.has_telegram():
            return False, "Telegram not configured (token/chat_id missing)"
        try:
            resp = self._api_call("getMe", {})
            bot_name = resp.get("result", {}).get("username", "?")
            return True, f"Telegram OK | bot: @{bot_name} | chat: {self.config.telegram_chat_id}"
        except Exception as exc:
            return False, f"Telegram connectivity failed: {exc}"

    def drain_old_updates(self) -> int:
        """
        On startup, drain any pending Telegram updates so we don't process stale commands.
        Returns number of updates drained.
        """
        if not self.config.has_telegram():
            return 0
        try:
            updates = self._get_updates(timeout=1)
            count = len(updates)
            if count:
                logger.info("[Approval] Drained %d stale Telegram updates on startup", count)
            return count
        except Exception as exc:
            logger.warning("[Approval] Failed to drain updates: %s", exc)
            return 0
