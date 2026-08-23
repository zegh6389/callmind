from __future__ import annotations

import hashlib
import logging

from .base import Tool, ToolResult

log = logging.getLogger("callmind.tools.account")


class AccountTool(Tool):
    name = "account.get_status"
    description = "Look up account status for the caller."

    def __init__(self, stub_mode: bool = False) -> None:
        self.stub_mode = stub_mode

    async def run(
        self,
        params: dict,
        *,
        call_id: str,
        business_id: str,
        caller_phone: str | None = None,
    ) -> ToolResult:
        # Identity binding (IDOR guard): the account number must come from
        # the VERIFIED caller identity (Telnyx from-number), never from what
        # the caller merely says. Spoken numbers are unauthenticated input —
        # trusting them would let anyone probe arbitrary accounts by phone.
        phone = (caller_phone or "").strip()
        if not phone:
            return ToolResult(
                success=False,
                summary="",
                error="no verified caller identity; refusing spoken-number lookup",
                code="unverified_caller",
            )
        if not self.stub_mode:
            return ToolResult(
                success=False,
                summary="",
                error="account lookup not configured (CRM integration pending)",
                code="not_configured",
            )

        # Deterministic stub: hash phone -> canned state. Real impl: call CRM.
        digest = hashlib.sha256(phone.encode("utf-8")).digest()
        bucket = digest[0] % 3
        status = ("active", "payment_due", "closed")[bucket]
        balance = round((digest[1] / 255.0) * 499 + 1, 2)
        account_id = "acct_" + hashlib.sha1(phone.encode("utf-8")).hexdigest()[:10]

        log.info(
            "account.get_status account=%s business=%s call=%s status=%s",
            account_id,
            business_id,
            call_id,
            status,
        )
        summary = (
            f"Account {account_id} is {status}. "
            + (f"Outstanding balance: ${balance}." if status == "payment_due" else "")
        ).strip()
        return ToolResult(
            success=True,
            summary=summary,
            data={"account_id": account_id, "status": status, "balance": balance},
        )