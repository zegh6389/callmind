from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class ToolResult:
    success: bool
    summary: str
    data: dict = field(default_factory=dict)
    error: str = ""
    # Stable error code so the session layer can route without string matching:
    #   "missing_params"  - caller didn't provide required fields (ask to clarify)
    #   "invalid_input"   - format / range check failed (ask to clarify)
    #   "not_configured"  - integration not wired up for this business (escalate)
    #   "tool_error"      - upstream failed (apologize, don't escalate)
    #   ""                - success (code unused when success=True)
    code: str = ""


class ToolError(Exception):
    """Raised by a tool to abort execution with a structured error."""


class Tool(ABC):
    name: str = ""
    description: str = ""

    @abstractmethod
    async def run(
        self,
        params: dict,
        *,
        call_id: str,
        business_id: str,
        caller_phone: str | None = None,
    ) -> ToolResult:
        """Execute the tool. Must not raise; return ToolResult on failure.

        caller_phone is the VERIFIED caller identity from the telephony
        provider (may be None). Tools must never trust phone numbers or
        identifiers extracted from spoken text for authorization decisions.
        """