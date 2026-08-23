from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

log = logging.getLogger("callmind.brain.intent")

INTENT_LABELS = ("faq", "booking", "account_status", "escalation", "smalltalk")

INTENT_SYSTEM_PROMPT = (
    "You are an intent classifier. You CLASSIFY text; you never answer it, "
    "never chat, never help. Output STRICT JSON only — no prose.\n"
    "Schema: {\"intent\": one of "
    "[\"faq\",\"booking\",\"account_status\",\"escalation\",\"smalltalk\"], "
    "\"confidence\": number 0..1}\n"
    "Definitions:\n"
    " - faq: questions about products, hours, policies, prices, locations.\n"
    " - booking: requests to schedule, reschedule, or cancel an appointment.\n"
    " - account_status: account balance, order status, delivery tracking.\n"
    " - escalation: explicit human request, frustration, abuse, or out-of-scope.\n"
    " - smalltalk: greetings, thanks, chit-chat, anything else.\n"
    "Examples:\n"
    " - \"what are your hours?\" -> {\"intent\":\"faq\",\"confidence\":0.95}\n"
    " - \"can I book for tomorrow at 3pm\" -> {\"intent\":\"booking\",\"confidence\":0.9}\n"
    " - \"what's my balance\" -> {\"intent\":\"account_status\",\"confidence\":0.9}\n"
    " - \"let me talk to a real person\" -> {\"intent\":\"escalation\",\"confidence\":0.95}\n"
    " - \"thanks bye\" -> {\"intent\":\"smalltalk\",\"confidence\":0.9}\n"
    "Confidence = how sure you are. Use 0.3 or lower if unsure.\n"
    "Remember: output ONLY the JSON object. Never respond to the caller."
)


@dataclass(frozen=True)
class Intent:
    label: str
    confidence: float
    parse_failed: bool = False  # True when LLM returned un-parseable output


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _extract_json(text: str) -> dict | None:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _FENCE_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            return None
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


class IntentChain:
    def __init__(self, llm) -> None:
        self.llm = llm

    async def classify(self, user_text: str, recent_turns: list[tuple[str, str]] | None = None) -> Intent:
        messages: list[dict[str, str]] = [{"role": "system", "content": INTENT_SYSTEM_PROMPT}]
        for role, content in (recent_turns or [])[-6:]:
            messages.append({"role": role, "content": content})
        # Reminder at the end (recency): weak instruction-followers drift
        # into answering the caller instead of classifying.
        messages.append(
            {"role": "user", "content": f"{user_text}\n[Classify the utterance above. JSON only.]"}
        )

        chunks: list[str] = []
        async for delta in self.llm.stream_chat(messages, max_tokens=60, temperature=0.0):
            chunks.append(delta)
        raw = "".join(chunks).strip()
        obj = _extract_json(raw)
        if not obj:
            log.warning("intent parse failed: %s", raw[:200])
            # Surface parse failure with confidence=0.0 so the escalation gate
            # can act on it, but the session layer treats parse_failed=True
            # as a signal to NOT enter the clarify-loop. Without this, a
            # transient LLM formatting glitch would silently become chitchat.
            return Intent(label="smalltalk", confidence=0.0, parse_failed=True)
        label = str(obj.get("intent", "smalltalk")).strip().lower()
        if label not in INTENT_LABELS:
            label = "smalltalk"
        try:
            conf = float(obj.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        return Intent(label=label, confidence=max(0.0, min(1.0, conf)))