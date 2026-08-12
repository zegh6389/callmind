
from callmind.brain.intent import IntentChain, _extract_json


def test_extract_json_plain():
    assert _extract_json('{"intent": "faq", "confidence": 0.9}') == {"intent": "faq", "confidence": 0.9}


def test_extract_json_fenced():
    text = '```json\n{"intent":"booking","confidence":0.7}\n```'
    assert _extract_json(text) == {"intent": "booking", "confidence": 0.7}


def test_extract_json_embedded():
    text = 'sure, here you go: {"intent":"smalltalk","confidence":0.4}'
    assert _extract_json(text) == {"intent": "smalltalk", "confidence": 0.4}


def test_extract_json_garbage():
    assert _extract_json("not json at all") is None


def test_extract_json_truncated():
    text = '{"intent": "faq", "confidence": 0.'
    assert _extract_json(text) is None


import asyncio
from collections.abc import AsyncIterator


class _StubLLM:
    """Replay one canned reply; matches callmind.llm.minimax stream contract."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    async def stream_chat(self, messages, temperature=None, max_tokens=None) -> AsyncIterator[str]:
        self.calls += 1
        yield self.reply


def test_parse_failure_returns_low_confidence_with_flag():
    # Regression lock: a malformed LLM response must not be silently treated
    # as high-confidence smalltalk. Without parse_failed=True + confidence=0.0,
    # a transient API hiccup turns into confident chitchat.
    async def go():
        chain = IntentChain(_StubLLM("not json at all"))
        intent = await chain.classify("hi")
        return intent

    intent = asyncio.run(go())
    assert intent.confidence == 0.0
    assert intent.parse_failed is True
    assert intent.label == "smalltalk"


def test_well_formed_response_does_not_set_parse_failed():
    async def go():
        chain = IntentChain(_StubLLM('{"intent": "faq", "confidence": 0.9}'))
        intent = await chain.classify("hi")
        return intent

    intent = asyncio.run(go())
    assert intent.parse_failed is False
    assert intent.confidence == 0.9
    assert intent.label == "faq"