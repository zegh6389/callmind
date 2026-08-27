"""Probe a CallMind WS endpoint and print the handshake result."""

import asyncio
import sys

import websockets

url = sys.argv[1] if len(sys.argv) > 1 else "ws://127.0.0.1:8080/ws/call"


async def main() -> None:
    try:
        async with websockets.connect(url, open_timeout=8) as ws:
            print("WS HANDSHAKE OK:", url)
            # Telnyx sends start first; if we get any frame in 3s, relay works.
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=3)
                print("first frame:", str(raw)[:120])
            except TimeoutError:
                print("(no inbound frame within 3s — fine for mock role)")
    except Exception as exc:
        print(f"WS FAIL: {type(exc).__name__}: {exc}")


asyncio.run(main())
