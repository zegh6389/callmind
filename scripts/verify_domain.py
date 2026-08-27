"""End-to-end verification bypassing OS resolver negative-cache.

Usage: python scripts/verify_domain.py <hostname> <edge_ip>
Patches socket.getaddrinfo so only THIS process maps hostname->edge_ip,
while keeping the real hostname for TLS SNI and the Host header.
"""

from __future__ import annotations

import asyncio
import socket
import sys

import httpx
import websockets

HOST = sys.argv[1] if len(sys.argv) > 1 else "voice.precisionrevenue.health"
IP = sys.argv[2] if len(sys.argv) > 2 else "172.64.80.1"

_orig = socket.getaddrinfo


def _patched(host, port, *a, **kw):
    if host == HOST:
        host = IP
    return _orig(host, port, *a, **kw)


socket.getaddrinfo = _patched


def main() -> None:
    print(f"=== HTTPS /health (pinned {HOST} -> {IP}) ===")
    try:
        r = httpx.get(
            f"https://{HOST}/health", timeout=30.0,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        print("OK:", r.text[:200])
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}")
        return

    print(f"=== WSS handshake wss://{HOST}/ws/call ===")

    async def ws_check() -> None:
        try:
            async with websockets.connect(
                f"wss://{HOST}/ws/call", open_timeout=15
            ) as ws:
                print("WS HANDSHAKE OK")
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                    print("first frame:", str(raw)[:120])
                except TimeoutError:
                    print("(no inbound frame in 5s - normal without Telnyx push)")
        except Exception as exc:
            print(f"WS FAIL: {type(exc).__name__}: {exc}")

    asyncio.run(ws_check())


if __name__ == "__main__":
    main()
