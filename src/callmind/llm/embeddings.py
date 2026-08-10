from __future__ import annotations

import logging

import httpx

log = logging.getLogger("callmind.embeddings")


class MinimaxEmbeddings:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.minimax.io/v1",
        endpoint: str = "/embeddings",
        model: str = "embo-01",
        embedding_type: str = "db",
        batch_size: int = 32,
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.embedding_type = embedding_type
        self.batch_size = max(1, batch_size)
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(60.0, connect=10.0),
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vecs: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            payload = {
                "model": self.model,
                "texts": batch,
                "type": self.embedding_type,
            }
            resp = await self._client.post(self.endpoint, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"embeddings HTTP {resp.status_code}: {resp.text[:500]}")
            obj = resp.json()
            base = obj.get("base_resp", {})
            if base.get("status_code", 0) != 0:
                raise RuntimeError(f"embeddings error: {base}")
            vectors = obj.get("vectors") or []
            # CR-3-2: validate the response contains exactly len(batch)
            # vectors. The endpoint may return fewer (partial batch) or
            # more (runaway response) — both would silently misalign
            # vectors with their source texts downstream.
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"embeddings batch size mismatch: sent {len(batch)} "
                    f"texts, got {len(vectors)} vectors"
                )
            all_vecs.extend(vectors)
        return all_vecs

    async def close(self) -> None:
        await self._client.aclose()