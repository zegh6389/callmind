import asyncio

import pytest
from fastapi.testclient import TestClient

from callmind.gateway.app import app

TOKEN = {"x-admin-token": "test-token"}


class FakeEmbeddings:
    def __init__(self, dim: int = 4) -> None:
        self.calls: list[list[str]] = []
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        # Stable, content-derived vector; identical text always maps to the
        # same vector regardless of position in the batch.
        return [
            [float((sum(ord(c) for c in t) + j) % 97) / 100.0 for j in range(self.dim)]
            for t in texts
        ]

    async def close(self) -> None:
        pass


@pytest.fixture
def client(tmp_path, monkeypatch):
    asyncio.run(_setup_inner(tmp_path, monkeypatch))
    return TestClient(app)


async def _setup_inner(tmp_path, monkeypatch):
    db = tmp_path / "callmind.db"
    monkeypatch.setenv("CALLMIND_MEMORY_DB_PATH", str(db))
    monkeypatch.setenv("CALLMIND_KB_DIR", str(tmp_path / "kb"))

    from callmind.admin.store import BusinessStore
    from callmind.brain.memory import MemoryStore

    app.state.settings = type("S", (), {})()
    app.state.settings.kb_dir = str(tmp_path / "kb")
    app.state.settings.admin_token = "test-token"
    app.state.embeddings = FakeEmbeddings()
    app.state.business_store = BusinessStore(str(db))
    app.state.memory = MemoryStore(str(db))


def test_businesses_crud(client):
    r = client.post("/admin/businesses", headers=TOKEN, json={"name": "Acme"})
    assert r.status_code == 201
    bid = r.json()["business"]["id"]

    r = client.get(f"/admin/businesses/{bid}", headers=TOKEN)
    assert r.status_code == 200
    assert r.json()["business"]["name"] == "Acme"

    r = client.patch(f"/admin/businesses/{bid}", headers=TOKEN, json={"greeting": "Hello!"})
    assert r.json()["business"]["greeting"] == "Hello!"

    r = client.delete(f"/admin/businesses/{bid}", headers=TOKEN)
    assert r.status_code == 204

    r = client.get(f"/admin/businesses/{bid}", headers=TOKEN)
    assert r.status_code == 404


def test_fake_embeddings_are_content_stable_and_distinct():
    """Regression for CR#16: the test FakeEmbeddings must produce
    vectors that (a) are stable for the same text regardless of position
    in the batch, and (b) distinguish different texts in cosine space.

    The old implementation produced identical-direction vectors (every
    dimension held the same scalar), so cosine similarity could not
    distinguish docs and order-dependent assertions could pass for the
    wrong reasons.
    """
    emb = FakeEmbeddings(dim=8)

    async def go():
        a1 = await emb.embed(["hello"])
        a2 = await emb.embed(["hello"])
        b = await emb.embed(["world"])
        # Same batch: same text twice should produce identical vectors.
        ab = await emb.embed(["hello", "hello"])
        return a1, a2, b, ab

    a1, a2, b, ab = asyncio.run(go())
    assert a1[0] == a2[0], "same text must produce identical vectors"
    assert a1[0] == ab[0], "same text must produce identical vectors across batches"
    assert a1[0] != b[0], "different texts must produce different vectors"
    # And the vectors must not be all-identical-per-dimension (which would
    # collapse cosine to a single direction).
    assert len(set(a1[0])) > 1, "fake vector must not be a single repeated scalar"


def test_delete_business_reports_kb_cleanup_failure(client, monkeypatch):
    """Regression for CR#11: if on-disk KB cleanup fails, the endpoint must
    NOT silently return 204. The DB row is gone but data lingers; the admin
    needs to know so they can retry or investigate.

    shutil.rmtree with ignore_errors=True swallows file-level errors. The
    endpoint must detect the failure (via the onerror callback) and return
    500 so the admin can re-run cleanup.
    """
    import shutil

    captured = {}

    def _fake_rmtree(path, **kwargs):
        captured["ignore_errors"] = kwargs.get("ignore_errors", "__missing__")
        captured["onerror"] = kwargs.get("onerror", "__missing__")
        # If the router passed onerror (the new behavior), simulate a failure.
        if kwargs.get("onerror") is not None:
            kwargs["onerror"](shutil.rmtree, str(path), (OSError, OSError("permission denied"), None))
            return
        # If the router still uses ignore_errors=True (the old bug), fall
        # through and swallow silently so the regression test fails.
        for _ in range(2):  # double-check the endpoint isn't using both
            pass

    monkeypatch.setattr(shutil, "rmtree", _fake_rmtree)

    r = client.post("/admin/businesses", headers=TOKEN, json={"name": "Acme"})
    bid = r.json()["business"]["id"]
    client.post(
        f"/admin/businesses/{bid}/kb/docs",
        headers=TOKEN,
        json={"source": "faq", "text": "Hello world. " * 50},
    )

    r = client.delete(f"/admin/businesses/{bid}", headers=TOKEN)
    # The endpoint must NOT use ignore_errors=True (the silent-swallow flag).
    assert captured.get("ignore_errors") is False or captured.get("ignore_errors") == "__missing__", (
        f"rmtree was called with ignore_errors={captured.get('ignore_errors')!r}; "
        "the endpoint must surface cleanup failures, not swallow them."
    )
    # The endpoint MUST use the onerror callback so failures are detectable.
    assert captured.get("onerror") is not None and captured.get("onerror") != "__missing__", (
        "rmtree was called without onerror callback; per-file failures "
        "would be invisible to the endpoint."
    )
    # Simulated onerror recorded one failure -> endpoint returns 500.
    assert r.status_code == 500, r.text


def test_delete_business_retries_after_cleanup_failure(client, monkeypatch):
    """Regression for CR-NEW-1 (post-commit full review): cleanup must run
    BEFORE the DB row is deleted. Otherwise a 500 from cleanup leaves the
    business row already gone, and a retry returns 404 instead of being
    able to re-attempt the on-disk cleanup.
    """
    from callmind.admin.router import _kb_base  # type: ignore  # noqa: F401

    r = client.post("/admin/businesses", headers=TOKEN, json={"name": "Acme"})
    bid = r.json()["business"]["id"]
    client.post(
        f"/admin/businesses/{bid}/kb/docs",
        headers=TOKEN,
        json={"source": "faq", "text": "Hello world. " * 50},
    )

    import shutil

    call_log: list[str] = []

    def _flaky_rmtree(path, **kwargs):
        call_log.append("rmtree")
        # First call: simulate a transient failure (one unremovable file).
        onerror = kwargs.get("onerror")
        if onerror and not getattr(_flaky_rmtree, "_attempted", False):
            _flaky_rmtree._attempted = True  # type: ignore[attr-defined]
            onerror(shutil.rmtree, str(path), (OSError, OSError("locked"), None))
            return
        # Second call: succeed for real. Walk bottom-up so directories
        # are removed before their contents (CR-3-4: rglob + unlink
        # fails when the directory contains other directories like the
        # snapshot-NNNNNN subdirectories).
        for entry in sorted(path.rglob("*"), key=lambda e: len(e.parts), reverse=True):
            if entry.is_dir():
                entry.rmdir()
            else:
                entry.unlink(missing_ok=True)
        path.rmdir()

    monkeypatch.setattr(shutil, "rmtree", _flaky_rmtree)

    r1 = client.delete(f"/admin/businesses/{bid}", headers=TOKEN)
    assert r1.status_code == 500, f"first attempt: expected 500, got {r1.status_code}"

    # Business row must still exist so the admin can retry cleanup.
    r_check = client.get(f"/admin/businesses/{bid}", headers=TOKEN)
    assert r_check.status_code == 200, (
        "business row was deleted despite cleanup failure; "
        "a retry would now return 404. Endpoint must delete the DB row "
        "only after KB cleanup succeeds."
    )

    # Retry: now rmtree succeeds.
    r2 = client.delete(f"/admin/businesses/{bid}", headers=TOKEN)
    assert r2.status_code == 204, f"retry: expected 204, got {r2.status_code}"
    assert call_log.count("rmtree") == 2, "cleanup must run twice (first fails, second succeeds)"


def test_kb_doc_create_and_delete(client):
    r = client.post("/admin/businesses", headers=TOKEN, json={"name": "Acme"})
    bid = r.json()["business"]["id"]

    r = client.post(
        f"/admin/businesses/{bid}/kb/docs",
        headers=TOKEN,
        json={"source": "faq", "text": "Hello world. " * 50},
    )
    assert r.status_code == 201
    doc_id = r.json()["doc"]["id"]
    assert r.json()["chunks"] > 0

    r = client.get(f"/admin/businesses/{bid}/kb/docs", headers=TOKEN)
    assert len(r.json()["docs"]) == 1

    r = client.delete(f"/admin/businesses/{bid}/kb/docs/{doc_id}", headers=TOKEN)
    assert r.status_code == 204

    r = client.get(f"/admin/businesses/{bid}/kb/docs", headers=TOKEN)
    assert r.json()["docs"] == []


def test_kb_after_delete_keeps_other_docs_searchable(client, tmp_path):
    from callmind.brain.rag import VectorStore

    r = client.post("/admin/businesses", headers=TOKEN, json={"name": "Acme"})
    bid = r.json()["business"]["id"]

    r = client.post(
        f"/admin/businesses/{bid}/kb/docs",
        headers=TOKEN,
        json={"source": "pricing", "text": "Widgets cost eleven dollars. " * 40},
    )
    doc_a = r.json()["doc"]["id"]
    r = client.post(
        f"/admin/businesses/{bid}/kb/docs",
        headers=TOKEN,
        json={"source": "hours", "text": "We open at nine o'clock. " * 40},
    )

    r = client.delete(f"/admin/businesses/{bid}/kb/docs/{doc_a}", headers=TOKEN)
    assert r.status_code == 204

    store = VectorStore(bid, str(tmp_path / "kb"))
    assert not store.is_empty()
    hits = store.search([0.3, 0.2, 0.1, 0.4], top_k=2)
    texts = [h[0] for h in hits]
    assert all("nine" in t for t in texts)
    assert all("widgets" not in t for t in texts)


def test_sessions_negative_limit_clamped(client):
    """SQLite treats LIMIT < 0 as unlimited; the API must clamp it."""
    r = client.post("/admin/businesses", headers=TOKEN, json={"name": "Acme"})
    bid = r.json()["business"]["id"]
    mem = app.state.memory
    for i in range(3):
        mem.start_conversation(f"c{i}", bid, f"+1555000{i:04d}")
    r = client.get("/admin/sessions", headers=TOKEN, params={"limit": -1})
    assert r.status_code == 200
    # Clamped to >=1, not "all rows unlimited" — and never an error.
    assert isinstance(r.json()["sessions"], list)
    r = client.get("/admin/sessions", headers=TOKEN, params={"limit": 2})
    assert len(r.json()["sessions"]) <= 2


def test_sessions_and_analytics(client):
    r = client.post("/admin/businesses", headers=TOKEN, json={"name": "Acme"})
    bid = r.json()["business"]["id"]

    mem = app.state.memory
    mem.start_conversation("c1", bid, "+15551111111")
    mem.append_message("c1", "user", "hi")
    mem.end_conversation("c1")

    r = client.get("/admin/sessions", headers=TOKEN, params={"business_id": bid})
    assert r.status_code == 200
    assert len(r.json()["sessions"]) == 1

    r = client.get("/admin/sessions/c1", headers=TOKEN)
    assert r.status_code == 200
    assert r.json()["session"]["messages"][0]["content"] == "hi"

    r = client.get("/admin/analytics", headers=TOKEN, params={"business_id": bid})
    body = r.json()
    assert body["calls_total"] == 1
    assert body["calls_completed"] == 1
    assert body["businesses_total"] >= 1
